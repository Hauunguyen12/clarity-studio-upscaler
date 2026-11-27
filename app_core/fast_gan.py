import shutil
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Callable

from .config import MODELS_DIR
from .jobs import write_status
from .media import finalize_mp4, prepare_input_fps
from .quality import evaluate_quality
from .telemetry import log_job_event

MODEL_URL = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth"
MODEL_PATH = MODELS_DIR / "RealESRGAN_x2plus.pth"


def _ensure_model(commit_models_fn: Callable[[], None] | None = None) -> Path:
    if not MODEL_PATH.exists():
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        tmp = MODEL_PATH.with_suffix(".tmp")
        urllib.request.urlretrieve(MODEL_URL, str(tmp))
        tmp.replace(MODEL_PATH)
        if commit_models_fn is not None:
            commit_models_fn()
    return MODEL_PATH


def _compute_target_dims(w: int, h: int, target_short: int) -> tuple[int, int]:
    if w <= h:
        new_w = target_short
        new_h = int(round(h * (target_short / w)))
    else:
        new_h = target_short
        new_w = int(round(w * (target_short / h)))
    new_w += new_w % 2
    new_h += new_h % 2
    return new_w, new_h


def run_fast_gan_job(
    job_dir: Path,
    input_filename: str,
    resolution: int = 1080,
    target_fps: str = "30",
    keep_audio: bool = True,
    engine: str = "fast_gan",
    commit_jobs_fn: Callable[[], None] | None = None,
    commit_models_fn: Callable[[], None] | None = None,
) -> None:
    import cv2
    import numpy as np
    import torch
    from spandrel import ModelLoader

    started = time.time()
    vol_input = job_dir / input_filename
    vol_output = job_dir / "output.mp4"

    work_dir = Path(f"/tmp/fast_{job_dir.name}")
    shutil.rmtree(work_dir, ignore_errors=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    local_input = work_dir / input_filename
    raw_output = work_dir / "raw_upscaled.mp4"
    local_final = work_dir / "output.mp4"
    ffmpeg_log = work_dir / "ffmpeg.log"

    ffmpeg_proc: subprocess.Popen | None = None
    log_fh = None
    try:
        shutil.copy2(vol_input, local_input)

        # Ultra-fast FFmpeg Lanczos + 30fps swap mode (~5 seconds)
        if engine == "swap_30fps":
            write_status(
                job_dir,
                {
                    "status": "processing",
                    "progress": 30,
                    "message": "Đang Swap sang 30 FPS & kéo nét nhanh 1080p...",
                },
                commit_fn=commit_jobs_fn,
            )
            cap = cv2.VideoCapture(str(local_input))
            src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 480
            src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 854
            cap.release()
            out_w, out_h = _compute_target_dims(src_w, src_h, resolution)
            fps_filter = "fps=30," if target_fps == "30" else ""
            vf = f"{fps_filter}scale={out_w}:{out_h}:flags=lanczos,unsharp=5:5:0.8:3:3:0.4"
            cmd = [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-i",
                str(local_input),
                "-vf",
                vf,
                "-c:v",
                "libx264",
                "-crf",
                "16",
                "-preset",
                "fast",
                "-pix_fmt",
                "yuv420p",
                "-an",
                str(raw_output),
            ]
            res = subprocess.run(cmd, capture_output=True, text=True)
            if res.returncode != 0:
                raise RuntimeError(f"FFmpeg lỗi: {res.stderr[-1000:]}")
        else:
            write_status(
                job_dir,
                {"status": "processing", "progress": 15, "message": "Đang nạp mô hình AI Siêu tốc..."},
                commit_fn=commit_jobs_fn,
            )
            model_file = _ensure_model(commit_models_fn=commit_models_fn)
            infer_input = prepare_input_fps(local_input, work_dir, target_fps)

            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            loaded = ModelLoader().load_from_file(str(model_file))
            model = loaded.model.to(device).eval()
            use_fp16 = device.type == "cuda"
            if use_fp16:
                model = model.half()

            cap = cv2.VideoCapture(str(infer_input))
            if not cap.isOpened():
                raise RuntimeError("Không đọc được file video đầu vào.")

            src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
            out_w, out_h = _compute_target_dims(src_w, src_h, resolution)

            # Write FFmpeg stderr to a file (NOT subprocess.PIPE) so the OS pipe buffer never deadlocks at 86%
            log_fh = ffmpeg_log.open("wb")
            ffmpeg_cmd = [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-f",
                "rawvideo",
                "-vcodec",
                "rawvideo",
                "-pix_fmt",
                "bgr24",
                "-s",
                f"{out_w}x{out_h}",
                "-r",
                f"{fps:.6f}",
                "-i",
                "-",
                "-c:v",
                "libx264",
                "-crf",
                "16",
                "-preset",
                "fast",
                "-pix_fmt",
                "yuv420p",
                str(raw_output),
            ]
            ffmpeg_proc = subprocess.Popen(
                ffmpeg_cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=log_fh,
            )

            batch_size = 2
            frames_buf: list[np.ndarray] = []
            processed = 0
            last_report = time.time()

            def _flush_batch() -> None:
                nonlocal processed, last_report
                if not frames_buf:
                    return
                arr = np.stack([cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in frames_buf], axis=0)
                tensor = torch.from_numpy(arr).permute(0, 3, 1, 2).to(device)
                tensor = tensor.half() / 255.0 if use_fp16 else tensor.float() / 255.0

                with torch.inference_mode():
                    out = model(tensor).clamp_(0.0, 1.0)
                    if out.shape[-2:] != (out_h, out_w):
                        out = torch.nn.functional.interpolate(
                            out,
                            size=(out_h, out_w),
                            mode="bicubic",
                            align_corners=False,
                        ).clamp_(0.0, 1.0)

                out_np = (out.permute(0, 2, 3, 1).float().cpu().numpy() * 255.0).round().astype(np.uint8)
                if ffmpeg_proc and ffmpeg_proc.stdin:
                    for rgb in out_np:
                        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                        ffmpeg_proc.stdin.write(bgr.tobytes())

                processed += len(frames_buf)
                frames_buf.clear()

                now = time.time()
                if now - last_report >= 5.0:
                    last_report = now
                    pct = min(90, 20 + int((processed / max(1, total_frames)) * 70))
                    write_status(
                        job_dir,
                        {
                            "status": "processing",
                            "progress": pct,
                            "message": f"Đang làm nét siêu tốc... ({pct}% • {processed}/{total_frames} ảnh)",
                        },
                        commit_fn=commit_jobs_fn,
                    )

            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                frames_buf.append(frame)
                if len(frames_buf) >= batch_size:
                    _flush_batch()
            _flush_batch()
            cap.release()

            if ffmpeg_proc.stdin:
                ffmpeg_proc.stdin.close()
            ret = ffmpeg_proc.wait()
            log_fh.close()
            log_fh = None
            if ret != 0:
                err = ffmpeg_log.read_text(encoding="utf-8", errors="ignore") if ffmpeg_log.exists() else ""
                raise RuntimeError(f"FFmpeg encode lỗi: {err[-1000:]}")
            ffmpeg_proc = None

        write_status(
            job_dir,
            {"status": "processing", "progress": 94, "message": "Đang ghép âm thanh gốc..."},
            commit_fn=commit_jobs_fn,
        )
        finalize_mp4(raw_output, local_input, local_final, keep_audio=keep_audio)
        quality = evaluate_quality(local_input, local_final)
        shutil.copy2(local_final, vol_output)

        elapsed = time.time() - started
        log_job_event(
            job_dir.parent,
            {
                "type": "job",
                "job_id": job_dir.name,
                "engine": engine,
                "resolution": resolution,
                "target_fps": target_fps,
                "elapsed_sec": round(elapsed, 2),
                "ssim": quality.get("ssim"),
                "sharpness_gain_pct": quality.get("sharpness_gain_pct"),
                "verdict": quality.get("verdict"),
            },
            commit_fn=commit_jobs_fn,
        )
        write_status(
            job_dir,
            {
                "status": "completed",
                "progress": 100,
                "elapsed_sec": elapsed,
                "engine": engine,
                "quality": quality,
                "message": "Sẵn sàng xem trước và tải về.",
            },
            commit_fn=commit_jobs_fn,
        )
    except Exception as exc:
        write_status(
            job_dir,
            {
                "status": "failed",
                "progress": 100,
                "error": str(exc),
                "elapsed_sec": time.time() - started,
            },
            commit_fn=commit_jobs_fn,
        )
    finally:
        if ffmpeg_proc is not None and ffmpeg_proc.poll() is None:
            ffmpeg_proc.kill()
            ffmpeg_proc.wait()
        if log_fh is not None:
            try:
                log_fh.close()
            except Exception:
                pass
        shutil.rmtree(work_dir, ignore_errors=True)
