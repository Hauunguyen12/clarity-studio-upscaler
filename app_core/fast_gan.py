import shutil
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Callable

from .config import MODELS_DIR
from .jobs import write_status
from .media import finalize_mp4, prepare_input_fps, trim_preview_clip
from .quality import evaluate_quality
from .telemetry import log_job_event

MODEL_URL = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth"
MODEL_PATH = MODELS_DIR / "RealESRGAN_x2plus.pth"
DEBAND_FILTER = "deband=1thr=0.02:2thr=0.02:3thr=0.02:4thr=0.02"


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


def _upscale_realesrgan_video(
    infer_input: Path,
    raw_output: Path,
    ffmpeg_log: Path,
    resolution: int,
    deband: bool = False,
    commit_models_fn: Callable[[], None] | None = None,
    progress_cb: Callable[[int, int, int], None] | None = None,
) -> None:
    """Core RealESRGAN x2 upscaling loop shared by single-GPU and parallel-chunk workers."""
    import cv2
    import numpy as np
    import torch
    from spandrel import ModelLoader

    model_file = _ensure_model(commit_models_fn=commit_models_fn)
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

    log_fh = ffmpeg_log.open("wb")
    ffmpeg_proc: subprocess.Popen | None = None
    try:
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
        ]
        if deband:
            ffmpeg_cmd.extend(["-vf", DEBAND_FILTER])
        ffmpeg_cmd.extend([
            "-c:v",
            "libx264",
            "-crf",
            "16",
            "-preset",
            "fast",
            "-pix_fmt",
            "yuv420p",
            str(raw_output),
        ])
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
            if progress_cb is not None and now - last_report >= 4.0:
                last_report = now
                pct = min(90, 20 + int((processed / max(1, total_frames)) * 70))
                progress_cb(pct, processed, total_frames)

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
        if ret != 0:
            err = ffmpeg_log.read_text(encoding="utf-8", errors="ignore") if ffmpeg_log.exists() else ""
            raise RuntimeError(f"FFmpeg encode lỗi: {err[-1000:]}")
        ffmpeg_proc = None
    finally:
        if ffmpeg_proc is not None and ffmpeg_proc.poll() is None:
            ffmpeg_proc.kill()
            ffmpeg_proc.wait()
        try:
            log_fh.close()
        except Exception:
            pass


def run_fast_gan_chunk(
    chunk_vol_path: Path,
    out_vol_path: Path,
    resolution: int = 1080,
    deband: bool = False,
    commit_jobs_fn: Callable[[], None] | None = None,
    commit_models_fn: Callable[[], None] | None = None,
) -> str:
    """Upscale a single pre-split video chunk on an L4/A10G worker."""
    work_dir = Path(f"/tmp/chunk_{chunk_vol_path.stem}_{int(time.time() * 1000) % 100000}")
    shutil.rmtree(work_dir, ignore_errors=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    try:
        local_in = work_dir / chunk_vol_path.name
        local_out = work_dir / out_vol_path.name
        shutil.copy2(chunk_vol_path, local_in)
        _upscale_realesrgan_video(
            infer_input=local_in,
            raw_output=local_out,
            ffmpeg_log=work_dir / "ffmpeg.log",
            resolution=resolution,
            deband=deband,
            commit_models_fn=commit_models_fn,
        )
        out_vol_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(local_out, out_vol_path)
        if commit_jobs_fn is not None:
            commit_jobs_fn()
        return str(out_vol_path)
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


def run_fast_gan_job(
    job_dir: Path,
    input_filename: str,
    resolution: int = 1080,
    target_fps: str = "30",
    keep_audio: bool = True,
    engine: str = "fast_gan",
    preview_only: bool = False,
    deband: bool = False,
    commit_jobs_fn: Callable[[], None] | None = None,
    commit_models_fn: Callable[[], None] | None = None,
) -> None:
    import cv2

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

    try:
        shutil.copy2(vol_input, local_input)
        if preview_only:
            write_status(
                job_dir,
                {"status": "processing", "progress": 12, "message": "Đang cắt 3 giây đầu để xem thử..."},
                commit_fn=commit_jobs_fn,
            )
            local_input = trim_preview_clip(local_input, work_dir / "preview_3s.mp4", seconds=3.0)

        if engine == "swap_30fps":
            write_status(
                job_dir,
                {
                    "status": "processing",
                    "progress": 30,
                    "message": "Đang Swap sang 30 FPS & kéo nét nhanh trên CPU...",
                },
                commit_fn=commit_jobs_fn,
            )
            cap = cv2.VideoCapture(str(local_input))
            src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 480
            src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 854
            cap.release()
            out_w, out_h = _compute_target_dims(src_w, src_h, resolution)
            filters = []
            if target_fps == "30":
                filters.append("fps=30")
            filters.append(f"scale={out_w}:{out_h}:flags=lanczos")
            filters.append("unsharp=5:5:0.8:3:3:0.4")
            if deband:
                filters.append(DEBAND_FILTER)
            cmd = [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-i",
                str(local_input),
                "-vf",
                ",".join(filters),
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
            infer_input = prepare_input_fps(local_input, work_dir, target_fps)

            def _on_progress(pct: int, processed: int, total_frames: int) -> None:
                write_status(
                    job_dir,
                    {
                        "status": "processing",
                        "progress": pct,
                        "message": f"Đang làm nét siêu tốc... ({pct}% • {processed}/{total_frames} ảnh)",
                    },
                    commit_fn=commit_jobs_fn,
                )

            _upscale_realesrgan_video(
                infer_input=infer_input,
                raw_output=raw_output,
                ffmpeg_log=ffmpeg_log,
                resolution=resolution,
                deband=deband,
                commit_models_fn=commit_models_fn,
                progress_cb=_on_progress,
            )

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
                "preview_only": preview_only,
                "deband": deband,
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
        shutil.rmtree(work_dir, ignore_errors=True)
