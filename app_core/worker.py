import re
import shutil
import subprocess
import time
from collections import deque
from pathlib import Path
from typing import Callable

from .config import MODELS_DIR, SEEDVR2_DIR
from .jobs import write_status
from .media import finalize_mp4, find_upscaled_file, prepare_input_fps, trim_preview_clip
from .quality import evaluate_quality
from .telemetry import log_job_event

_PCT_RE = re.compile(r"(\d{1,3})%")
_BATCH_RE = re.compile(r"(?:batch|chunk|step)\s*(\d+)\s*/\s*(\d+)", re.IGNORECASE)


def _extract_progress(line: str) -> int | None:
    m_batch = _BATCH_RE.search(line)
    if m_batch:
        cur, total = int(m_batch.group(1)), int(m_batch.group(2))
        if total > 0:
            return min(92, 20 + int((cur / total) * 70))
    m_pct = _PCT_RE.search(line)
    if m_pct:
        pct = int(m_pct.group(1))
        if 0 <= pct <= 100:
            return min(92, 20 + int(pct * 0.7))
    return None


def run_upscale_job(
    job_dir: Path,
    input_filename: str,
    dit_model: str = "seedvr2_ema_3b_fp16.safetensors",
    resolution: int = 1080,
    batch_size: int = 21,
    temporal_overlap: int = 2,
    color_correction: str = "lab",
    seed: int = 42,
    input_noise_scale: float = 0.0,
    latent_noise_scale: float = 0.0,
    target_fps: str = "30",
    vae_tiling: bool = True,
    uniform_batch_size: bool = True,
    keep_audio: bool = True,
    preview_only: bool = False,
    commit_jobs_fn: Callable[[], None] | None = None,
    commit_models_fn: Callable[[], None] | None = None,
) -> None:
    started = time.time()
    vol_input = job_dir / input_filename
    vol_output = job_dir / "output.mp4"

    # Run all heavy I/O in /tmp so the Modal Volume never holds open file locks
    work_dir = Path(f"/tmp/work_{job_dir.name}")
    shutil.rmtree(work_dir, ignore_errors=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    local_input = work_dir / input_filename
    raw_output_path = work_dir / "raw_upscaled.mp4"
    local_final_output = work_dir / "output.mp4"

    proc: subprocess.Popen | None = None
    try:
        shutil.copy2(vol_input, local_input)
        if preview_only:
            write_status(
                job_dir,
                {"status": "processing", "progress": 12, "message": "Đang cắt 3 giây đầu để xem thử..."},
                commit_fn=commit_jobs_fn,
            )
            local_input = trim_preview_clip(local_input, work_dir / "preview_3s.mp4", seconds=3.0)

        if target_fps == "30":
            write_status(
                job_dir,
                {
                    "status": "processing",
                    "progress": 15,
                    "message": "Đang chuẩn hóa về 30 FPS để tiết kiệm 50% chi phí GPU...",
                },
                commit_fn=commit_jobs_fn,
            )
        infer_input = prepare_input_fps(local_input, work_dir, target_fps)

        write_status(
            job_dir,
            {
                "status": "processing",
                "progress": 20,
                "message": f"GPU đang chạy SeedVR2 ({dit_model}, batch {batch_size}, {resolution}p)...",
            },
            commit_fn=commit_jobs_fn,
        )

        cmd = [
            "python",
            "-u",
            str(SEEDVR2_DIR / "inference_cli.py"),
            str(infer_input),
            "--dit_model",
            dit_model,
            "--resolution",
            str(resolution),
            "--batch_size",
            str(batch_size),
            "--temporal_overlap",
            str(temporal_overlap),
            "--color_correction",
            color_correction,
            "--seed",
            str(seed),
            "--input_noise_scale",
            str(input_noise_scale),
            "--latent_noise_scale",
            str(latent_noise_scale),
            "--model_dir",
            str(MODELS_DIR),
            "--output",
            str(raw_output_path),
        ]
        if uniform_batch_size:
            cmd.append("--uniform_batch_size")
        if vae_tiling:
            cmd.extend(["--vae_encode_tiled", "--vae_decode_tiled"])

        proc = subprocess.Popen(
            cmd,
            cwd=str(SEEDVR2_DIR),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )

        tail_lines: deque[str] = deque(maxlen=40)
        last_update = time.time()
        last_pct = 20

        if proc.stdout is not None:
            for raw_line in proc.stdout:
                line = raw_line.strip()
                if not line:
                    continue
                tail_lines.append(line)
                pct = _extract_progress(line)
                now = time.time()
                if pct is not None and pct > last_pct and (now - last_update) >= 3.0:
                    last_pct = pct
                    last_update = now
                    write_status(
                        job_dir,
                        {
                            "status": "processing",
                            "progress": pct,
                            "message": f"Đang làm nét video... ({pct}%)",
                        },
                        commit_fn=commit_jobs_fn,
                    )

        returncode = proc.wait()
        proc = None
        if commit_models_fn is not None:
            commit_models_fn()

        if returncode != 0:
            err_tail = "\n".join(tail_lines)[-2000:] or "SeedVR2 failed"
            raise RuntimeError(f"SeedVR2 CLI lỗi (code {returncode}):\n{err_tail}")

        upscaled_video = find_upscaled_file(
            work_dir,
            raw_output_path,
            {input_filename, "input_30fps.mp4", "output.mp4"},
        )

        write_status(
            job_dir,
            {
                "status": "processing",
                "progress": 94,
                "message": "Đang đóng gói MP4 & ghép lại âm thanh gốc...",
            },
            commit_fn=commit_jobs_fn,
        )
        finalize_mp4(
            upscaled_video=upscaled_video,
            original_input=local_input,
            final_output=local_final_output,
            keep_audio=keep_audio,
        )

        write_status(
            job_dir,
            {
                "status": "processing",
                "progress": 97,
                "message": "AI Quality Gate đang kiểm tra độ nét & chống biến dạng...",
            },
            commit_fn=commit_jobs_fn,
        )
        quality = evaluate_quality(local_input, local_final_output)
        shutil.copy2(local_final_output, vol_output)

        elapsed = time.time() - started
        log_job_event(
            job_dir.parent,
            {
                "type": "job",
                "job_id": job_dir.name,
                "dit_model": dit_model,
                "resolution": resolution,
                "batch_size": batch_size,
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
        if proc is not None and proc.poll() is None:
            proc.kill()
            proc.wait()
        shutil.rmtree(work_dir, ignore_errors=True)
