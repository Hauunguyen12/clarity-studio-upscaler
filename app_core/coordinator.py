import shutil
import time
from pathlib import Path
from typing import Callable

from .jobs import write_status
from .media import (
    concat_video_chunks,
    finalize_mp4,
    get_video_duration,
    split_video_chunks,
    trim_preview_clip,
)
from .quality import evaluate_quality
from .telemetry import log_job_event


def run_parallel_fast_gan_coordinator(
    job_dir: Path,
    input_filename: str,
    resolution: int,
    target_fps: str,
    keep_audio: bool,
    preview_only: bool,
    deband: bool,
    map_chunks_fn: Callable[[list[str], list[str], int, bool], list[str]],
    single_fallback_fn: Callable[[], None],
    reload_jobs_fn: Callable[[], None] | None = None,
    commit_jobs_fn: Callable[[], None] | None = None,
    auto_reason: str | None = None,
) -> None:
    """Split longer videos into segments and fan out across multiple L4/A10G GPUs in parallel."""
    started = time.time()
    vol_input = job_dir / input_filename
    vol_output = job_dir / "output.mp4"
    vol_chunks_dir = job_dir / "_chunks"

    work_dir = Path(f"/tmp/coord_{job_dir.name}")
    shutil.rmtree(work_dir, ignore_errors=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    local_input = work_dir / input_filename

    try:
        shutil.copy2(vol_input, local_input)
        if preview_only:
            single_fallback_fn()
            return

        duration = get_video_duration(local_input)
        if duration < 10.0:
            single_fallback_fn()
            return

        num_chunks = 4 if duration >= 16.0 else 2
        prefix = f"{auto_reason} • " if auto_reason else ""
        write_status(
            job_dir,
            {
                "status": "processing",
                "progress": 15,
                "message": f"{prefix}Đang chia {num_chunks} đoạn để chạy song song {num_chunks} GPU...",
            },
            commit_fn=commit_jobs_fn,
        )

        local_chunks_dir = work_dir / "chunks_in"
        local_chunks = split_video_chunks(
            local_input,
            local_chunks_dir,
            num_chunks=num_chunks,
            target_fps=target_fps,
        )
        if len(local_chunks) <= 1:
            single_fallback_fn()
            return

        vol_chunks_dir.mkdir(parents=True, exist_ok=True)
        in_vol_paths: list[str] = []
        out_vol_paths: list[str] = []
        for idx, ch in enumerate(local_chunks):
            in_dest = vol_chunks_dir / f"in_{idx:02d}.mp4"
            out_dest = vol_chunks_dir / f"out_{idx:02d}.mp4"
            shutil.copy2(ch, in_dest)
            in_vol_paths.append(str(in_dest))
            out_vol_paths.append(str(out_dest))

        if commit_jobs_fn is not None:
            commit_jobs_fn()

        write_status(
            job_dir,
            {
                "status": "processing",
                "progress": 30,
                "message": f"{prefix}Đang làm nét song song {len(in_vol_paths)} đoạn trên {len(in_vol_paths)} GPU L4...",
            },
            commit_fn=commit_jobs_fn,
        )

        result_paths = map_chunks_fn(in_vol_paths, out_vol_paths, resolution, deband)
        if reload_jobs_fn is not None:
            reload_jobs_fn()

        write_status(
            job_dir,
            {
                "status": "processing",
                "progress": 88,
                "message": "Đang ghép các đoạn & giữ âm thanh gốc...",
            },
            commit_fn=commit_jobs_fn,
        )

        local_out_chunks: list[Path] = []
        for idx, p_str in enumerate(result_paths):
            src = Path(p_str)
            dst = work_dir / f"up_{idx:02d}.mp4"
            shutil.copy2(src, dst)
            local_out_chunks.append(dst)

        merged_raw = concat_video_chunks(local_out_chunks, work_dir / "merged_raw.mp4")
        local_final = work_dir / "output.mp4"
        finalize_mp4(merged_raw, local_input, local_final, keep_audio=keep_audio)
        quality = evaluate_quality(local_input, local_final)
        shutil.copy2(local_final, vol_output)
        shutil.rmtree(vol_chunks_dir, ignore_errors=True)

        elapsed = time.time() - started
        log_job_event(
            job_dir.parent,
            {
                "type": "job",
                "job_id": job_dir.name,
                "engine": "fast_gan_parallel",
                "parallel_chunks": len(local_out_chunks),
                "resolution": resolution,
                "target_fps": target_fps,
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
                "engine": "fast_gan_parallel",
                "quality": quality,
                "message": f"Hoàn tất song song {len(local_out_chunks)} GPU.",
            },
            commit_fn=commit_jobs_fn,
        )
    except Exception as exc:
        shutil.rmtree(vol_chunks_dir, ignore_errors=True)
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
