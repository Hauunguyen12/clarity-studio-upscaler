import shutil
import subprocess
from pathlib import Path


def has_audio_stream(video_path: Path) -> bool:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "a",
        "-show_entries",
        "stream=index",
        "-of",
        "csv=p=0",
        str(video_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    return bool(res.stdout.strip())


def prepare_input_fps(
    input_path: Path,
    work_dir: Path,
    target_fps: str,
) -> Path:
    """Optionally normalize high-FPS input (e.g. 60fps Dreamina) to 30fps to halve GPU cost."""
    if target_fps != "30":
        return input_path

    fps30_path = work_dir / "input_30fps.mp4"
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(input_path),
        "-vf",
        "fps=30",
        "-c:v",
        "libx264",
        "-crf",
        "14",
        "-preset",
        "fast",
        "-an",
        str(fps30_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0 or not fps30_path.exists():
        return input_path
    return fps30_path


def find_upscaled_file(
    job_dir: Path,
    expected_path: Path,
    excluded_names: set[str],
) -> Path:
    if expected_path.exists() and expected_path.is_file():
        return expected_path
    candidates = [
        p
        for p in job_dir.rglob("*.mp4")
        if p.name not in excluded_names
    ]
    if not candidates:
        raise FileNotFoundError("Không tìm thấy file video đầu ra từ SeedVR2.")
    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0]


def finalize_mp4(
    upscaled_video: Path,
    original_input: Path,
    final_output: Path,
    keep_audio: bool,
) -> None:
    """Mux original audio (if requested) and optimize MP4 container for web/mobile streaming."""
    with_audio = keep_audio and has_audio_stream(original_input)
    if with_audio:
        cmd = [
            "ffmpeg",
            "-y",
            "-i",
            str(upscaled_video),
            "-i",
            str(original_input),
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-shortest",
            "-movflags",
            "+faststart",
            str(final_output),
        ]
    else:
        cmd = [
            "ffmpeg",
            "-y",
            "-i",
            str(upscaled_video),
            "-c:v",
            "copy",
            "-an",
            "-movflags",
            "+faststart",
            str(final_output),
        ]

    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        shutil.copy2(upscaled_video, final_output)


def get_video_duration(video_path: Path) -> float:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(video_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    try:
        return max(0.0, float((res.stdout or "0").strip()))
    except ValueError:
        return 0.0


def trim_preview_clip(input_path: Path, out_path: Path, seconds: float = 3.0) -> Path:
    """Trim first N seconds for instant low-cost quality preview."""
    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-i",
        str(input_path),
        "-t",
        f"{seconds:.2f}",
        "-c:v",
        "libx264",
        "-crf",
        "12",
        "-preset",
        "fast",
        "-c:a",
        "aac",
        str(out_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode == 0 and out_path.exists():
        return out_path
    return input_path


def split_video_chunks(
    input_path: Path,
    chunks_dir: Path,
    num_chunks: int = 4,
    target_fps: str = "30",
) -> list[Path]:
    """Split video into exact-timestamp chunks for multi-GPU parallel upscaling."""
    chunks_dir.mkdir(parents=True, exist_ok=True)
    duration = get_video_duration(input_path)
    if duration <= 0 or num_chunks <= 1:
        return [input_path]

    seg_len = duration / num_chunks
    chunk_paths: list[Path] = []
    vf_args = ["-vf", "fps=30"] if target_fps == "30" else []

    for i in range(num_chunks):
        start = i * seg_len
        out_chunk = chunks_dir / f"chunk_{i:02d}.mp4"
        cmd = [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-ss",
            f"{start:.3f}",
            "-i",
            str(input_path),
        ]
        if i < num_chunks - 1:
            cmd.extend(["-t", f"{seg_len:.3f}"])
        cmd.extend([
            *vf_args,
            "-c:v",
            "libx264",
            "-crf",
            "12",
            "-preset",
            "fast",
            "-an",
            str(out_chunk),
        ])
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode == 0 and out_chunk.exists() and out_chunk.stat().st_size > 0:
            chunk_paths.append(out_chunk)
    return chunk_paths or [input_path]


def concat_video_chunks(chunk_outputs: list[Path], merged_path: Path) -> Path:
    """Losslessly concatenate upscaled MP4 chunks in order."""
    list_file = merged_path.parent / "concat_list.txt"
    lines = [f"file '{p.as_posix()}'" for p in chunk_outputs]
    list_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        str(list_file),
        "-c",
        "copy",
        str(merged_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0 or not merged_path.exists():
        raise RuntimeError(f"FFmpeg concat failed: {proc.stderr[-300:]}")
    return merged_path
