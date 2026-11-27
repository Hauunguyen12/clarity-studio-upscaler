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
