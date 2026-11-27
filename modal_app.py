from pathlib import Path

import modal

from app_core.config import APP_NAME, JOBS_DIR

app = modal.App(APP_NAME)

models_vol = modal.Volume.from_name("seedvr2-models", create_if_missing=True)
jobs_vol = modal.Volume.from_name("seedvr2-jobs", create_if_missing=True)

web_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("fastapi[standard]>=0.115.0", "python-multipart>=0.0.12")
    .add_local_dir("ui", remote_path="/app/ui")
    .add_local_python_source("app_core")
)

cpu_ffmpeg_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg", "libgl1", "libglib2.0-0")
    .pip_install("opencv-python-headless", "numpy")
    .add_local_python_source("app_core")
)

gpu_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "ffmpeg", "libgl1", "libglib2.0-0")
    .pip_install(
        "torch>=2.4.0",
        "torchvision>=0.19.0",
        "torchaudio>=2.4.0",
        "huggingface_hub>=0.25.0",
        "safetensors>=0.4.5",
        "einops",
        "accelerate",
        "opencv-python-headless",
        "gguf",
        "spandrel>=0.4.0",
    )
    .run_commands(
        "git clone --depth 1 https://github.com/numz/ComfyUI-SeedVR2_VideoUpscaler.git /opt/seedvr2",
        "pip install --no-cache-dir -r /opt/seedvr2/requirements.txt || true",
    )
    .add_local_python_source("app_core")
)


@app.function(
    image=gpu_image,
    gpu=["L40S", "A100-40GB"],
    max_containers=1,
    scaledown_window=60,
    timeout=3600,
    volumes={
        "/models": models_vol,
        "/jobs": jobs_vol,
    },
)
def upscale_video_job(
    job_id: str,
    input_filename: str,
    dit_model: str = "seedvr2_ema_3b_fp16.safetensors",
    resolution: int = 1080,
    batch_size: int = 5,
    temporal_overlap: int = 2,
    color_correction: str = "lab",
    seed: int = 42,
    input_noise_scale: float = 0.0,
    latent_noise_scale: float = 0.0,
    target_fps: str = "original",
    vae_tiling: bool = True,
    uniform_batch_size: bool = True,
    keep_audio: bool = True,
    preview_only: bool = False,
    **kwargs,
) -> None:
    from app_core.worker import run_upscale_job

    jobs_vol.reload()
    run_upscale_job(
        job_dir=JOBS_DIR / job_id,
        input_filename=input_filename,
        dit_model=dit_model,
        resolution=resolution,
        batch_size=batch_size,
        temporal_overlap=temporal_overlap,
        color_correction=color_correction,
        seed=seed,
        input_noise_scale=input_noise_scale,
        latent_noise_scale=latent_noise_scale,
        target_fps=target_fps,
        vae_tiling=vae_tiling,
        uniform_batch_size=uniform_batch_size,
        keep_audio=keep_audio,
        preview_only=preview_only,
        commit_jobs_fn=jobs_vol.commit,
        commit_models_fn=models_vol.commit,
    )


@app.function(
    image=gpu_image,
    gpu=["L4", "A10G"],
    max_containers=4,
    scaledown_window=60,
    timeout=900,
    volumes={
        "/models": models_vol,
        "/jobs": jobs_vol,
    },
)
def upscale_fast_gan_chunk(
    chunk_vol_path_str: str,
    out_vol_path_str: str,
    resolution: int = 1080,
    deband: bool = False,
) -> str:
    from app_core.fast_gan import run_fast_gan_chunk

    jobs_vol.reload()
    return run_fast_gan_chunk(
        chunk_vol_path=Path(chunk_vol_path_str),
        out_vol_path=Path(out_vol_path_str),
        resolution=resolution,
        deband=deband,
        commit_jobs_fn=jobs_vol.commit,
        commit_models_fn=models_vol.commit,
    )


@app.function(
    image=gpu_image,
    gpu=["L4", "A10G"],
    max_containers=2,
    scaledown_window=60,
    timeout=1800,
    volumes={
        "/models": models_vol,
        "/jobs": jobs_vol,
    },
)
def upscale_fast_gan_job(
    job_id: str,
    input_filename: str,
    resolution: int = 1080,
    target_fps: str = "30",
    keep_audio: bool = True,
    engine: str = "fast_gan",
    preview_only: bool = False,
    deband: bool = False,
    **kwargs,
) -> None:
    from app_core.fast_gan import run_fast_gan_job

    jobs_vol.reload()
    run_fast_gan_job(
        job_dir=JOBS_DIR / job_id,
        input_filename=input_filename,
        resolution=resolution,
        target_fps=target_fps,
        keep_audio=keep_audio,
        engine=engine,
        preview_only=preview_only,
        deband=deband,
        commit_jobs_fn=jobs_vol.commit,
        commit_models_fn=models_vol.commit,
    )


@app.function(
    image=cpu_ffmpeg_image,
    scaledown_window=60,
    timeout=900,
    volumes={"/jobs": jobs_vol},
)
def upscale_cpu_swap_job(
    job_id: str,
    input_filename: str,
    resolution: int = 1080,
    target_fps: str = "30",
    keep_audio: bool = True,
    preview_only: bool = False,
    deband: bool = False,
    **kwargs,
) -> None:
    from app_core.fast_gan import run_fast_gan_job

    jobs_vol.reload()
    run_fast_gan_job(
        job_dir=JOBS_DIR / job_id,
        input_filename=input_filename,
        resolution=resolution,
        target_fps=target_fps,
        keep_audio=keep_audio,
        engine="swap_30fps",
        preview_only=preview_only,
        deband=deband,
        commit_jobs_fn=jobs_vol.commit,
    )


@app.function(
    image=cpu_ffmpeg_image,
    scaledown_window=60,
    timeout=1800,
    volumes={"/jobs": jobs_vol},
)
def upscale_parallel_coordinator_job(
    job_id: str,
    input_filename: str,
    resolution: int = 1080,
    target_fps: str = "30",
    keep_audio: bool = True,
    preview_only: bool = False,
    deband: bool = False,
    engine: str = "fast_gan",
    **kwargs,
) -> None:
    from app_core.coordinator import run_parallel_fast_gan_coordinator
    from app_core.jobs import write_status
    from app_core.quality import analyze_input_sharpness

    jobs_vol.reload()
    job_dir = JOBS_DIR / job_id
    auto_reason = None

    if engine == "auto":
        info = analyze_input_sharpness(job_dir / input_filename)
        auto_reason = info["reason"]
        if info["recommended_engine"] == "seedvr2":
            write_status(
                job_dir,
                {
                    "status": "processing",
                    "progress": 12,
                    "message": f"{auto_reason} • Đang chuyển sang GPU L40S...",
                },
                commit_fn=jobs_vol.commit,
            )
            upscale_video_job.spawn(
                job_id=job_id,
                input_filename=input_filename,
                resolution=resolution,
                target_fps=target_fps,
                keep_audio=keep_audio,
                preview_only=preview_only,
                **kwargs,
            )
            return

    def _map_chunks(in_paths: list[str], out_paths: list[str], res: int, deb: bool) -> list[str]:
        return list(
            upscale_fast_gan_chunk.map(
                in_paths,
                out_paths,
                [res] * len(in_paths),
                [deb] * len(in_paths),
            )
        )

    def _single_fallback() -> None:
        upscale_fast_gan_job.remote(
            job_id=job_id,
            input_filename=input_filename,
            resolution=resolution,
            target_fps=target_fps,
            keep_audio=keep_audio,
            engine="fast_gan",
            preview_only=preview_only,
            deband=deband,
        )

    run_parallel_fast_gan_coordinator(
        job_dir=job_dir,
        input_filename=input_filename,
        resolution=resolution,
        target_fps=target_fps,
        keep_audio=keep_audio,
        preview_only=preview_only,
        deband=deband,
        map_chunks_fn=_map_chunks,
        single_fallback_fn=_single_fallback,
        reload_jobs_fn=jobs_vol.reload,
        commit_jobs_fn=jobs_vol.commit,
        auto_reason=auto_reason,
    )


@app.function(
    image=web_image,
    scaledown_window=120,
    volumes={"/jobs": jobs_vol},
)
@modal.concurrent(max_inputs=50)
@modal.asgi_app()
def web():
    from app_core.api import create_web_app

    async def _dispatch_job(engine: str = "fast_gan", **kwargs):
        if engine == "swap_30fps":
            return await upscale_cpu_swap_job.spawn.aio(**kwargs)
        if engine in {"fast_gan", "auto"}:
            return await upscale_parallel_coordinator_job.spawn.aio(engine=engine, **kwargs)
        return await upscale_video_job.spawn.aio(**kwargs)

    return create_web_app(
        ui_html_path=Path("/app/ui/index.html"),
        jobs_root=JOBS_DIR,
        spawn_fn=_dispatch_job,
        reload_vol_fn=jobs_vol.reload.aio,
        commit_vol_fn=jobs_vol.commit.aio,
    )
