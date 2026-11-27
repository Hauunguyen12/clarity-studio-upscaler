import shutil
import uuid
from pathlib import Path
from typing import Callable

from fastapi import FastAPI, File, Form, Header, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, HTMLResponse

from .config import DEFAULT_PASSWORD, MAX_FILE_BYTES
from .jobs import cleanup_old_jobs, maybe_await, read_status, write_status
from .telemetry import summarize_telemetry, update_job_feedback


def create_web_app(
    ui_html_path: Path,
    jobs_root: Path,
    spawn_fn: Callable[..., None],
    reload_vol_fn: Callable[[], None] | None = None,
    commit_vol_fn: Callable[[], None] | None = None,
    password: str = DEFAULT_PASSWORD,
) -> FastAPI:
    """Reusable FastAPI app factory for Modal, local preview, and future Telegram webhook."""
    api = FastAPI(title="SeedVR2 Video Upscaler API")

    def _check_auth(pw: str | None) -> None:
        if not pw or pw != password:
            raise HTTPException(status_code=401, detail="Unauthorized")

    @api.get("/", response_class=HTMLResponse)
    async def index():
        return HTMLResponse(
            content=ui_html_path.read_text(encoding="utf-8"),
            headers={"Cache-Control": "no-store"},
        )

    @api.post("/api/auth")
    async def auth(x_app_password: str | None = Header(default=None)):
        _check_auth(x_app_password)
        return {"ok": True}

    @api.post("/api/upscale")
    async def create_job(
        file: UploadFile = File(...),
        engine: str = Form("fast_gan"),
        dit_model: str = Form("seedvr2_ema_3b_fp16.safetensors"),
        resolution: int = Form(1080),
        batch_size: int = Form(5),
        temporal_overlap: int = Form(2),
        color_correction: str = Form("lab"),
        seed: int = Form(42),
        input_noise_scale: float = Form(0.0),
        latent_noise_scale: float = Form(0.0),
        target_fps: str = Form("original"),
        vae_tiling: bool = Form(True),
        uniform_batch_size: bool = Form(True),
        keep_audio: bool = Form(True),
        preview_only: bool = Form(False),
        deband: bool = Form(False),
        x_app_password: str | None = Header(default=None),
    ):
        _check_auth(x_app_password)

        job_id = uuid.uuid4().hex[:10]
        job_dir = jobs_root / job_id
        job_dir.mkdir(parents=True, exist_ok=True)

        ext = Path(file.filename or "input.mp4").suffix or ".mp4"
        input_filename = f"input{ext}"
        input_path = job_dir / input_filename

        total_bytes = 0
        with input_path.open("wb") as out:
            while chunk := await file.read(1024 * 1024):
                total_bytes += len(chunk)
                if total_bytes > MAX_FILE_BYTES:
                    out.close()
                    shutil.rmtree(job_dir, ignore_errors=True)
                    raise HTTPException(
                        status_code=413,
                        detail="File vượt quá giới hạn 150 MB.",
                    )
                out.write(chunk)

        cleanup_old_jobs(jobs_root)
        write_status(
            job_dir,
            {
                "status": "queued",
                "progress": 10,
                "message": "Đã nhận video, đang khởi động GPU L4...",
            },
        )
        await maybe_await(commit_vol_fn)

        call_obj = await maybe_await(
            spawn_fn,
            engine=engine,
            job_id=job_id,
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
            deband=deband,
        )
        print(f"[API] Spawned job_id={job_id} call={call_obj}")
        return {"job_id": job_id}

    @api.get("/api/status/{job_id}")
    async def job_status(
        job_id: str,
        x_app_password: str | None = Header(default=None),
    ):
        _check_auth(x_app_password)
        await maybe_await(reload_vol_fn)
        data = read_status(jobs_root / job_id)
        if data is None:
            raise HTTPException(status_code=404, detail="Job not found")
        return data

    @api.get("/api/download/{job_id}")
    async def download_result(
        job_id: str,
        pw: str | None = Query(default=None),
        x_app_password: str | None = Header(default=None),
    ):
        _check_auth(x_app_password or pw)
        await maybe_await(reload_vol_fn)
        output_file = jobs_root / job_id / "output.mp4"
        if not output_file.exists():
            raise HTTPException(status_code=404, detail="Output not ready")
        return FileResponse(
            path=str(output_file),
            media_type="video/mp4",
            filename=f"upscaled_{job_id}.mp4",
        )

    @api.post("/api/feedback/{job_id}")
    async def submit_feedback(
        job_id: str,
        rating: str = Form(...),
        x_app_password: str | None = Header(default=None),
    ):
        _check_auth(x_app_password)
        if rating not in {"up", "down"}:
            raise HTTPException(status_code=400, detail="Invalid rating")
        update_job_feedback(jobs_root, job_id, rating)
        await maybe_await(commit_vol_fn)
        return {"ok": True}

    @api.delete("/api/jobs/{job_id}")
    async def delete_job_files(
        job_id: str,
        x_app_password: str | None = Header(default=None),
    ):
        _check_auth(x_app_password)
        job_dir = jobs_root / job_id
        if job_dir.exists() and job_dir.is_dir():
            shutil.rmtree(job_dir, ignore_errors=True)
            await maybe_await(commit_vol_fn)
        return {"deleted": True}

    @api.get("/api/stats")
    async def get_stats(x_app_password: str | None = Header(default=None)):
        _check_auth(x_app_password)
        await maybe_await(reload_vol_fn)
        return summarize_telemetry(jobs_root)

    return api
