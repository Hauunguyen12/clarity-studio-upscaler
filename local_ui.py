from pathlib import Path
import uvicorn

from app_core.api import create_web_app
from app_core.jobs import write_status

BASE_DIR = Path(__file__).resolve().parent
LOCAL_JOBS_DIR = BASE_DIR / ".local_jobs"
LOCAL_JOBS_DIR.mkdir(exist_ok=True)


def _mock_spawn(job_id: str, **kwargs) -> None:
    write_status(
        LOCAL_JOBS_DIR / job_id,
        {
            "status": "failed",
            "progress": 100,
            "error": (
                "Đây là chế độ xem trước UI trên máy local (không có GPU Modal). "
                "Để chạy upscale thật, hãy dùng link *.modal.run đã deploy."
            ),
        },
    )


app = create_web_app(
    ui_html_path=BASE_DIR / "ui" / "index.html",
    jobs_root=LOCAL_JOBS_DIR,
    spawn_fn=_mock_spawn,
)

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
