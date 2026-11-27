import inspect
import json
import shutil
import time
from pathlib import Path
from typing import Any, Callable

from .config import JOB_TTL_SECONDS


async def maybe_await(fn: Callable[..., Any] | None, *args: Any, **kwargs: Any) -> Any:
    if fn is None:
        return None
    res = fn(*args, **kwargs)
    if inspect.isawaitable(res):
        return await res
    return res


def write_status(
    job_dir: Path,
    payload: dict,
    commit_fn: Callable[[], None] | None = None,
) -> None:
    status_file = job_dir / "status.json"
    tmp_file = job_dir / "status.json.tmp"
    tmp_file.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    tmp_file.replace(status_file)
    if commit_fn is not None:
        commit_fn()


def read_status(job_dir: Path) -> dict | None:
    status_file = job_dir / "status.json"
    if not status_file.exists():
        return None
    return json.loads(status_file.read_text(encoding="utf-8"))


def cleanup_old_jobs(
    jobs_root: Path,
    commit_fn: Callable[[], None] | None = None,
) -> None:
    if not jobs_root.exists():
        return
    cutoff = time.time() - JOB_TTL_SECONDS
    changed = False
    for entry in jobs_root.iterdir():
        if entry.is_dir() and entry.stat().st_mtime < cutoff:
            shutil.rmtree(entry, ignore_errors=True)
            changed = True
    if changed and commit_fn is not None:
        commit_fn()
