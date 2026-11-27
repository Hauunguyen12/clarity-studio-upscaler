import json
import time
from pathlib import Path
from typing import Callable


def _events_file(jobs_root: Path) -> Path:
    return jobs_root / "_telemetry.jsonl"


def log_job_event(
    jobs_root: Path,
    record: dict,
    commit_fn: Callable[[], None] | None = None,
) -> None:
    record = {**record, "ts": int(time.time())}
    path = _events_file(jobs_root)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    if commit_fn is not None:
        commit_fn()


def update_job_feedback(
    jobs_root: Path,
    job_id: str,
    rating: str,
    commit_fn: Callable[[], None] | None = None,
) -> None:
    log_job_event(
        jobs_root,
        {"type": "feedback", "job_id": job_id, "rating": rating},
        commit_fn=commit_fn,
    )


def summarize_telemetry(jobs_root: Path) -> dict:
    path = _events_file(jobs_root)
    if not path.exists():
        return {"total_jobs": 0, "avg_ssim": None, "total_est_usd": 0.0, "likes": 0, "dislikes": 0}

    jobs = 0
    ssim_vals: list[float] = []
    total_usd = 0.0
    ratings: dict[str, str] = {}
    job_records: list[dict] = []

    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        if ev.get("type") == "feedback":
            if ev.get("job_id") and ev.get("rating") in {"up", "down"}:
                ratings[ev["job_id"]] = ev["rating"]
        else:
            jobs += 1
            job_records.append(ev)
            if isinstance(ev.get("ssim"), (int, float)):
                ssim_vals.append(float(ev["ssim"]))
            if isinstance(ev.get("elapsed_sec"), (int, float)):
                total_usd += float(ev["elapsed_sec"]) * 0.000222

    by_engine: dict[str, dict] = {}
    for ev in job_records:
        eng = ev.get("engine") or "unknown"
        b = by_engine.setdefault(
            eng,
            {"jobs": 0, "ssim_sum": 0.0, "ssim_cnt": 0, "est_usd": 0.0, "likes": 0, "dislikes": 0},
        )
        b["jobs"] += 1
        if isinstance(ev.get("ssim"), (int, float)):
            b["ssim_sum"] += float(ev["ssim"])
            b["ssim_cnt"] += 1
        if isinstance(ev.get("elapsed_sec"), (int, float)):
            b["est_usd"] += float(ev["elapsed_sec"]) * 0.000222
        r = ratings.get(ev.get("job_id", ""))
        if r == "up":
            b["likes"] += 1
        elif r == "down":
            b["dislikes"] += 1

    engine_summary = {
        eng: {
            "jobs": b["jobs"],
            "avg_ssim": round(b["ssim_sum"] / b["ssim_cnt"], 3) if b["ssim_cnt"] else None,
            "est_usd": round(b["est_usd"], 4),
            "likes": b["likes"],
            "dislikes": b["dislikes"],
        }
        for eng, b in by_engine.items()
    }

    likes = sum(1 for r in ratings.values() if r == "up")
    dislikes = sum(1 for r in ratings.values() if r == "down")
    return {
        "total_jobs": jobs,
        "avg_ssim": round(sum(ssim_vals) / len(ssim_vals), 3) if ssim_vals else None,
        "total_est_usd": round(total_usd, 4),
        "likes": likes,
        "dislikes": dislikes,
        "by_engine": engine_summary,
    }
