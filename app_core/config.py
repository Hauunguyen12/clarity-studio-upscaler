import os
from pathlib import Path

APP_NAME = "seedvr2-video-upscaler"
DEFAULT_PASSWORD = os.environ.get("APP_PASSWORD", "seedvr2-1234")

MAX_FILE_BYTES = 150 * 1024 * 1024
JOB_TTL_SECONDS = 24 * 3600

MODELS_DIR = Path("/models")
JOBS_DIR = Path("/jobs")
SEEDVR2_DIR = Path("/opt/seedvr2")
