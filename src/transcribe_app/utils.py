from __future__ import annotations

import math
from pathlib import Path


def format_timestamp(seconds: float) -> str:
    seconds = max(0.0, seconds)
    ms = int(round((seconds - math.floor(seconds)) * 1000))
    total_seconds = int(math.floor(seconds))
    s = total_seconds % 60
    m = (total_seconds // 60) % 60
    h = total_seconds // 3600
    return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
