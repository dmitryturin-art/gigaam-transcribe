from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional


@dataclass
class AppConfig:
    # Основные настройки ASR
    model_id: str = "ai-sage/GigaAM-v3"
    device: str = "auto"  # auto|mps|cpu
    chunk_minutes: int = 15
    sample_rate: int = 16000
    channels: int = 1
    sample_format: str = "s16"
    keep_wav: bool = False
    work_dir: Optional[Path] = None
    
