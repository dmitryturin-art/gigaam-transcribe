from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional


@dataclass
class AppConfig:
    # Основные настройки ASR
    model_id: str = "/Users/dmitrijturin/.cache/huggingface/hub/models--ai-sage--GigaAM-v3/snapshots/ec1dc1f01d0d627ab2c0d3acc1e235702300d95e/"
    #  model_id: str = "ai-sage/GigaAM-v3"
    device: str = "auto"  # auto|mps|cpu
    chunk_minutes: int = 15
    sample_rate: int = 16000
    channels: int = 1
    sample_format: str = "s16"
    keep_wav: bool = False
    work_dir: Optional[Path] = None
    
