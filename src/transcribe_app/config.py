from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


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
    work_dir: Path | None = None
    
    # Настройки Sherpa-ONNX
    use_sherpa: bool = False
    sherpa_cache_dir: Path | None = None
    
    # Настройки диаризации
    diarization_enabled: bool = False
    diarization_max_speakers: int = 4
    diarization_min_duration: float = 0.5
