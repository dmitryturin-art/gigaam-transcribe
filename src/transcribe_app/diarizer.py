"""
Диаризация спикеров на основе pyannote.audio.

Pyannote.audio предоставляет state-of-the-art модели для диаризации,
доступные через Hugging Face. Требуется принятие лицензионного соглашения
и токен доступа.

Ссылки:
- https://huggingface.co/pyannote/speaker-diarization-3.1
- https://huggingface.co/pyannote/segmentation-3.0
"""

from __future__ import annotations

import logging
import torch
from dataclasses import dataclass
from pathlib import Path
from typing import List

from huggingface_hub import login
from pyannote.audio import Pipeline

# Исправление ошибки weights_only load failed в PyTorch 2.6+
# Добавляем необходимые классы pyannote в безопасные глобальные объекты
try:
    from torch.torch_version import TorchVersion
    torch.serialization.add_safe_globals([TorchVersion])
except (ImportError, AttributeError):
    pass

# Добавляем классы pyannote.audio в безопасные глобальные объекты
try:
    from pyannote.audio.core.task import Specifications
    from pyannote.audio.core.model import Model
    torch.serialization.add_safe_globals([Specifications, Model])
except (ImportError, AttributeError):
    pass

logger = logging.getLogger(__name__)


@dataclass
class SpeakerSegment:
    """Сегмент диаризации с идентификатором спикера."""
    speaker: str
    start_sec: float
    end_sec: float


class PyannoteDiarizer:
    """
    Диаризер на базе pyannote.audio.
    
    Использует предобученную модель speaker-diarization-3.1,
    которая включает segmentation, embedding и clustering.
    
    Пример использования:
        from .diarizer import PyannoteDiarizer
        
        diarizer = PyannoteDiarizer(
            hf_token="YOUR_HF_TOKEN",
            max_speakers=4,
        )
        speaker_segments = diarizer.diarize("audio.wav")
    """
    
    def __init__(
        self,
        hf_token: str,
        max_speakers: int = 4,
    ) -> None:
        """
        Инициализировать диаризер.
        
        Args:
            hf_token: Токен доступа к Hugging Face
            max_speakers: Максимальное количество спикеров
        """
        self.hf_token = hf_token
        self.max_speakers = max_speakers
        self._pipeline = None
    
    def _load_pipeline(self) -> Pipeline:
        """Загрузить пайплайн pyannote.audio."""
        if self._pipeline is None:
            # Авторизация в Hugging Face
            login(token=self.hf_token)
            
            # Загрузка пайплайна
            logger.info("Загрузка пайплайна pyannote/speaker-diarization-3.1...")
            self._pipeline = Pipeline.from_pretrained(
                "pyannote/speaker-diarization-3.1",
                use_auth_token=self.hf_token,
            )
            
            # Установка количества спикеров (опционально)
            # Если max_speakers не указан, модель сама оценит количество
            if self.max_speakers > 0:
                self._pipeline.params_diarization.min_speakers = 1
                self._pipeline.params_diarization.max_speakers = self.max_speakers
            
            logger.info(f"Пайплайн загружен (max_speakers={self.max_speakers})")
        
        return self._pipeline
    
    def diarize(self, audio_path: str | Path) -> List[SpeakerSegment]:
        """
        Выполнить диаризацию аудиофайла.
        
        Args:
            audio_path: Путь к аудиофайлу (WAV)
            
        Returns:
            Список сегментов диаризации с идентификаторами спикеров
        """
        pipeline = self._load_pipeline()
        
        audio_path = Path(audio_path)
        logger.info(f"Выполнение диаризации: {audio_path}")
        
        # Выполнение диаризации
        diarization = pipeline(str(audio_path))
        
        # Преобразование в список SpeakerSegment
        segments: List[SpeakerSegment] = []
        for turn, _, speaker in diarization.itertracks(yield_label=True):
            segments.append(SpeakerSegment(
                speaker=speaker,
                start_sec=turn.start,
                end_sec=turn.end,
            ))
        
        logger.info(f"Диаризация завершена: {len(segments)} сегментов")
        
        # Логирование распределения спикеров
        speaker_counts = {}
        for seg in segments:
            speaker_counts[seg.speaker] = speaker_counts.get(seg.speaker, 0) + 1
        logger.info(f"Распределение спикеров: {speaker_counts}")
        
        return segments


def merge_speaker_segments(
    segments: List[SpeakerSegment],
    gap_threshold: float = 0.4,
) -> List[SpeakerSegment]:
    """
    Объединить соседние сегменты одного спикера с небольшим зазором.
    
    Args:
        segments: Список сегментов диаризации
        gap_threshold: Максимальный зазор между сегментами для объединения (сек)
        
    Returns:
        Список объединённых сегментов
    """
    if not segments:
        return []
    
    # Сортировка по времени начала
    sorted_segments = sorted(segments, key=lambda x: x.start_sec)
    
    merged: List[SpeakerSegment] = [sorted_segments[0]]
    
    for seg in sorted_segments[1:]:
        last = merged[-1]
        gap = seg.start_sec - last.end_sec
        
        # Если тот же спикер и зазор меньше порога - объединяем
        if seg.speaker == last.speaker and gap <= gap_threshold:
            merged[-1] = SpeakerSegment(
                speaker=last.speaker,
                start_sec=last.start_sec,
                end_sec=max(last.end_sec, seg.end_sec),
            )
        else:
            merged.append(seg)
    
    logger.info(f"Объединение сегментов: {len(segments)} -> {len(merged)}")
    return merged
