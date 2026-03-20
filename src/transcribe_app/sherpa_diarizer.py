from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import List

import sherpa_onnx

logger = logging.getLogger(__name__)


@dataclass
class SpeakerSegment:
    """Сегмент диаризации с информацией о спикере."""
    
    speaker: str
    start_sec: float
    end_sec: float
    
    def __repr__(self) -> str:
        return f"SpeakerSegment(speaker={self.speaker}, {self.start_sec:.2f}s-{self.end_sec:.2f}s)"


@dataclass
class SherpaDiarizerConfig:
    """Конфигурация диаризера Sherpa-ONNX."""
    
    speaker_embedding_model: Path
    
    # Параметры диаризации
    num_speakers: int | None = None  # None = авто-определение
    max_speakers: int = 4
    min_speaker_duration: float = 0.5  # Минимальная длительность спикера в секундах
    
    # Параметры VAD (Voice Activity Detection)
    use_vad: bool = True
    vad_threshold: float = 0.5


class SherpaDiarizer:
    """
    Диаризация спикеров через Sherpa-ONNX.
    
    Использует модель speaker embedding для определения и разделения
    речи различных спикеров в аудио.
    
    Пример использования:
        config = SherpaDiarizerConfig(
            speaker_embedding_model=Path("models/speaker-embedding.onnx"),
            max_speakers=4,
        )
        diarizer = SherpaDiarizer(config)
        segments = diarizer.diarize(Path("audio.wav"))
    """
    
    def __init__(self, config: SherpaDiarizerConfig) -> None:
        """
        Инициализировать диаризер.
        
        Args:
            config: Конфигурация диаризера
        """
        self.config = config
        self._diarizer = self._create_diarizer()
    
    def _create_diarizer(self) -> sherpa_onnx.SpeakerDiarizer:
        """
        Создать экземпляр SpeakerDiarizer.
        
        Returns:
            Настроенный экземпляр диаризера
        """
        # Конфигурация VAD (опционально)
        vad_config = None
        if self.config.use_vad:
            vad_config = sherpa_onnx.SileroVadModelConfig(
                model=str(Path(__file__).parent / "models" / "silero_vad.onnx"),
                threshold=self.config.vad_threshold,
            )
        
        # Конфигурация диаризации
        # Используем CircularCacheSpeakerDiarizationConfig
        diarizer_config = sherpa_onnx.CircularCacheSpeakerDiarizationConfig(
            embedding_model=str(self.config.speaker_embedding_model),
            num_speakers=self.config.num_speakers or 0,  # 0 = авто-определение
            max_speakers=self.config.max_speakers,
        )
        
        # Создание диаризера
        if vad_config:
            return sherpa_onnx.SpeakerDiarizer(
                diarization_config=diarizer_config,
                vad_config=vad_config,
            )
        else:
            return sherpa_onnx.SpeakerDiarizer(
                diarization_config=diarizer_config,
            )
    
    def diarize(self, wav_path: Path) -> List[SpeakerSegment]:
        """
        Выполнить диаризацию аудио файла.
        
        Args:
            wav_path: Путь к WAV файлу
            
        Returns:
            Список сегментов с информацией о спикерах
        """
        try:
            # Чтение аудио
            audio = sherpa_onnx.read_audio(str(wav_path))
            
            # Обработка аудио
            self._diarizer.process(audio)
            
            # Получение результатов
            raw_segments = self._diarizer.get_speaker_segments()
            
            # Преобразование в SpeakerSegment
            segments = [
                SpeakerSegment(
                    speaker=f"SPK{seg.speaker}",
                    start_sec=round(seg.start, 3),
                    end_sec=round(seg.end, 3),
                )
                for seg in raw_segments
            ]
            
            # Сортировка по времени начала
            segments.sort(key=lambda x: x.start_sec)
            
            # Фильтрация слишком коротких сегментов
            segments = [
                seg for seg in segments
                if (seg.end_sec - seg.start_sec) >= self.config.min_speaker_duration
            ]
            
            logger.info(f"Диаризация завершена: {len(segments)} сегментов")
            
            return segments
            
        except Exception as exc:
            logger.error(f"Ошибка диаризации {wav_path}: {exc}")
            raise
    
    @classmethod
    def from_model_path(
        cls,
        speaker_embedding_model: Path,
        max_speakers: int = 4,
        num_speakers: int | None = None,
    ) -> "SherpaDiarizer":
        """
        Создать диаризер из пути к модели.
        
        Args:
            speaker_embedding_model: Путь к модели speaker embedding
            max_speakers: Максимальное количество спикеров
            num_speakers: Количество спикеров (None = авто-определение)
            
        Returns:
            Настроенный экземпляр SherpaDiarizer
        """
        config = SherpaDiarizerConfig(
            speaker_embedding_model=speaker_embedding_model,
            max_speakers=max_speakers,
            num_speakers=num_speakers,
        )
        return cls(config)


def merge_speaker_segments(
    segments: List[SpeakerSegment],
    gap_threshold: float = 0.3,
) -> List[SpeakerSegment]:
    """
    Объединить соседние сегменты одного спикера.
    
    Если между двумя сегментами одного спикера меньше gap_threshold,
    они объединяются в один сегмент.
    
    Args:
        segments: Список сегментов для объединения
        gap_threshold: Максимальный разрыв для объединения (сек)
        
    Returns:
        Объединённый список сегментов
    """
    if not segments:
        return []
    
    # Сортировка по времени начала
    sorted_segments = sorted(segments, key=lambda x: x.start_sec)
    
    merged: List[SpeakerSegment] = []
    current = sorted_segments[0]
    
    for next_seg in sorted_segments[1:]:
        if (
            next_seg.speaker == current.speaker
            and (next_seg.start_sec - current.end_sec) <= gap_threshold
        ):
            # Объединение сегментов
            current = SpeakerSegment(
                speaker=current.speaker,
                start_sec=current.start_sec,
                end_sec=max(current.end_sec, next_seg.end_sec),
            )
        else:
            # Сохранение текущего и переход к следующему
            merged.append(current)
            current = next_seg
    
    merged.append(current)
    return merged
