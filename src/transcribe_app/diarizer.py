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
import functools

logger = logging.getLogger(__name__)

from dataclasses import dataclass
from pathlib import Path
from typing import List

# Проверка доступности зависимостей
try:
    import torch
    import torch.nn
except ImportError:
    raise ImportError(
        "torch не установлен. Установите: pip install torch"
    )

# Allowlist для классов, используемых при загрузке моделей (PyTorch 2.6+)
try:
    from torch.torch_version import TorchVersion
    torch.serialization.add_safe_globals([TorchVersion])
except (ImportError, AttributeError) as e:
    logger.warning(f"Не удалось добавить TorchVersion в safe_globals: {e}")

try:
    from pyannote.audio.core.task import Specifications, Problem, Resolution
    from pyannote.audio.core.model import Model
    torch.serialization.add_safe_globals([Specifications, Problem, Resolution, Model])
except (ImportError, AttributeError) as e:
    logger.warning(f"Не удалось добавить классы pyannote в safe_globals: {e}")

try:
    from huggingface_hub import login
except ImportError:
    raise ImportError(
        "huggingface_hub не установлен. Установите: pip install huggingface_hub"
    )

try:
    from pyannote.audio import Pipeline
except ImportError:
    raise ImportError(
        "pyannote.audio не установлен. Установите: pip install pyannote.audio"
    )

# Исправление ошибки weights_only load failed в PyTorch 2.6+
# Переопределяем torch.load для использования weights_only=False по умолчанию
# Это необходимо для загрузки моделей pyannote.audio, которые содержат
# сериализованные объекты, не поддерживаемые в режиме weights_only
# Сохраняем оригинальную функцию для возможного восстановления
_original_torch_load = torch.load

@functools.wraps(_original_torch_load)
def _patched_torch_load(*args, **kwargs):
    # Если weights_only не указан явно, используем False
    if 'weights_only' not in kwargs:
        kwargs['weights_only'] = False
    return _original_torch_load(*args, **kwargs)

torch.load = _patched_torch_load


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
        device: str = "auto",
    ) -> None:
        """
        Инициализировать диаризер.
        
        Args:
            hf_token: Токен доступа к Hugging Face
            max_speakers: Максимальное количество спикеров
            device: Устройство вычислений (auto|mps|cpu)
        """
        self.hf_token = hf_token
        self.max_speakers = max_speakers
        self.device = device
        self._pipeline = None
    
    def _resolve_device(self) -> torch.device:
        if self.device == "auto":
            if torch.backends.mps.is_available():
                return torch.device("mps")
            return torch.device("cpu")
        return torch.device(self.device)

    def _load_pipeline(self) -> Pipeline:
        """Загрузить пайплайн pyannote.audio."""
        if self._pipeline is None:
            # Авторизация в Hugging Face
            login(token=self.hf_token)
            
            # Загрузка пайплайна
            logger.info("Загрузка пайплайна pyannote/speaker-diarization-3.1...")
            logger.info("PyTorch torch.load patched: weights_only=False (default override)")
            self._pipeline = Pipeline.from_pretrained(
                "pyannote/speaker-diarization-3.1",
                use_auth_token=self.hf_token,
            )

            # Перевод пайплайна на устройство (MPS/CPU)
            try:
                device = self._resolve_device()
                self._pipeline.to(device)
                logger.info(f"Pyannote pipeline device: {device}")
            except Exception as exc:
                logger.warning(f"Не удалось перенести pipeline на устройство: {exc}")
            
            # Установка количества спикеров выполняется при вызове pipeline
            # (в pyannote.audio 3.x нет params_diarization)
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
        if self.max_speakers > 0:
            diarization = pipeline(
                str(audio_path),
                min_speakers=1,
                max_speakers=self.max_speakers,
            )
        else:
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


def apply_diarization(
    audio_path: str | Path,
    hf_token: str,
    max_speakers: int = 4,
    gap_threshold: float = 0.4,
    device: str = "auto",
) -> List[SpeakerSegment]:
    """
    Выполнить полный пайплайн диаризации аудио.
    
    Удобная функция для выполнения диаризации без необходимости
    создания экземпляра PyannoteDiarizer.
    
    Args:
        audio_path: Путь к аудиофайлу (WAV)
        hf_token: Токен доступа к Hugging Face
        max_speakers: Максимальное количество спикеров
        gap_threshold: Порог для объединения соседних сегментов (сек)
        
    Returns:
        Список объединённых сегментов диаризации
        
    Raises:
        ValueError: Если HF_TOKEN не установлен
        ImportError: Если зависимости не установлены
    """
    if not hf_token:
        raise ValueError("HF_TOKEN не установлен. Для диаризации необходимо установить переменную окружения HF_TOKEN")
    
    diarizer = PyannoteDiarizer(
        hf_token=hf_token,
        max_speakers=max_speakers,
        device=device,
    )
    speaker_segments = diarizer.diarize(audio_path)
    
    # Объединение соседних сегментов одного спикера
    merged_segments = merge_speaker_segments(speaker_segments, gap_threshold=gap_threshold)
    
    return merged_segments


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


def find_dominant_speaker(
    start: float,
    end: float,
    speaker_segments: list,
) -> str:
    """
    Найти доминирующего спикера для интервала.
    
    Вычисляет перекрытие между ASR сегментом и каждым
    сегментом диаризации, возвращает спикера с максимальным
    перекрытием.
    
    Args:
        start: Начало интервала (сек)
        end: Конец интервала (сек)
        speaker_segments: Список сегментов диаризации
        
    Returns:
        Идентификатор доминирующего спикера
    """
    speaker_overlap: dict[str, float] = {}
    
    for spk_seg in speaker_segments:
        overlap_start = max(start, spk_seg.start_sec)
        overlap_end = min(end, spk_seg.end_sec)
        
        if overlap_start < overlap_end:
            overlap = overlap_end - overlap_start
            speaker_overlap[spk_seg.speaker] = speaker_overlap.get(spk_seg.speaker, 0) + overlap
    
    if not speaker_overlap:
        return "SPK?"
    
    return max(speaker_overlap.items(), key=lambda x: x[1])[0]


def split_segment_by_speakers(
    asr_segment,
    speaker_segments: list,
    min_segment_duration: float = 3.0,
) -> list:
    """
    Разбить ASR-сегмент на части по границам смены спикеров.
    
    Если ASR-сегмент перекрывается с несколькими сегментами диаризации
    разных спикеров, разбивает его на части. Текст распределяется
    пропорционально длительности каждой части с учетом границ слов.
    
    Временные метки берутся из исходного ASR-сегмента, а не из диаризации,
    чтобы избежать разрыва слов.
    
    Args:
        asr_segment: ASR сегмент для разбиения
        speaker_segments: Список сегментов диаризации
        min_segment_duration: Минимальная длительность сегмента (сек)
        
    Returns:
        Список сегментов (может быть один, если смены спикера нет)
    """
    from .transcriber import Segment
    
    # Найти все сегменты диаризации, которые перекрываются с ASR-сегментом
    overlapping = []
    for spk_seg in speaker_segments:
        overlap_start = max(asr_segment.start_sec, spk_seg.start_sec)
        overlap_end = min(asr_segment.end_sec, spk_seg.end_sec)
        
        if overlap_start < overlap_end:
            overlapping.append({
                'speaker': spk_seg.speaker,
                'start': overlap_start,
                'end': overlap_end,
                'duration': overlap_end - overlap_start
            })
    
    if not overlapping:
        # Нет перекрытий - возвращаем исходный сегмент с неизвестным спикером
        asr_segment.speaker = "SPK?"
        return [asr_segment]
    
    # Сортировка по времени начала
    overlapping.sort(key=lambda x: x['start'])
    
    # Если только один спикер - не разбиваем
    unique_speakers = set(o['speaker'] for o in overlapping)
    if len(unique_speakers) == 1:
        asr_segment.speaker = overlapping[0]['speaker']
        return [asr_segment]
    
    # Объединить соседние сегменты одного спикера
    merged = [overlapping[0]]
    for curr in overlapping[1:]:
        last = merged[-1]
        # Если тот же спикер и сегменты близко - объединяем
        if curr['speaker'] == last['speaker'] and curr['start'] - last['end'] < 1.0:
            merged[-1] = {
                'speaker': last['speaker'],
                'start': last['start'],
                'end': max(last['end'], curr['end']),
                'duration': max(last['end'], curr['end']) - last['start']
            }
        else:
            merged.append(curr)
    
    # Фильтровать слишком короткие сегменты
    merged = [m for m in merged if m['duration'] >= min_segment_duration]
    
    if not merged:
        # Все сегменты слишком короткие - возвращаем исходный
        asr_segment.speaker = find_dominant_speaker(
            asr_segment.start_sec, asr_segment.end_sec, speaker_segments
        )
        return [asr_segment]
    
    # Если после фильтрации остался один спикер - не разбиваем
    unique_speakers = set(m['speaker'] for m in merged)
    if len(unique_speakers) == 1:
        asr_segment.speaker = merged[0]['speaker']
        return [asr_segment]
    
    # Разбить текст пропорционально длительности с учетом границ слов
    total_duration = asr_segment.end_sec - asr_segment.start_sec
    text = asr_segment.text
    words = text.split()
    total_words = len(words)
    
    if total_words == 0:
        # Пустой текст
        asr_segment.speaker = merged[0]['speaker']
        return [asr_segment]
    
    results = []
    word_index = 0
    current_time = asr_segment.start_sec
    
    for i, part in enumerate(merged):
        # Вычислить количество слов для этой части
        ratio = part['duration'] / total_duration if total_duration > 0 else 1.0 / len(merged)
        part_words_count = int(total_words * ratio)
        
        # Для последней части - взять все оставшиеся слова
        if i == len(merged) - 1:
            part_words_count = total_words - word_index
        
        # Минимум 1 слово на сегмент
        if part_words_count < 1 and word_index < total_words:
            part_words_count = 1
        
        # Извлечь слова для этой части
        part_words = words[word_index:word_index + part_words_count]
        word_index += part_words_count
        
        # Если слов нет - пропускаем
        if not part_words:
            continue
        
        part_text = " ".join(part_words)
        
        # Вычислить временные метки для этой части на основе ASR-сегмента
        # Используем пропорцию слов, а не времени диаризации
        part_duration = total_duration * (len(part_words) / total_words)
        part_start = current_time
        part_end = min(current_time + part_duration, asr_segment.end_sec)
        current_time = part_end
        
        # Создать новый сегмент
        new_segment = Segment(
            start_sec=part_start,
            end_sec=part_end,
            text=part_text,
            speaker=part['speaker']
        )
        results.append(new_segment)
    
    return results if results else [asr_segment]


def assign_speakers_to_segments(
    asr_segments: list,
    speaker_segments: list,
    split_on_speaker_change: bool = True,
) -> list:
    """
    Сопоставить спикеров с ASR сегментами по временным интервалам.
    
    Для каждого ASR сегмента находится доминирующий спикер
    по максимальному перекрытию временных интервалов.
    
    Если split_on_speaker_change=True, длинные ASR-сегменты,
    содержащие речь нескольких спикеров, будут разбиты на части.
    
    Args:
        asr_segments: Список ASR сегментов
        speaker_segments: Список сегментов диаризации
        split_on_speaker_change: Разбивать ли сегменты при смене спикера
        
    Returns:
        Список ASR сегментов с назначенными спикерами
    """
    results: list = []

    if logger.isEnabledFor(logging.DEBUG):
        starts = [seg.start_sec for seg in asr_segments]
        inversions = [
            (idx - 1, idx, starts[idx - 1], starts[idx])
            for idx in range(1, len(starts))
            if starts[idx] < starts[idx - 1]
        ]
        if inversions:
            logger.debug(
                "ASR segments order issue: %d inversions detected (first=%s)",
                len(inversions),
                inversions[:5],
            )
        else:
            logger.debug("ASR segments sorted by start_sec (count=%d)", len(starts))

    for asr_seg in asr_segments:
        if split_on_speaker_change:
            # Разбить сегмент по границам смены спикеров
            split_segments = split_segment_by_speakers(asr_seg, speaker_segments)
            results.extend(split_segments)
        else:
            # Находим доминирующего спикера для всего ASR-сегмента
            speaker = find_dominant_speaker(asr_seg.start_sec, asr_seg.end_sec, speaker_segments)
            asr_seg.speaker = speaker
            results.append(asr_seg)
    
    # Сортировка результатов по времени начала для гарантии корректного порядка
    results.sort(key=lambda x: x.start_sec)

    if logger.isEnabledFor(logging.DEBUG):
        starts = [seg.start_sec for seg in results]
        inversions = [
            (idx - 1, idx, starts[idx - 1], starts[idx])
            for idx in range(1, len(starts))
            if starts[idx] < starts[idx - 1]
        ]
        if inversions:
            logger.debug(
                "Diarized segments order issue: %d inversions detected (first=%s)",
                len(inversions),
                inversions[:5],
            )
        else:
            logger.debug("Diarized segments sorted by start_sec (count=%d)", len(starts))
    
    logger.info(f"Диаризация: {len(asr_segments)} ASR сегментов -> {len(results)} сегментов с спикерами")

    return results
