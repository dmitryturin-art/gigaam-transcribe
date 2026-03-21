from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterable

from .transcriber import Segment
from .utils import format_timestamp

logger = logging.getLogger(__name__)


def assemble_segments(segments: Iterable[Segment], output_path: Path) -> Path:
    """
    Собрать сегменты в итоговый текст с таймкодами.
    
    Если у сегментов есть информация о спикере (speaker),
    добавляет её в вывод в формате:
        [HH:MM:SS.mmm - HH:MM:SS.mmm] SPK1: текст
    
    Args:
        segments: Итерируемый список сегментов
        output_path: Путь к выходному файлу
        
    Returns:
        Путь к созданному файлу
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    segment_list = list(segments)
    if not segment_list:
        raise ValueError("Пустой результат транскрипции: нет сегментов для записи")

    # Сортировка сегментов по времени начала для гарантии корректного порядка
    segment_list.sort(key=lambda x: x.start_sec)

    if logger.isEnabledFor(logging.DEBUG):
        starts = [seg.start_sec for seg in segment_list]
        inversions = [
            (idx - 1, idx, starts[idx - 1], starts[idx])
            for idx in range(1, len(starts))
            if starts[idx] < starts[idx - 1]
        ]
        if inversions:
            logger.debug(
                "Assemble segments order issue: %d inversions detected (first=%s)",
                len(inversions),
                inversions[:5],
            )
        else:
            logger.debug("Assemble segments sorted by start_sec (count=%d)", len(starts))

    lines = []
    for seg in segment_list:
        start = format_timestamp(seg.start_sec)
        end = format_timestamp(seg.end_sec)
        
        if seg.speaker:
            lines.append(f"[{start} - {end}] {seg.speaker}: {seg.text}")
        else:
            lines.append(f"[{start} - {end}] {seg.text}")

    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output_path
