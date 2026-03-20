from __future__ import annotations

from pathlib import Path
from typing import Iterable

from .transcriber import Segment
from .utils import format_timestamp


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

    lines = []
    for seg in segments:
        start = format_timestamp(seg.start_sec)
        end = format_timestamp(seg.end_sec)
        
        if seg.speaker:
            lines.append(f"[{start} - {end}] {seg.speaker}: {seg.text}")
        else:
            lines.append(f"[{start} - {end}] {seg.text}")

    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output_path
