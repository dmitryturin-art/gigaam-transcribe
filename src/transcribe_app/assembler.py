from __future__ import annotations

from pathlib import Path
from typing import Iterable

from .transcriber import Segment
from .utils import format_timestamp


def assemble_segments(segments: Iterable[Segment], output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    lines = []
    for seg in segments:
        start = format_timestamp(seg.start_sec)
        end = format_timestamp(seg.end_sec)
        lines.append(f"[{start} - {end}] {seg.text}")

    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output_path
