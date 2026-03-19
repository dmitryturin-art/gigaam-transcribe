from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import soundfile as sf

from .utils import ensure_dir


@dataclass
class ChunkInfo:
    path: Path
    start_sec: float
    end_sec: float


def get_wav_duration(path: Path) -> float:
    info = sf.info(str(path))
    return info.frames / info.samplerate


def chunk_wav(
    wav_path: Path,
    work_dir: Path,
    chunk_minutes: int,
) -> Iterable[ChunkInfo]:
    ensure_dir(work_dir)
    duration = get_wav_duration(wav_path)
    chunk_seconds = max(60, chunk_minutes * 60)
    total_chunks = int(math.ceil(duration / chunk_seconds))

    with sf.SoundFile(str(wav_path), mode="r") as src:
        samplerate = src.samplerate
        channels = src.channels
        for idx in range(total_chunks):
            start_sec = idx * chunk_seconds
            end_sec = min(duration, (idx + 1) * chunk_seconds)
            start_frame = int(start_sec * samplerate)
            end_frame = int(end_sec * samplerate)
            frames = end_frame - start_frame

            src.seek(start_frame)
            data = src.read(frames)

            chunk_path = work_dir / f"chunk_{idx:04d}.wav"
            sf.write(
                str(chunk_path),
                data,
                samplerate,
                format="WAV",
                subtype="PCM_16",
            )

            yield ChunkInfo(path=chunk_path, start_sec=start_sec, end_sec=end_sec)
