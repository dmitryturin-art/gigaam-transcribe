from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Sized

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


class ChunkIterator(Sized):
    """An iterable chunk stream with known total length."""

    def __init__(self, wav_path: Path, work_dir: Path, chunk_minutes: int) -> None:
        self._wav_path = wav_path
        self._work_dir = work_dir
        self._chunk_minutes = chunk_minutes

        ensure_dir(work_dir)
        duration = get_wav_duration(wav_path)
        chunk_seconds = max(60, chunk_minutes * 60)
        self._chunk_seconds = chunk_seconds
        self._duration = duration
        self._total_chunks = int(math.ceil(duration / chunk_seconds))

    def __len__(self) -> int:  # Sized
        return self._total_chunks

    def __iter__(self) -> Iterator[ChunkInfo]:
        with sf.SoundFile(str(self._wav_path), mode="r") as src:
            samplerate = src.samplerate
            for idx in range(self._total_chunks):
                start_sec = idx * self._chunk_seconds
                end_sec = min(self._duration, (idx + 1) * self._chunk_seconds)
                start_frame = int(start_sec * samplerate)
                end_frame = int(end_sec * samplerate)
                frames = end_frame - start_frame

                src.seek(start_frame)
                data = src.read(frames)

                chunk_path = self._work_dir / f"chunk_{idx:04d}.wav"
                sf.write(
                    str(chunk_path),
                    data,
                    samplerate,
                    format="WAV",
                    subtype="PCM_16",
                )

                yield ChunkInfo(path=chunk_path, start_sec=start_sec, end_sec=end_sec)


def chunk_wav(
    wav_path: Path,
    work_dir: Path,
    chunk_minutes: int,
) -> ChunkIterator:
    """Split WAV into chunks and yield chunk metadata.

    Returns an iterable with a known length, so progress bars can work without
    materializing the full chunk list.
    """

    return ChunkIterator(wav_path=wav_path, work_dir=work_dir, chunk_minutes=chunk_minutes)
