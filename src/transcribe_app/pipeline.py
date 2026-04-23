from __future__ import annotations

import logging
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Optional

from .assembler import assemble_segments
from .chunker import ChunkInfo, chunk_wav
from .config import AppConfig
from .converter import convert_m4a_to_wav
from .transcriber import GigaAMTranscriber, Segment
from .utils import ensure_dir

logger = logging.getLogger(__name__)


ProgressCallback = Callable[[int, int], None]
StageCallback = Callable[[str, Optional[int]], None]


@dataclass(frozen=True)
class TranscriptionPaths:
    input_path: Path
    work_dir: Path
    wav_path: Path
    chunks_dir: Path


def _cleanup_file(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError:
        logger.warning("Failed to delete file: %s", path, exc_info=True)


def _cleanup_dir(path: Path) -> None:
    try:
        shutil.rmtree(path, ignore_errors=True)
    except OSError:
        logger.warning("Failed to delete directory: %s", path, exc_info=True)


def run_transcription(
    *,
    input_path: Path,
    output_path: Path,
    config: AppConfig,
    progress_cb: Optional[ProgressCallback] = None,
    stage_cb: Optional[StageCallback] = None,
    remove_input: bool = True,
) -> Path:
    """Run full transcription pipeline.

    Pipeline (same for CLI and Web):
      1) Convert input to WAV
      2) Split WAV into chunks
      3) Transcribe chunks with GigaAM model
      4) Assemble segments into output txt
      5) Cleanup temp files depending on config.keep_wav

    This function is intentionally conservative: it preserves existing behavior,
    but centralizes pipeline code and improves cleanup observability.
    """

    if config.work_dir is None:
        raise ValueError("config.work_dir must be set")

    ensure_dir(config.work_dir)

    paths = TranscriptionPaths(
        input_path=input_path,
        work_dir=config.work_dir,
        wav_path=config.work_dir / "input.wav",
        chunks_dir=config.work_dir / "chunks",
    )

    if stage_cb is not None:
        stage_cb("prepare", 0)

    try:
        convert_m4a_to_wav(paths.input_path, paths.wav_path, config)

        chunks: Iterable[ChunkInfo] = chunk_wav(paths.wav_path, paths.chunks_dir, config.chunk_minutes)

        if stage_cb is not None:
            stage_cb("asr", 0)

        transcriber = GigaAMTranscriber(model_id=config.model_id, device=config.device)
        segments = transcriber.transcribe_chunks(chunks, progress_cb=progress_cb)

        if not segments:
            raise ValueError("ASR вернул пустой результат: нет сегментов")

        if stage_cb is not None:
            stage_cb("assemble", 98)

        assemble_segments(segments, output_path)
        return output_path
    finally:
        # Cleanup should never crash the pipeline.
        if not config.keep_wav:
            _cleanup_file(paths.wav_path)

        _cleanup_dir(paths.chunks_dir)
        _cleanup_dir(paths.work_dir)

        if remove_input:
            _cleanup_file(paths.input_path)
