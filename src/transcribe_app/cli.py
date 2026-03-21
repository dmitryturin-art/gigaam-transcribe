from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Optional

import typer

from .assembler import assemble_segments
from .chunker import chunk_wav
from .config import AppConfig
from .converter import convert_m4a_to_wav
from .diarizer import PyannoteDiarizer, merge_speaker_segments, apply_diarization, assign_speakers_to_segments
from .transcriber import GigaAMTranscriber
from .transcriber import Segment
from .utils import ensure_dir

logger = logging.getLogger(__name__)

app = typer.Typer(add_completion=False)


@app.command()
def transcribe(
    input: Path = typer.Option(..., "--input", "-i", exists=True, readable=True),
    output: Path = typer.Option(..., "--output", "-o"),
    chunk_min: int = typer.Option(15, "--chunk-min", min=5, max=30),
    model_id: str = typer.Option("ai-sage/GigaAM-v3", "--model-id"),
    device: str = typer.Option("auto", "--device"),
    keep_wav: bool = typer.Option(False, "--keep-wav"),
    work_dir: Optional[Path] = typer.Option(None, "--work-dir"),
    
    # Настройки диаризации
    diarize: bool = typer.Option(False, "--diarize", help="Включить диаризацию спикеров (pyannote.audio)"),
    max_speakers: int = typer.Option(4, "--max-speakers", min=1, max=10, help="Максимальное количество спикеров"),
) -> None:
    """
    Транскрибация M4A в текст с таймкодами.
    
    Поддерживает два режима:
    - ASR: transformers (GigaAM-v3 через Hugging Face)
    - Диаризация: pyannote.audio (опционально, требует HF_TOKEN)
    
    При включении --diarize выполняется диаризация поверх результата ASR.
    Для работы диаризации необходимо установить переменную окружения HF_TOKEN
    с токеном доступа к Hugging Face.
    """

    # Проверка HF_TOKEN до начала транскрибации (если включена диаризация)
    if diarize:
        hf_token = os.environ.get("HF_TOKEN")
        if not hf_token:
            logger.error("HF_TOKEN не установлен. Для диаризации необходимо установить переменную окружения HF_TOKEN")
            raise ValueError("HF_TOKEN не установлен")

    config = AppConfig(
        model_id=model_id,
        device=device,
        chunk_minutes=chunk_min,
        keep_wav=keep_wav,
        work_dir=work_dir,
        use_sherpa=False,
        diarization_enabled=diarize,
        diarization_max_speakers=max_speakers,
    )

    if config.work_dir is None:
        config.work_dir = output.parent / "_work"

    ensure_dir(config.work_dir)

    wav_path = config.work_dir / "input.wav"
    convert_m4a_to_wav(input, wav_path, config)

    chunks_dir = config.work_dir / "chunks"
    chunks = list(chunk_wav(wav_path, chunks_dir, config.chunk_minutes))

    # ASR: всегда GigaAMTranscriber (transformers)
    transcriber = GigaAMTranscriber(model_id=config.model_id, device=config.device)
    segments = transcriber.transcribe_chunks(chunks)

    # Диаризация: pyannote.audio
    if config.diarization_enabled:
        # HF_TOKEN уже проверен в начале функции
        hf_token = os.environ.get("HF_TOKEN")
        
        # Выполнение полного пайплайна диаризации
        speaker_segments = apply_diarization(
            audio_path=wav_path,
            hf_token=hf_token,
            max_speakers=config.diarization_max_speakers,
            gap_threshold=0.4,
            device=config.device,
        )
        
        # Сопоставление спикеров с ASR сегментами
        segments = assign_speakers_to_segments(segments, speaker_segments)

    assemble_segments(segments, output)

    if not config.keep_wav:
        try:
            wav_path.unlink(missing_ok=True)
        except OSError:
            pass


if __name__ == "__main__":
    app()
