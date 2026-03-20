from __future__ import annotations

import logging
from pathlib import Path

import typer

from .assembler import assemble_segments
from .chunker import chunk_wav
from .config import AppConfig
from .converter import convert_m4a_to_wav
from .transcriber import GigaAMTranscriber, assign_speakers_to_segments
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
    work_dir: Path | None = typer.Option(None, "--work-dir"),
    
    # Настройки диаризации
    diarize: bool = typer.Option(False, "--diarize", help="Включить диаризацию спикеров (Silero VAD + Speaker Embedding)"),
    max_speakers: int = typer.Option(4, "--max-speakers", min=1, max=10, help="Максимальное количество спикеров"),
) -> None:
    """
    Транскрибация M4A в текст с таймкодами.
    
    Поддерживает два режима:
    - ASR: transformers (GigaAM-v3 через Hugging Face)
    - Диаризация: Silero VAD + Speaker Embedding + Clustering (опционально)
    
    При включении --diarize выполняется диаризация поверх результата ASR.
    """
    from .sherpa_diarizer import SpeakerDiarizer, merge_speaker_segments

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

    # Диаризация: Silero VAD + Speaker Embedding + AgglomerativeClustering
    if config.diarization_enabled:
        diarizer = SpeakerDiarizer(
            max_speakers=config.diarization_max_speakers,
            min_speaker_duration=1.0,
            vad_threshold=0.5,
            max_segment_duration_sec=7.0,
        )
        speaker_segments = diarizer.diarize(wav_path)
        
        # Объединение соседних сегментов одного спикера
        speaker_segments = merge_speaker_segments(speaker_segments, gap_threshold=0.4)
        
        segments = assign_speakers_to_segments(segments, speaker_segments)

    assemble_segments(segments, output)

    if not config.keep_wav:
        try:
            wav_path.unlink(missing_ok=True)
        except OSError:
            pass


if __name__ == "__main__":
    app()
