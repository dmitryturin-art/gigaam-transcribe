from __future__ import annotations

import logging
from pathlib import Path

import typer

from .assembler import assemble_segments
from .chunker import chunk_wav
from .config import AppConfig
from .converter import convert_m4a_to_wav
from .transcriber import GigaAMTranscriber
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
    diarize: bool = typer.Option(False, "--diarize", help="Включить диаризацию спикеров (используется Sherpa-ONNX)"),
    max_speakers: int = typer.Option(4, "--max-speakers", min=1, max=10, help="Максимальное количество спикеров"),
) -> None:
    """
    Транскрибация M4A в текст с таймкодами.
    
    Поддерживает два движка:
    - transformers (GigaAM-v3 через Hugging Face)
    - Sherpa-ONNX (оптимизированный ONNX runtime, используется для диаризации)
    
    При включении --diarize автоматически используется Sherpa-ONNX.
    """
    from .sherpa_models import SherpaModelManager

    # Диаризация автоматически включает Sherpa-ONNX
    enable_diarization = diarize
    
    config = AppConfig(
        model_id=model_id,
        device=device,
        chunk_minutes=chunk_min,
        keep_wav=keep_wav,
        work_dir=work_dir,
        use_sherpa=enable_diarization,
        diarization_enabled=enable_diarization,
        diarization_max_speakers=max_speakers,
    )

    if config.work_dir is None:
        config.work_dir = output.parent / "_work"

    ensure_dir(config.work_dir)

    wav_path = config.work_dir / "input.wav"
    convert_m4a_to_wav(input, wav_path, config)

    chunks_dir = config.work_dir / "chunks"
    chunks = list(chunk_wav(wav_path, chunks_dir, config.chunk_minutes))

    # Выбор транскрайбера
    if config.use_sherpa:
        from .sherpa_asr import SherpaASR, SherpaASRConfig
        from .sherpa_diarizer import SherpaDiarizer, SherpaDiarizerConfig

        # Получение путей к моделям
        model_manager = SherpaModelManager(cache_dir=config.sherpa_cache_dir)
        model_paths = model_manager.get_model_paths()

        # Проверка наличия моделей
        if not model_paths.asr_model_complete:
            logger.info("ASR модель не найдена, попытка загрузки...")
            model_paths = model_manager.download_asr_model()

        if config.diarization_enabled and not model_paths.speaker_embedding:
            logger.info("Модель спикера не найдена, попытка загрузки...")
            model_paths = model_manager.download_speaker_model()

        # Создание конфигурации ASR
        asr_config = SherpaASRConfig(
            encoder=model_paths.asr_encoder,
            decoder=model_paths.asr_decoder,
            joiner=model_paths.asr_joiner,
            tokens=model_paths.asr_tokens,
        )

        # Создание конфигурации диаризера (если включено)
        diarizer_config = None
        if config.diarization_enabled and model_paths.speaker_embedding:
            diarizer_config = SherpaDiarizerConfig(
                speaker_embedding_model=model_paths.speaker_embedding,
                max_speakers=config.diarization_max_speakers,
            )
        elif config.diarization_enabled:
            logger.warning("Диаризация включена, но модель спикера не найдена")

        # Создание транскрайбера
        transcriber = SherpaTranscriber(
            asr_config=asr_config,
            diarizer_config=diarizer_config,
            enable_diarization=config.diarization_enabled,
        )

        segments = transcriber.transcribe_chunks(
            chunks,
            wav_path_for_diarization=wav_path if config.diarization_enabled else None,
        )

    else:
        # Существующий GigaAMTranscriber
        transcriber = GigaAMTranscriber(model_id=config.model_id, device=config.device)
        segments = transcriber.transcribe_chunks(chunks)

    assemble_segments(segments, output)

    if not config.keep_wav:
        try:
            wav_path.unlink(missing_ok=True)
        except OSError:
            pass


if __name__ == "__main__":
    app()
