from __future__ import annotations

from pathlib import Path

import typer

from .assembler import assemble_segments
from .chunker import chunk_wav
from .config import AppConfig
from .converter import convert_m4a_to_wav
from .transcriber import GigaAMTranscriber
from .utils import ensure_dir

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
) -> None:
    """Транскрибация M4A в текст с таймкодами."""

    config = AppConfig(
        model_id=model_id,
        device=device,
        chunk_minutes=chunk_min,
        keep_wav=keep_wav,
        work_dir=work_dir,
    )

    if config.work_dir is None:
        config.work_dir = output.parent / "_work"

    ensure_dir(config.work_dir)

    wav_path = config.work_dir / "input.wav"
    convert_m4a_to_wav(input, wav_path, config)

    chunks_dir = config.work_dir / "chunks"
    chunks = list(chunk_wav(wav_path, chunks_dir, config.chunk_minutes))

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
