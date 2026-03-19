from __future__ import annotations

import subprocess
from pathlib import Path

from .config import AppConfig


class ConversionError(RuntimeError):
    pass


def convert_m4a_to_wav(input_path: Path, output_path: Path, config: AppConfig) -> Path:
    if not input_path.exists():
        raise FileNotFoundError(f"Input not found: {input_path}")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(input_path),
        "-ac",
        str(config.channels),
        "-ar",
        str(config.sample_rate),
        "-sample_fmt",
        config.sample_format,
        str(output_path),
    ]

    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as exc:
        raise ConversionError(
            f"ffmpeg failed with code {exc.returncode}: {exc.stderr}"
        ) from exc

    return output_path
