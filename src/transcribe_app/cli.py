from __future__ import annotations

import logging
import os
from pathlib import Path

import typer

from .assembler import assemble_segments
from .chunker import chunk_wav
from .config import AppConfig
from .converter import convert_m4a_to_wav
from .diarizer import PyannoteDiarizer, merge_speaker_segments
from .transcriber import GigaAMTranscriber
from .transcriber import Segment
from .utils import ensure_dir

logger = logging.getLogger(__name__)


def _find_dominant_speaker(
    start: float,
    end: float,
    speaker_segments: list,
) -> str:
    """
    Найти доминирующего спикера для интервала.
    
    Вычисляет перекрытие между ASR сегментом и каждым
    сегментом диаризации, возвращает спикера с максимальным
    перекрытием.
    """
    speaker_overlap: dict[str, float] = {}
    
    for spk_seg in speaker_segments:
        overlap_start = max(start, spk_seg.start_sec)
        overlap_end = min(end, spk_seg.end_sec)
        
        if overlap_start < overlap_end:
            overlap = overlap_end - overlap_start
            speaker_overlap[spk_seg.speaker] = speaker_overlap.get(spk_seg.speaker, 0) + overlap
    
    if not speaker_overlap:
        return "SPK?"
    
    return max(speaker_overlap.items(), key=lambda x: x[1])[0]


def _assign_speakers_to_segments(
    asr_segments: list,
    speaker_segments: list,
) -> list:
    """
    Сопоставить спикеров с ASR сегментами по временным интервалам.
    
    Для каждого ASR сегмента находится доминирующий спикер
    по максимальному перекрытию временных интервалов.
    """
    results: list = []
    
    for asr_seg in asr_segments:
        asr_duration = asr_seg.end_sec - asr_seg.start_sec
        
        # Находим все сегменты диаризации, которые пересекаются с этим ASR сегментом
        overlapping_speaker_segments = []
        for spk_seg in speaker_segments:
            overlap_start = max(asr_seg.start_sec, spk_seg.start_sec)
            overlap_end = min(asr_seg.end_sec, spk_seg.end_sec)
            if overlap_start < overlap_end:
                overlap = overlap_end - overlap_start
                overlapping_speaker_segments.append((spk_seg, overlap_start, overlap_end, overlap))
        
        if not overlapping_speaker_segments:
            asr_seg.speaker = "SPK?"
            results.append(asr_seg)
            continue
        
        # Если только один спикер - просто назначаем его
        if len(set(s[0].speaker for s in overlapping_speaker_segments)) == 1:
            asr_seg.speaker = overlapping_speaker_segments[0][0].speaker
            results.append(asr_seg)
            continue
        
        # Несколько спикеров - разбиваем ASR сегмент ТОЛЬКО если он очень длинный (>10 сек)
        if asr_duration <= 10.0:
            asr_seg.speaker = _find_dominant_speaker(asr_seg.start_sec, asr_seg.end_sec, speaker_segments)
            results.append(asr_seg)
            continue
        
        # Разбиваем длинный сегмент (>10 сек) по границам спикеров
        boundaries = set()
        boundaries.add(asr_seg.start_sec)
        boundaries.add(asr_seg.end_sec)
        
        for spk_seg, _, _, _ in overlapping_speaker_segments:
            if asr_seg.start_sec < spk_seg.start_sec < asr_seg.end_sec:
                boundaries.add(spk_seg.start_sec)
            if asr_seg.start_sec < spk_seg.end_sec < asr_seg.end_sec:
                boundaries.add(spk_seg.end_sec)
        
        sorted_boundaries = sorted(boundaries)
        
        for j in range(len(sorted_boundaries) - 1):
            sub_start = sorted_boundaries[j]
            sub_end = sorted_boundaries[j + 1]
            sub_duration = sub_end - sub_start
            
            if sub_duration < 0.1:
                continue
            
            sub_speaker = _find_dominant_speaker(sub_start, sub_end, speaker_segments)
            
            # Распределяем текст пропорционально длительности
            words = asr_seg.text.split()
            total_duration = asr_seg.end_sec - asr_seg.start_sec
            words_per_second = len(words) / total_duration if total_duration > 0 else 0
            
            start_word_idx = int((sub_start - asr_seg.start_sec) * words_per_second)
            end_word_idx = int((sub_end - asr_seg.start_sec) * words_per_second)
            
            start_word_idx = max(0, min(start_word_idx, len(words)))
            end_word_idx = max(start_word_idx, min(end_word_idx, len(words)))
            
            sub_text = " ".join(words[start_word_idx:end_word_idx])
            
            if not sub_text.strip():
                continue
            
            results.append(Segment(
                start_sec=round(sub_start, 3),
                end_sec=round(sub_end, 3),
                text=sub_text,
                speaker=sub_speaker,
            ))
    
    return results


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
        # Получение токена из переменной окружения
        hf_token = os.environ.get("HF_TOKEN")
        if not hf_token:
            logger.error("HF_TOKEN не установлен. Для диаризации необходимо установить переменную окружения HF_TOKEN")
            raise ValueError("HF_TOKEN не установлен")
        
        diarizer = PyannoteDiarizer(
            hf_token=hf_token,
            max_speakers=config.diarization_max_speakers,
        )
        speaker_segments = diarizer.diarize(wav_path)
        
        # Объединение соседних сегментов одного спикера
        speaker_segments = merge_speaker_segments(speaker_segments, gap_threshold=0.4)
        
        # Сопоставление спикеров с ASR сегментами
        segments = _assign_speakers_to_segments(segments, speaker_segments)

    assemble_segments(segments, output)

    if not config.keep_wav:
        try:
            wav_path.unlink(missing_ok=True)
        except OSError:
            pass


if __name__ == "__main__":
    app()
