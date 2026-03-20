#!/usr/bin/env python3
"""
Тестовый скрипт для проверки диаризации.
"""

import logging
from pathlib import Path
from src.transcribe_app.sherpa_diarizer import SpeakerDiarizer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)


def find_test_audio() -> Path:
    """Найти тестовый аудиофайл."""
    # Ищем input.wav в outputs/_work
    outputs_dir = Path(__file__).parent / "outputs" / "_work"
    if outputs_dir.exists():
        for item in outputs_dir.iterdir():
            if item.is_dir():
                input_wav = item / "input.wav"
                if input_wav.exists():
                    return input_wav
    raise FileNotFoundError("Не найдено тестовых аудиофайлов в outputs/_work")


def main():
    """Запустить тест диаризации."""
    # Найти тестовый файл
    try:
        test_file = find_test_audio()
    except FileNotFoundError as e:
        logger.error(e)
        logger.info("Создаю минимальный тест без аудио...")
        
        # Тест импорта и инициализации
        logger.info("Тест 1: Инициализация SpeakerDiarizer...")
        diarizer = SpeakerDiarizer(max_speakers=2)
        logger.info(f"SpeakerDiarizer инициализирован: {diarizer}")
        
        logger.info("Тест 2: Инициализация SileroVAD...")
        vad = diarizer._vad
        logger.info(f"SileroVAD инициализирован: {vad}")
        
        logger.info("Тест 3: Инициализация SpeakerEmbeddingExtractor...")
        extractor = diarizer._embedding_extractor
        logger.info(f"SpeakerEmbeddingExtractor инициализирован: {extractor}")
        
        logger.info("\n=== Базовые тесты пройдены ===")
        logger.info("Для полной проверки добавьте аудиофайл в outputs/_work/<uuid>/input.wav")
        return
    
    logger.info(f"Найден тестовый файл: {test_file}")
    
    # Инициализировать диаризер
    logger.info("Инициализация SpeakerDiarizer...")
    diarizer = SpeakerDiarizer(
        max_speakers=4,
        min_speaker_duration=0.3,
        vad_threshold=0.5,
        max_segment_duration_sec=3.0,
    )
    
    # Запустить диаризацию
    logger.info(f"Запуск диаризации: {test_file}")
    try:
        segments = diarizer.diarize(test_file)
        
        logger.info(f"\n=== Результаты диаризации ===")
        logger.info(f"Найдено сегментов: {len(segments)}")
        
        # Подсчитать количество уникальных спикеров
        speakers = set(seg.speaker for seg in segments)
        logger.info(f"Уникальные спикеры: {sorted(speakers)}")
        
        # Вывести сегменты
        for seg in segments[:10]:  # Показать первые 10
            logger.info(f"  {seg}")
        
        if len(segments) > 10:
            logger.info(f"  ... и ещё {len(segments) - 10} сегментов")
        
        logger.info("\n=== Тест диаризации завершён ===")
        
    except Exception as e:
        logger.error(f"Ошибка при диаризации: {e}", exc_info=True)


if __name__ == "__main__":
    main()
