#!/usr/bin/env python3
"""
Тестовый скрипт для диагностики проблемы с временными метками.
"""
import logging
import sys
import os
from pathlib import Path

# Настройка логирования ПЕРЕД импортом модулей
logging.basicConfig(
    level=logging.DEBUG,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('diarization_debug.log'),
        logging.StreamHandler(sys.stdout)
    ]
)

# Добавить src в PYTHONPATH
sys.path.insert(0, str(Path(__file__).parent / "src"))

# Импортировать после настройки логирования
from transcribe_app.cli import app

if __name__ == "__main__":
    app()
