# GigaAM Transcribe (CLI)

Локальный CLI для транскрибации длинных M4A-аудио с помощью модели **GigaAM‑v3** на macOS. В Web также поддерживается MP3 — конвертация в WAV выполняется через **ffmpeg**.

**Особенности:**
- ASR через transformers (GigaAM-v3)
- Опциональная диаризация спикеров (pyannote.audio)
- Конвертация в WAV, чанкинг 10–20 минут
- Сборка текста с таймкодами и метками спикеров

## Быстрый старт

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
```

Проверка MPS:

```bash
python -c "import torch; print(torch.backends.mps.is_available())"
```

Запуск (CLI):

```bash
python -m transcribe_app.cli \
  --input /path/to/audio.m4a \
  --output ./output/result.txt
```

Запуск (Web):

```bash
python3 -m uvicorn src.transcribe_app.webapp:app --host 0.0.0.0 --port 8000
```

Переменные окружения берутся из `.env`. Создайте `.env` на основе `.env.example` и укажите токен доступа к модели `ai-sage/GigaAM-v3`, затем запустите с env-файлом (нужен `python-dotenv`: `pip install python-dotenv`):

```bash
python3 -m uvicorn src.transcribe_app.webapp:app --host 0.0.0.0 --port 8000 --env-file .env
```

Откройте в браузере: http://localhost:8000

В Web есть прогресс‑бар: показывает процент и обработанные чанки.

Файлы сохраняются в `outputs/`:

- `outputs/uploads/` — загруженные файлы (после успешной обработки удаляются)
- `outputs/results/` — итоговые `*.txt` с именем: `исходник + дата/время + id`
- `outputs/_work/` — промежуточные данные (чанки очищаются)

## Что делает приложение

1. Конвертирует M4A/MP3 → WAV в формате, совместимом с GigaAM (через **ffmpeg**).
2. Режет WAV на чанки по 10–20 минут (по умолчанию 15 минут).
3. Транскрибирует каждый чанк через GigaAM‑v3.
4. Собирает финальный текст с таймкодами.

## CLI параметры

### Основные параметры

- `--input` — путь к M4A/MP3.
- `--output` — путь к итоговому `result.txt`.
- `--chunk-min` — длительность чанка в минутах (по умолчанию 15).
- `--model-id` — Hugging Face model id (по умолчанию `ai-sage/GigaAM-v3`).
- `--device` — `mps`, `cpu` или `auto` (значение `auto` выберет MPS при наличии, иначе CPU).
- `--keep-wav` — сохранять конвертированный WAV.
- `--work-dir` — рабочая директория для промежуточных файлов.

### Диаризация спикеров

- `--diarize` — включить диаризацию спикеров.
- `--max-speakers` — максимальное количество спикеров (по умолчанию 4).
- ASR остаётся через transformers (GigaAM-v3), диаризация выполняется отдельно.

**Текущий пайплайн диаризации:**

1. **pyannote.audio** — state-of-the-art модель для диаризации спикеров
   - Segmentation: детекция границ речи и спикеров
   - Embedding: извлечение speaker embeddings (x-vectors)
   - Clustering: спектральная кластеризация

**Требования:**
- Требуется токен Hugging Face (`HF_TOKEN`) с принятыми лицензиями:
  - [pyannote/speaker-diarization-3.1](https://huggingface.co/pyannote/speaker-diarization-3.1)
  - [pyannote/segmentation-3.0](https://huggingface.co/pyannote/segmentation-3.0)
- Установите переменную окружения: `export HF_TOKEN=your_token`

**Примечания:**
- Качество диаризации может требовать настройки: спикеры иногда «перескакивают» при схожих голосах или плохом качестве аудио
- Для улучшения результатов рекомендуется тестировать разные значения `--max-speakers`
- Модели pyannote.audio загружаются автоматически при первом запуске (~500MB)

**Зависимости для диаризации:**
- `pyannote.audio` — библиотека для диаризации
- `huggingface_hub` — доступ к моделям через Hugging Face

Пример с диаризацией:

```bash
python -m transcribe_app.cli \
  --input /path/to/audio.m4a \
  --output ./output/result.txt \
  --diarize \
  --max-speakers 4
```

Пример без диаризации:

```bash
python -m transcribe_app.cli \
  --input /path/to/audio.m4a \
  --output ./output/result.txt \
  --chunk-min 12 \
  --device mps
```

## Задел под Docker

Рекомендуется нативный запуск на macOS для MPS/Metal. В Docker на macOS MPS недоступен и скорость ниже.

Если нужен Docker в будущем:

- Установить зависимости внутри контейнера (ffmpeg, Python, torch CPU).
- Пробросить входной файл и выходную директорию как volume.
- Сохранить команду запуска аналогичной CLI выше.

## Структура проекта

```
src/transcribe_app/
  cli.py                 # CLI интерфейс
  config.py              # Конфигурация приложения
  converter.py           # Конвертация M4A/MP3 → WAV
  chunker.py             # Разбиение WAV на чанки
  transcriber.py         # Транскрибация (GigaAMTranscriber)
  diarizer.py            # Диаризация спикеров (pyannote.audio)
  assembler.py           # Сборка сегментов в итоговый текст
  utils.py               # Утилиты (форматирование таймкодов)
  
  # Sherpa-ONNX модули (для ASR)
  sherpa_models.py       # Управление загрузкой моделей
  sherpa_asr.py          # ASR через sherpa-onnx
```

## Формат результата

Без диаризации:
```
[00:00:00.000 - 00:00:05.120] Текст расшифровки...
[00:00:05.200 - 00:00:10.340] Продолжение текста...
```

С диаризацией:
```
[00:00:00.000 - 00:00:05.120] SPK1: Добрый день, это тестовая запись.
[00:00:05.200 - 00:00:10.340] SPK2: Да, я слышу вас хорошо.
[00:00:10.500 - 00:00:15.800] SPK1: Отлично, начнём обсуждение.
```

## Примечания

- Требуется HF_TOKEN для диаризации (см. выше)
- Диаризация работает поверх ASR результата (transformers)
- Диаризация определяет спикеров автоматически, но можно ограничить через `--max-speakers`
- **Текущее качество:** диаризация работает, но возможны «перескакивания» спикеров при схожих голосах
- Модели pyannote.audio загружаются автоматически (~500MB)

## Известные ограничения

- Диаризация может ошибаться при большом количестве спикеров с похожими голосами
- Качество зависит от чистоты аудио и наличия шумов
- Для записи с одним спикером диаризация может создавать ложные разделения
- Требуется HF_TOKEN с принятыми лицензиями pyannote/speaker-diarization-3.1 и pyannote/segmentation-3.0
