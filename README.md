# GigaAM Transcribe (CLI)

Локальный CLI для транскрибации длинных M4A-аудио с помощью модели **GigaAM‑v3** на macOS. В Web также поддерживается MP3 — конвертация в WAV выполняется через **ffmpeg**. Конвертация в WAV, чанкинг 10–20 минут, сборка текста с таймкодами. Диаризация не используется.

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

Примечание: для модели **GigaAM‑v3** используется загрузка через `AutoModel` с `trust_remote_code=True`. Для обработки аудио сначала пытаемся загрузить `GigaAMProcessor` из `transformers_modules` (remote code), затем `AutoProcessor`. Если процессор доступен — используем его и связанный `tokenizer` (или подгружаем `AutoTokenizer`), иначе используем `AutoFeatureExtractor` + `AutoTokenizer` как fallback. При наличии `model.transcribe` он вызывается первым, а `generate` используется как запасной путь через `input_features`.

Основные параметры:

- `--input` — путь к M4A.
- `--output` — путь к итоговому `result.txt`.
- `--chunk-min` — длительность чанка в минутах (по умолчанию 15).
- `--model-id` — Hugging Face model id (по умолчанию `ai-sage/GigaAM-v3`).
- `--device` — `mps`, `cpu` или `auto` (значение `auto` выберет MPS при наличии, иначе CPU). В Web‑форме по умолчанию стоит `auto`.
- `--keep-wav` — сохранять конвертированный WAV.
- `--work-dir` — рабочая директория для промежуточных файлов.

Пример:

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
  cli.py
  config.py
  converter.py
  chunker.py
  transcriber.py
  assembler.py
  utils.py
```

## Примечания

- Формат результата:
  `[HH:MM:SS.mmm - HH:MM:SS.mmm] Текст...`
- Диаризация и эмоции — будущие расширения.
