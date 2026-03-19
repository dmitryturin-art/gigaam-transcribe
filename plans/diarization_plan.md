# План: опциональная диаризация (Web чекбокс + CLI параметр)

## 1) Контекст и текущий поток
- Текущий пайплайн: конвертация → чанкинг → ASR → сборка текста.
- Точки входа:
  - CLI: [`transcribe()`](src/transcribe_app/cli.py:17)
  - Web: background task в [`_run_transcription()`](src/transcribe_app/webapp.py:48)
- Сборка текста: [`assemble_segments()`](src/transcribe_app/assembler.py:10)

## 2) Целевое поведение
- Диаризация включается опционально:
  - CLI флаг `--diarize`.
  - Web чекбокс `Diarization`.
- Используется модель pyannote: `pyannote/speaker-diarization-3.1`.
- Формат вывода (согласован):
  - `[HH:MM:SS.mmm - HH:MM:SS.mmm] SPK1: текст`
- При отсутствии HF токена и включенной диаризации — явная ошибка и остановка задачи.

## 3) Архитектура и поток данных
```mermaid
flowchart TD
  A[Input audio] --> B[Convert to WAV]
  B --> C[Chunk WAV]
  C --> D[ASR segments]
  D --> E{Diarization enabled}
  E -->|Yes| F[Run pyannote pipeline]
  E -->|No| G[Skip diarization]
  F --> H[Assign speaker labels]
  G --> H
  H --> I[Assemble output with SPK labels]
```

## 4) Хранение флага и конфиг
- Добавить поля в [`AppConfig`](src/transcribe_app/config.py:8):
  - `diarization_enabled: bool`
  - `diarization_model_id: str` (default `pyannote/speaker-diarization-3.1`)
  - `hf_token: str | None`
- Источник токена: `HF_TOKEN` (primary), fallback `HUGGINGFACEHUB_TOKEN`.
- Рекомендация: централизовать чтение токена в конфиге или утилите (например, `utils.get_hf_token`).

## 5) CLI изменения
- В [`transcribe()`](src/transcribe_app/cli.py:17):
  - добавить флаг `--diarize`.
  - добавить опцию `--diarization-model-id` (опционально, по умолчанию 3.1).
  - валидировать HF токен: если `--diarize` и токена нет → ошибка с подсказкой про `.env`.

## 6) Web изменения
- В HTML форме [`index()`](src/transcribe_app/webapp.py:107):
  - добавить чекбокс `Diarization`.
- В обработке формы и запуске `_run_transcription()`:
  - принять булев флаг.
  - при включении проверить токен.
  - ошибка должна появляться в job статусе и UI.

## 7) Интеграция pyannote
- Создать модуль `diarizer` (например, [`src/transcribe_app/diarizer.py`](src/transcribe_app/diarizer.py)):
  - функция `run_diarization(wav_path, model_id, hf_token)` возвращает список сегментов с `speaker`, `start_sec`, `end_sec`.
  - использовать `Pipeline.from_pretrained(model_id, use_auth_token=hf_token)`.
- Вызов:
  - после получения ASR сегментов и до сборки итогового текста.

## 8) Мэппинг спикеров к ASR сегментам
- Стратегия объединения:
  - для каждого ASR сегмента определить доминирующего спикера по перекрытию временных интервалов.
  - если перекрытий нет → `SPK?` или `SPK0` (нужно зафиксировать поведение).
  - сохранить сортировку по времени.
- Результат: расширенный объект сегмента `Segment` или отдельная структура с `speaker`.

## 9) Формат финального текста
- Изменить [`assemble_segments()`](src/transcribe_app/assembler.py:10):
  - поддержка `speaker` и формат строки:
    - `[start - end] SPKX: text`
  - если `speaker` отсутствует → оставить текущий формат.

## 10) Получение токена из `.env` и обработка отсутствия
- `.env.example` уже содержит `HF_TOKEN` и `HUGGINGFACEHUB_TOKEN`.
- План:
  - явно документировать в README, что для pyannote нужен `HF_TOKEN`.
  - если `--diarize` включён и токен не найден → ошибка с текстом: где указать токен.
  - если `--diarize` выключен → токен не требуется.

## 11) Риски и зависимости
- Зависимости:
  - `pyannote.audio`, `torch`, `torchaudio`, `ffmpeg`.
  - совместимость версии `pyannote.audio` и `torch` на macOS.
- Риски:
  - диаризация CPU-heavy, MPS не ускоряет pyannote pipeline.
  - модель `pyannote/speaker-diarization-3.1` требует принятия лицензии в HF.
  - большие файлы: диаризация может быть медленной и требовать много памяти.

## 12) Обновления документации
- Обновить [`README.md`](README.md):
  - описание опциональной диаризации.
  - новые CLI/Web параметры.
  - пример вывода с `SPK1`.
  - требования к HF токену и лицензии модели.

## 13) Список затрагиваемых файлов
- [`src/transcribe_app/config.py`](src/transcribe_app/config.py)
- [`src/transcribe_app/cli.py`](src/transcribe_app/cli.py)
- [`src/transcribe_app/webapp.py`](src/transcribe_app/webapp.py)
- [`src/transcribe_app/transcriber.py`](src/transcribe_app/transcriber.py) — расширение структуры `Segment` при необходимости
- [`src/transcribe_app/assembler.py`](src/transcribe_app/assembler.py)
- [`src/transcribe_app/utils.py`](src/transcribe_app/utils.py) — чтение токена
- Новый файл: [`src/transcribe_app/diarizer.py`](src/transcribe_app/diarizer.py)
- [`README.md`](README.md)
- Возможно: [`requirements.txt`](requirements.txt) — закрепление версии `pyannote.audio` при необходимости
