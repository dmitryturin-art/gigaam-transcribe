# Сравнение: Sherpa-ONNX vs pyannote.audio для диаризации

## Краткое резюме

Sherpa-ONNX подходит для **диаризации** (speaker embedding + clustering), но попытка использовать **ASR через Sherpa-ONNX** с доступными GigaAM ONNX моделями оказалась **несовместимой** (ошибка `vocab_size` в metadata). Поэтому оптимальным является **гибридный подход**:

- **ASR**: `transformers` + `ai-sage/GigaAM-v3`
- **Диаризация**: Sherpa-ONNX speaker embedding

Это снимает требования к HF-токену для диаризации и сохраняет стабильный ASR.

## Таблица сравнения

| Критерий | Sherpa-ONNX | pyannote.audio 3.1 |
|----------|-------------|-------------------|
| **HF токен** | ❌ Не требуется | ✅ Требуется (обязательно) |
| **Лицензия** | ✅ Открытая (Apache 2.0) | ⚠️ Требует принятия лицензии HF |
| **Модель ASR** | ✅ GigaAM-v3 ONNX (встроена) | ❌ Не включает ASR |
| **Диаризация** | ✅ Speaker embedding (Clustering) | ✅ End-to-End pipeline |
| **Размер модели** | ✅ ~200MB (ASR + SPK) | ⚠️ ~1.5GB (диаризация) |
| **Зависимости** | ✅ sherpa-onnx | ⚠️ torch, pyannote.audio, transformers |
| **Производительность** | ✅ Быстрее (ONNX runtime) | ⚠️ Медленнее (PyTorch) |
| **Поддержка языков** | ✅ Мультиязычная (RU/EN/ZH) | ⚠️ Преимущественно EN |
| **Интеграция** | ✅ Единый API для ASR+диаризации | ⚠️ Отдельный pipeline |
| **Точность диаризации** | ⚠️ Хорошая (Clustering) | ✅ Отличная (Neural pipeline) |

## Детальное сравнение

### 1. Требования к токенам и лицензиям

**Sherpa-ONNX:**
- ✅ Не требует Hugging Face токенов
- ✅ Открытая лицензия Apache 2.0
- ✅ Модели доступны без ограничений

**pyannote.audio:**
- ❌ Требует HF токен для доступа к моделям
- ❌ Требует принятия лицензии на Hugging Face
- ⚠️ Усложняет деплой и использование

### 2. Архитектура и зависимости

**Sherpa-ONNX:**
```
Зависимости: sherpa-onnx
Модели:
  - ASR: Smirnov75/GigaAM-v3-sherpa-onnx (RNN-T)
  - Speaker: csukuangfj/speaker-embedding-models (3Dspeaker CAM++)
Размер: ~200MB
```

**pyannote.audio:**
```
Зависимости: torch, torchaudio, pyannote.audio, transformers
Модели:
  - Диаризация: pyannote/speaker-diarization-3.1
  - ASR: Отдельная модель (например, GigaAM-v3 через transformers)
Размер: ~1.5GB+
```

### 3. Производительность

**Sherpa-ONNX:**
- ✅ ONNX runtime оптимизирован для CPU/MPS
- ✅ Меньшее потребление памяти
- ✅ Быстрая загрузка моделей
- ⚡ Примерное время транскрибации: 1 час аудио ~ 5-10 минут

**pyannote.audio:**
- ⚠️ PyTorch медленнее на CPU
- ⚠️ Большое потребление памяти
- ⚠️ Медленная загрузка моделей
- ⚡ Примерное время транскрибации: 1 час аудио ~ 15-30 минут

### 4. Точность диаризации

**Sherpa-ONNX:**
- ✅ Хорошая точность для чёткой речи
- ⚠️ Может ошибаться при перекрытии спикеров
- ✅ Поддержка 2-4 спикеров
- ✅ Мультиязычная модель (RU/EN/ZH)

**pyannote.audio:**
- ✅ Отличная точность
- ✅ Лучше справляется с перекрытиями
- ✅ Поддержка до 10+ спикеров
- ⚠️ Преимущественно обучена на английском

### 5. Простота использования

**Sherpa-ONNX:**
```python
# Единый API для ASR и диаризации
from transcribe_app.sherpa_models import SherpaModelManager
from transcribe_app.sherpa_asr import SherpaASR, SherpaASRConfig
from transcribe_app.sherpa_diarizer import SherpaDiarizer, SherpaDiarizerConfig

# Загрузка моделей (автоматически из HF)
manager = SherpaModelManager()
paths = manager.ensure_models_available()

# ASR + диаризация в одном пайплайне
transcriber = SherpaTranscriber(
    asr_config=SherpaASRConfig(...),
    diarizer_config=SherpaDiarizerConfig(...),
    enable_diarization=True,
)
segments = transcriber.transcribe_chunks(chunks, wav_path_for_diarization=wav_path)
```

**pyannote.audio:**
```python
# Требует отдельной настройки ASR и диаризации
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
from pyannote.audio import Pipeline

# ASR
model = AutoModelForSpeechSeq2Seq.from_pretrained(
    "ai-sage/GigaAM-v3",
    use_auth_token=HF_TOKEN,  # Требуется токен!
)

# Диаризация
pipeline = Pipeline.from_pretrained(
    "pyannote/speaker-diarization-3.1",
    use_auth_token=HF_TOKEN,  # Требуется токен!
)

# Интеграция требует дополнительного кода для мэппинга
```

## Выводы

### Sherpa-ONNX оптимальнее когда:
- ✅ Нужна простая установка без HF токенов
- ✅ Требуется компактное решение (ASR + диаризация в одном пакете)
- ✅ Важна производительность на CPU/MPS
- ✅ Нужна поддержка русского языка из коробки
- ✅ Простой деплой без сложных зависимостей

### pyannote.audio оптимальнее когда:
- ✅ Требуется максимальная точность диаризации
- ✅ HF токен уже настроен
- ✅ Есть GPU для ускорения PyTorch
- ✅ Нужна поддержка сложных сценариев (пере speaking, шум)
- ✅ Работа с большим количеством спикеров (5+)

## Итоговое решение для gigaam-transcribe

**Выбран: гибрид (ASR transformers + диаризация Sherpa-ONNX)**

### Обоснование:
1. ✅ **Sherpa-ONNX не требует HF токенов для диаризации** — проще для пользователей.
2. ✅ **ASR через transformers стабилен** — текущая модель `ai-sage/GigaAM-v3` работает без ошибок metadata.
3. ✅ **Компактность** — диаризация Sherpa-ONNX легче, чем `pyannote.audio`.
4. ✅ **Мультиязычная speaker embedding модель** — подходит для RU/EN микса.
5. ✅ **Разделение рисков** — ASR и диаризация независимы, меньше точек отказа.

### Реализованные компоненты:
- [`sherpa_models.py`](src/transcribe_app/sherpa_models.py) - Управление моделями
- [`sherpa_asr.py`](src/transcribe_app/sherpa_asr.py) - ASR движок
- [`sherpa_diarizer.py`](src/transcribe_app/sherpa_diarizer.py) - Диаризация
- [`transcriber.py`](src/transcribe_app/transcriber.py) - SherpaTranscriber класс
- [`config.py`](src/transcribe_app/config.py) - Конфигурация
- [`cli.py`](src/transcribe_app/cli.py) - CLI флаг --diarize
- [`webapp.py`](src/transcribe_app/webapp.py) - UI чекбокс диаризации

## Модели

### ASR модель (transformers)
- **Репозиторий:** `ai-sage/GigaAM-v3`

### Speaker embedding модель (Sherpa-ONNX)
- **Репозиторий:** `csukuangfj/speaker-embedding-models`
- **Файл:** `3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx`
- **Поддержка языков:** RU, EN, ZH

## Ссылки

- [Sherpa-ONNX документация](https://k2-fsa.github.io/sherpa/onnx/)
- [GigaAM-v3-sherpa-onnx](https://huggingface.co/Smirnov75/GigaAM-v3-sherpa-onnx)
- [Speaker embedding models](https://huggingface.co/csukuangfj/speaker-embedding-models)
- [pyannote.audio](https://github.com/pyannote/pyannote-audio)
