# План миграции на Sherpa-ONNX: ASR + Диаризация

## 1) Обзор и обоснование

### Текущее состояние
- **ASR**: GigaAM-v3 через `transformers` с загрузкой модели с Hugging Face
- **Диаризация**: Планировалась через `pyannote.audio` (требует HF токен, принятие лицензии)
- **Зависимости**: `torch`, `transformers`, `pyannote.audio`, `accelerate`

### Целевое состояние (гибрид)
- **ASR**: GigaAM-v3 через `transformers` (текущая рабочая модель)
- **Диаризация**: Sherpa-ONNX speaker embedding + clustering
- **Зависимости**: `transformers` + `sherpa-onnx`

### Преимущества гибридного подхода
1. **Отсутствие HF токенов для диаризации** - упрощение для пользователей
2. **Стабильный ASR** - проверенная модель `ai-sage/GigaAM-v3` без проблем metadata
3. **Меньший размер моделей диаризации** - Sherpa-ONNX компактнее pyannote
4. **Оптимизированная производительность** - диаризация на ONNX runtime
5. **Разделение рисков** - ASR и диаризация независимы

---

## 1.1) Сравнение: Sherpa-ONNX (диаризация) vs pyannote.audio

| Критерий | Sherpa-ONNX | pyannote.audio 3.1 |
|----------|-------------|-------------------|
| **HF токен** | Не требуется | Требуется (обязательно) |
| **Лицензия** | Открытая (Apache 2.0) | Требует принятия лицензии HF |
| **Модель ASR** | Не входит (используем transformers) | Не включает ASR |
| **Диаризация** | Speaker embedding (Clustering) | End-to-End pipeline |
| **Размер модели** | ~200MB (SPK) | ~1.5GB (диаризация) |
| **Зависимости** | sherpa-onnx | torch, pyannote.audio, transformers |
| **Производительность** | Быстрее (ONNX runtime) | Медленнее (PyTorch) |
| **Поддержка языков** | Мультиязычная (RU/EN/ZH) | Преимущественно EN |
| **Интеграция** | Отдельный шаг перед сборкой | Отдельный pipeline |
| **Точность диаризации** | Хорошая (Clustering) | Отличная (Neural pipeline) |

### Выводы сравнения

**Sherpa-ONNX оптимальнее когда:**
- Нужна простая установка без HF токенов
- Требуется компактное решение (ASR + диаризация в одном пакете)
- Важна производительность на CPU/MPS
- Нужна поддержка русского языка из коробки

**pyannote.audio оптимальнее когда:**
- Требуется максимальная точность диаризации
- HF токен уже настроен
- Есть GPU для ускорения PyTorch
- Нужна поддержка сложных сценариев (пере speaking, шум)

### Итоговое решение

Для проекта gigaam-transcribe выбран **гибрид (ASR transformers + Sherpa-ONNX диаризация)** потому что:
1. ✅ Sherpa-ONNX не требует HF токенов для диаризации
2. ✅ ASR через transformers стабилен
3. ✅ Компактная диаризация
4. ✅ Мультиязычная speaker embedding модель
5. ✅ Минимальные изменения в текущем ASR

---

## 2) Архитектура решения

### 2.1 Модели Sherpa-ONNX

#### ASR Модель: transformers
```
Модель: ai-sage/GigaAM-v3
```

#### Диаризация: Speaker Embedding
```
Модель: csukuangfj/speaker-embedding-models
Компоненты:
  - 3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx
  # Мультиязычная модель с поддержкой RU/EN/ZH
```

### 2.2 Поток данных

```mermaid
flowchart TD
    A[Input M4A/MP3] --> B[ffmpeg: конвертация в WAV]
    B --> C{Diarization enabled?}
    
    C -->|Yes| D[Sherpa-ONNX Diarizer]
    C -->|No| E[ASR через transformers]
    
    D --> E
    E --> F[ASR транскрибация чанков]
    F --> G{Есть speaker данные?}
    
    G -->|Yes| H[Мэппинг SPK к сегментам]
    G -->|No| I[Сборка без SPK]
    
    H --> J[assemble_segments с SPK labels]
    I --> J
    
    J --> K[Output TXT]
```

### 2.3 Структура данных

#### Segment (расширенный)
```python
@dataclass
class Segment:
    start_sec: float
    end_sec: float
    text: str
    speaker: str | None = None  # Новый параметр
```

#### SpeakerSegment (для диаризации)
```python
@dataclass
class SpeakerSegment:
    speaker: str
    start_sec: float
    end_sec: float
```

---

## 3) Структура файлов

### 3.1 Новые файлы

```
src/transcribe_app/
├── sherpa_asr.py          # Новый: ASR через Sherpa-ONNX
├── sherpa_diarizer.py     # Новый: Диаризация через Sherpa-ONNX
├── sherpa_models.py       # Новый: Управление загрузкой моделей
```

### 3.2 Изменяемые файлы

```
src/transcribe_app/
├── config.py              # Добавить: diarization_enabled, model paths
├── cli.py                 # Добавить: --diarize флаг
├── webapp.py              # Добавить: чекбокс Diarization
├── transcriber.py         # Расширить Segment, добавить SherpaTranscriber
├── assembler.py           # Поддержка speaker в выводе
├── utils.py               # Форматирование с SPK labels
```

### 3.3 Обновляемые зависимости

```
requirements.txt:
  + sherpa-onnx
  - pyannote.audio (опционально, можно оставить для сравнения)
  + transformers (уже используется для ASR)
```

---

## 4) Детальный план реализации

### Этап 1: Подготовка зависимостей и моделей

#### 1.1 Обновление requirements.txt
```
sherpa-onnx>=1.10.0
```

#### 1.2 Модуль управления моделями: `sherpa_models.py`

```python
from __future__ import annotations

import logging
from pathlib import Path
from dataclasses import dataclass

logger = logging.getLogger(__name__)

@dataclass
class SherpaModelPaths:
    asr_encoder: Path
    asr_decoder: Path
    asr_joiner: Path
    asr_tokens: Path
    speaker_embedding: Path

class SherpaModelManager:
    """Управление загрузкой и кэшированием моделей Sherpa-ONNX."""
    
    DEFAULT_ASR_MODEL = "k2-fsa/sherpa-onnx-gigaam-v3"
    DEFAULT_SPEAKER_MODEL = "k2-fsa/speaker-reid-model"
    
    def __init__(self, cache_dir: Path | None = None):
        self.cache_dir = cache_dir or Path.home() / ".cache" / "sherpa-onnx"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
    
    def download_asr_model(self) -> SherpaModelPaths:
        """Скачать ASR модель GigaAM-v3."""
        # Реализация через huggingface_hub или прямой download
        pass
    
    def download_speaker_model(self) -> Path:
        """Скачать модель speaker embedding."""
        pass
    
    def get_asr_config(self) -> dict:
        """Получить конфигурацию для ASR."""
        pass
    
    def get_diarizer_config(self) -> dict:
        """Получить конфигурацию для диаризации."""
        pass
```

### Этап 2: Реализация ASR через Sherpa-ONNX

#### 2.1 Модуль: `sherpa_asr.py`

```python
from __future__ import annotations

import logging
from pathlib import Path
from dataclasses import dataclass
from typing import Callable, Iterable, List

import sherpa_onnx

from .chunker import ChunkInfo
from .transcriber import Segment

logger = logging.getLogger(__name__)

@dataclass
class SherpaASRConfig:
    encoder: Path
    decoder: Path
    joiner: Path
    tokens: Path
    num_threads: int = 2
    sample_rate: int = 16000
    feature_dim: int = 80

class SherpaASR:
    """ASR движок на базе Sherpa-ONNX."""
    
    def __init__(self, config: SherpaASRConfig):
        self.config = config
        self._recognizer = self._create_recognizer()
    
    def _create_recognizer(self) -> sherpa_onnx.OfflineRecognizer:
        """Создать offline recognizer."""
        model_config = sherpa_onnx.OfflineTransducerModelConfig(
            encoder=str(self.config.encoder),
            decoder=str(self.config.decoder),
            joiner=str(self.config.joiner),
        )
        
        feature_config = sherpa_onnx.OfflineFeatureConfig(
            sample_rate=self.config.sample_rate,
            feature_dim=self.config.feature_dim,
        )
        
        recognizer_config = sherpa_onnx.OfflineRecognizerConfig(
            model_config=model_config,
            feature_config=feature_config,
            num_threads=self.config.num_threads,
        )
        
        return sherpa_onnx.OfflineRecognizer(recognizer_config)
    
    def transcribe_file(self, audio_path: Path) -> List[Segment]:
        """Транскрибировать аудио файл."""
        audio = sherpa_onnx.read_audio(str(audio_path))
        stream = self._recognizer.create_stream()
        stream.accept_waveform(self.config.sample_rate, audio)
        self._recognizer.decode_stream(stream)
        
        # Парсинг результата с таймкодами
        result = stream.result.text
        # Sherpa-ONNX возвращает текст, нужно получить timestamps
        # Для этого используем OfflineRecognizer с return_timestamps=True
        
        return [Segment(start_sec=0.0, end_sec=0.0, text=result)]
    
    def transcribe_chunks(
        self,
        chunks: Iterable[ChunkInfo],
        progress_cb: Callable[[int, int], None] | None = None,
    ) -> List[Segment]:
        """Транскрибировать список чанков."""
        chunks_list = list(chunks)
        total = len(chunks_list)
        results = []
        
        for idx, chunk in enumerate(chunks_list):
            segments = self.transcribe_file(chunk.path)
            # Коррекция таймкодов относительно начала оригинального файла
            for seg in segments:
                seg.start_sec += chunk.start_sec
                seg.end_sec += chunk.start_sec
            results.extend(segments)
            
            if progress_cb:
                progress_cb(idx + 1, total)
        
        return results
```

### Этап 3: Реализация диаризации через Sherpa-ONNX

#### 3.1 Модуль: `sherpa_diarizer.py`

```python
from __future__ import annotations

import logging
from pathlib import Path
from dataclasses import dataclass
from typing import List

import sherpa_onnx

logger = logging.getLogger(__name__)

@dataclass
class SpeakerSegment:
    speaker: str
    start_sec: float
    end_sec: float

@dataclass
class SherpaDiarizerConfig:
    speaker_embedding_model: Path
    num_speakers: int | None = None  # None = авто-определение
    max_speakers: int = 4
    min_speaker_duration: float = 0.5

class SherpaDiarizer:
    """Диаризация спикеров через Sherpa-ONNX."""
    
    def __init__(self, config: SherpaDiarizerConfig):
        self.config = config
        self._diarizer = self._create_diarizer()
    
    def _create_diarizer(self) -> sherpa_onnx.SpeakerDiarizer:
        """Создать диаризер."""
        # Используем CircularCacheSpeakerDiarizer или OnlineSpeakerDiarizer
        diarizer_config = sherpa_onnx.CircularCacheSpeakerDiarizationConfig(
            embedding_model=str(self.config.speaker_embedding_model),
            num_speakers=self.config.num_speakers or 0,
            max_speakers=self.config.max_speakers,
        )
        
        return sherpa_onnx.CircularCacheSpeakerDiarizer(diarizer_config)
    
    def diarize(self, wav_path: Path) -> List[SpeakerSegment]:
        """Выполнить диаризацию аудио файла."""
        audio = sherpa_onnx.read_audio(str(wav_path))
        
        # Обработка аудио
        self._diarizer.process(audio)
        
        # Получение результатов
        segments = self._diarizer.get_speaker_segments()
        
        return [
            SpeakerSegment(
                speaker=f"SPK{seg.speaker}",
                start_sec=seg.start,
                end_sec=seg.end,
            )
            for seg in segments
        ]
```

### Этап 4: Интеграция с существующим пайплайном

#### 4.1 Обновление `transcriber.py`

```python
# Расширение Segment
@dataclass
class Segment:
    start_sec: float
    end_sec: float
    text: str
    speaker: str | None = None  # Новый параметр

# Новый класс SherpaTranscriber
class SherpaTranscriber:
    """Транскрайбер на базе Sherpa-ONNX с опциональной диаризацией."""
    
    def __init__(
        self,
        asr_config: SherpaASRConfig,
        diarizer_config: SherpaDiarizerConfig | None = None,
        enable_diarization: bool = False,
    ):
        self.asr = SherpaASR(asr_config)
        self.diarizer = SherpaDiarizer(diarizer_config) if diarizer_config else None
        self.enable_diarization = enable_diarization
    
    def transcribe_chunks(
        self,
        chunks: Iterable[ChunkInfo],
        wav_path_for_diarization: Path | None = None,
        progress_cb: Callable[[int, int], None] | None = None,
    ) -> List[Segment]:
        """Транскрибировать чанки с опциональной диаризацией."""
        
        # Шаг 1: ASR транскрибация
        asr_segments = self.asr.transcribe_chunks(chunks, progress_cb)
        
        # Шаг 2: Диаризация (если включена)
        if self.enable_diarization and self.diarizer and wav_path_for_diarization:
            speaker_segments = self.diarizer.diarize(wav_path_for_diarization)
            
            # Шаг 3: Мэппинг спикеров к ASR сегментам
            asr_segments = self._map_speakers_to_segments(
                asr_segments, speaker_segments
            )
        
        return asr_segments
    
    def _map_speakers_to_segments(
        self,
        asr_segments: List[Segment],
        speaker_segments: List[SpeakerSegment],
    ) -> List[Segment]:
        """Сопоставить спикеров с ASR сегментами по временным интервалам."""
        for asr_seg in asr_segments:
            best_speaker = self._find_dominant_speaker(
                asr_seg.start_sec, asr_seg.end_sec, speaker_segments
            )
            asr_seg.speaker = best_speaker
        
        return asr_segments
    
    def _find_dominant_speaker(
        self,
        start: float,
        end: float,
        speaker_segments: List[SpeakerSegment],
    ) -> str:
        """Найти доминирующего спикера для интервала."""
        speaker_overlap: dict[str, float] = {}
        
        for spk_seg in speaker_segments:
            # Вычисление перекрытия
            overlap_start = max(start, spk_seg.start_sec)
            overlap_end = min(end, spk_seg.end_sec)
            
            if overlap_start < overlap_end:
                overlap = overlap_end - overlap_start
                speaker_overlap[spk_seg.speaker] = (
                    speaker_overlap.get(spk_seg.speaker, 0) + overlap
                )
        
        if not speaker_overlap:
            return "SPK?"
        
        return max(speaker_overlap.items(), key=lambda x: x[1])[0]
```

### Этап 5: Обновление конфигурации

#### 5.1 Обновление `config.py`

```python
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class AppConfig:
    # ASR настройки
    model_id: str = "ai-sage/GigaAM-v3"  # Для обратной совместимости
    device: str = "auto"  # auto|mps|cpu
    chunk_minutes: int = 15
    sample_rate: int = 16000
    channels: int = 1
    sample_format: str = "s16"
    keep_wav: bool = False
    work_dir: Path | None = None
    
    # Sherpa-ONNX настройки
    use_sherpa: bool = False  # Переключатель на Sherpa-ONNX
    sherpa_asr_model_dir: Path | None = None  # Путь к кэшу ASR модели
    sherpa_speaker_model_path: Path | None = None  # Путь к модели спикера
    
    # Диаризация
    diarization_enabled: bool = False
    diarization_max_speakers: int = 4
    diarization_min_duration: float = 0.5
```

### Этап 6: Обновление CLI

#### 6.1 Обновление `cli.py`

```python
@app.command()
def transcribe(
    input: Path = typer.Option(..., "--input", "-i", exists=True, readable=True),
    output: Path = typer.Option(..., "--output", "-o"),
    chunk_min: int = typer.Option(15, "--chunk-min", min=5, max=30),
    model_id: str = typer.Option("ai-sage/GigaAM-v3", "--model-id"),
    device: str = typer.Option("auto", "--device"),
    keep_wav: bool = typer.Option(False, "--keep-wav"),
    work_dir: Path | None = typer.Option(None, "--work-dir"),
    
    # Новые параметры для Sherpa-ONNX
    use_sherpa: bool = typer.Option(False, "--use-sherpa", help="Использовать Sherpa-ONNX вместо transformers"),
    diarize: bool = typer.Option(False, "--diarize", help="Включить диаризацию спикеров"),
    max_speakers: int = typer.Option(4, "--max-speakers", min=1, max=10),
) -> None:
    """Транскрибация M4A в текст с таймкодами."""
    
    config = AppConfig(
        model_id=model_id,
        device=device,
        chunk_minutes=chunk_min,
        keep_wav=keep_wav,
        work_dir=work_dir,
        use_sherpa=use_sherpa,
        diarization_enabled=diarize,
        diarization_max_speakers=max_speakers,
    )
    
    # ... существующая логика ...
    
    # Выбор транскрайбера
    if config.use_sherpa:
        from .sherpa_asr import SherpaASR, SherpaASRConfig
        from .sherpa_diarizer import SherpaDiarizer, SherpaDiarizerConfig
        
        asr_config = SherpaASRConfig(
            encoder=config.sherpa_asr_model_dir / "encoder.onnx",
            decoder=config.sherpa_asr_model_dir / "decoder.onnx",
            joiner=config.sherpa_asr_model_dir / "joiner.onnx",
            tokens=config.sherpa_asr_model_dir / "tokens.txt",
        )
        
        diarizer_config = None
        if config.diarization_enabled:
            diarizer_config = SherpaDiarizerConfig(
                speaker_embedding_model=config.sherpa_speaker_model_path,
                max_speakers=config.diarization_max_speakers,
            )
        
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
```

### Этап 7: Обновление Web UI

#### 7.1 Обновление `webapp.py`

Добавить чекбокс в форму:

```html
<label style="display: flex; align-items: center; gap: 8px;">
  <input type="checkbox" name="diarize" />
  <span>Диаризация спикеров</span>
</label>
```

Обновить `_run_transcription`:

```python
def _run_transcription(
    job_id: str,
    input_path: Path,
    output_path: Path,
    chunk_min: int,
    model_id: str,
    device: str,
    keep_wav: bool,
    diarize: bool = False,  # Новый параметр
    max_speakers: int = 4,
) -> None:
    # ...
    config = AppConfig(
        # ...
        diarization_enabled=diarize,
        diarization_max_speakers=max_speakers,
    )
```

### Этап 8: Обновление assembler.py

```python
def assemble_segments(segments: Iterable[Segment], output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    lines = []
    for seg in segments:
        start = format_timestamp(seg.start_sec)
        end = format_timestamp(seg.end_sec)
        
        if seg.speaker:
            lines.append(f"[{start} - {end}] {seg.speaker}: {seg.text}")
        else:
            lines.append(f"[{start} - {end}] {seg.text}")

    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output_path
```

---

## 5) Риски и зависимости

### 5.1 Технические риски

| Риск | Вероятность | Влияние | Митигация |
|------|-------------|---------|-----------|
| Sherpa-ONNX модель GigaAM-v3 недоступна | Низкая | Высокое | Использовать fallback на transformers |
| Точность диаризации ниже pyannote | Средняя | Среднее | Тестирование на реальных данных |
| Проблемы с производительностью на MPS | Низкая | Среднее | Тестирование, fallback на CPU |
| Несовместимость версий sherpa-onnx | Низкая | Низкое | Закрепить версию в requirements |

### 5.2 Зависимости

```
requirements.txt:
  sherpa-onnx>=1.10.0        # Основной пакет
  huggingface_hub            # Для загрузки моделей (опционально)
  
  # Опционально, для обратной совместимости:
  # torch>=2.2.0
  # transformers>=4.40.0
  # pyannote.audio           # Можно удалить после полной миграции
```

### 5.3 Лицензирование

- **Sherpa-ONNX**: Apache 2.0
- **GigaAM-v3 ONNX**: Проверить лицензию k2-fsa
- **Speaker embedding модель**: Проверить лицензию

---

## 6) Тестовый план

### 6.1 Unit тесты

```python
# test_sherpa_asr.py
def test_sherpa_asr_transcribe_file():
    pass

def test_sherpa_asr_transcribe_chunks():
    pass

# test_sherpa_diarizer.py
def test_sherpa_diarizer_single_speaker():
    pass

def test_sherpa_diarizer_multiple_speakers():
    pass

# test_integration.py
def test_full_pipeline_with_diarization():
    pass
```

### 6.2 Интеграционные тесты

1. Транскрибация короткого аудио (1 мин) без диаризации
2. Транскрибация с диаризацией (2 спикера)
3. Транскрибация длинного аудио (30+ мин)
4. Сравнение результатов с текущей реализацией

---

## 7) Документация

### 7.1 Обновление README.md

Добавить секции:

- **Sherpa-ONNX поддержка**: описание преимущества
- **Диаризация**: как включить CLI и Web
- **Модели**: где скачиваются, размер
- **Пример вывода**: с SPK labels

### 7.2 Пример вывода

```
[00:00:00.000 - 00:00:05.120] SPK1: Добрый день, это тестовая запись.
[00:00:05.200 - 00:00:10.340] SPK2: Да, я слышу вас хорошо.
[00:00:10.500 - 00:00:15.800] SPK1: Отлично, начнём обсуждение.
```

---

## 8) Список файлов для создания/изменения

### Новые файлы:
- [`src/transcribe_app/sherpa_models.py`](src/transcribe_app/sherpa_models.py)
- [`src/transcribe_app/sherpa_asr.py`](src/transcribe_app/sherpa_asr.py)
- [`src/transcribe_app/sherpa_diarizer.py`](src/transcribe_app/sherpa_diarizer.py)

### Изменяемые файлы:
- [`src/transcribe_app/config.py`](src/transcribe_app/config.py)
- [`src/transcribe_app/transcriber.py`](src/transcribe_app/transcriber.py)
- [`src/transcribe_app/cli.py`](src/transcribe_app/cli.py)
- [`src/transcribe_app/webapp.py`](src/transcribe_app/webapp.py)
- [`src/transcribe_app/assembler.py`](src/transcribe_app/assembler.py)
- [`src/transcribe_app/utils.py`](src/transcribe_app/utils.py)
- [`requirements.txt`](requirements.txt)
- [`README.md`](README.md)

---

## 9) Архитектурная диаграмма

```mermaid
flowchart TB
    subgraph Input["Входные данные"]
        A[M4A/MP3 файл]
    end
    
    subgraph Preprocessing["Предобработка"]
        B[ffmpeg: конвертация в WAV]
        C[Chunker: разбиение на чанки]
    end
    
    subgraph Sherpa["Sherpa-ONNX модули"]
        D[SherpaASR: транскрибация]
        E[SherpaDiarizer: диаризация]
        F[Speaker Mapper: мэппинг спикеров]
    end
    
    subgraph Output["Выход"]
        G[assemble_segments: форматирование]
        H[TXT файл с таймкодами и SPK]
    end
    
    A --> B --> C --> D
    B --> E
    D --> F
    E --> F
    F --> G --> H
```

---

## 10) Критерии приёмки

1. [ ] CLI флаг `--diarize` работает корректно
2. [ ] Web чекбокс "Диаризация" отображается и работает
3. [ ] Вывод содержит SPK labels при включенной диаризации
4. [ ] Обратная совместимость: без `--diarize` вывод как раньше
5. [ ] Производительность не хуже текущей реализации
6. [ ] Точность диаризации приемлемая (тесты на 2-3 спикерах)
7. [ ] Документация обновлена
