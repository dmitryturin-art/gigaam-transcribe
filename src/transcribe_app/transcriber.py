from __future__ import annotations

import logging
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from typing import Callable, Iterable, List

import soundfile as sf
import torch
import torchaudio
import transformers
from transformers import AutoFeatureExtractor, AutoModel, AutoProcessor, AutoTokenizer
from transformers.dynamic_module_utils import get_class_from_dynamic_module
from transformers.utils import cached_file

logger = logging.getLogger(__name__)

from .chunker import ChunkInfo


@dataclass
class Segment:
    start_sec: float
    end_sec: float
    text: str
    speaker: str | None = None


@dataclass
class SpeakerSegment:
    speaker: str
    start_sec: float
    end_sec: float


def find_dominant_speaker(
    start: float,
    end: float,
    speaker_segments: List[SpeakerSegment],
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


def assign_speakers_to_segments(
    asr_segments: List[Segment],
    speaker_segments: List[SpeakerSegment],
) -> List[Segment]:
    """
    Сопоставить спикеров с ASR сегментами по временным интервалам.

    Для каждого ASR сегмента находится доминирующий спикер
    по максимальному перекрытию временных интервалов.
    
    Для стабильности меток спикеров разбиение происходит только
    для очень длинных ASR-сегментов (>10 сек). Короткие сегменты
    не разбиваются, чтобы избежать хаотичного перескакивания спикеров.
    """
    results: List[Segment] = []
    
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
            # Нет перекрытий с диаризацией - назначаем SPK?
            asr_seg.speaker = "SPK?"
            results.append(asr_seg)
            continue
        
        # Если только один спикер - просто назначаем его
        if len(set(s[0].speaker for s in overlapping_speaker_segments)) == 1:
            asr_seg.speaker = overlapping_speaker_segments[0][0].speaker
            results.append(asr_seg)
            continue
        
        # Несколько спикеров - разбиваем ASR сегмент ТОЛЬКО если он очень длинный (>10 сек)
        # Это предотвращает хаотичное перескакивание спикеров на коротких сегментах
        if asr_duration <= 10.0:
            # Для коротких сегментов назначаем доминирующего спикера
            asr_seg.speaker = find_dominant_speaker(asr_seg.start_sec, asr_seg.end_sec, speaker_segments)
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
            
            sub_speaker = find_dominant_speaker(sub_start, sub_end, speaker_segments)
            
            # Распределяем текст пропорционально длительности
            words = asr_seg.text.split()
            total_duration = asr_seg.end_sec - asr_seg.start_sec
            words_per_second = len(words) / total_duration if total_duration > 0 else 0
            
            start_word_idx = int((sub_start - asr_seg.start_sec) * words_per_second)
            end_word_idx = int((sub_end - asr_seg.start_sec) * words_per_second)
            
            start_word_idx = max(0, min(start_word_idx, len(words)))
            end_word_idx = max(start_word_idx, min(end_word_idx, len(words)))
            
            sub_text = " ".join(words[start_word_idx:end_word_idx])
            
            # Пропускаем пустые под-сегменты
            if not sub_text.strip():
                continue
            
            results.append(Segment(
                start_sec=round(sub_start, 3),
                end_sec=round(sub_end, 3),
                text=sub_text,
                speaker=sub_speaker,
            ))
    
    return results


class _FallbackProcessor:
    def __init__(self, feature_extractor: object, tokenizer: object) -> None:
        self._feature_extractor = feature_extractor
        self._tokenizer = tokenizer

    def __call__(self, audio: torch.Tensor, sampling_rate: int, return_tensors: str) -> dict:
        return self._feature_extractor(
            audio,
            sampling_rate=sampling_rate,
            return_tensors=return_tensors,
        )

    def batch_decode(self, ids: torch.Tensor, skip_special_tokens: bool = True) -> List[str]:
        return self._tokenizer.batch_decode(ids, skip_special_tokens=skip_special_tokens)


class GigaAMTranscriber:
    def __init__(self, model_id: str, device: str = "auto") -> None:
        self.model_id = model_id
        self.device = device
        self._model = None
        self._processor = None
        self._tokenizer = None
        self._torch_device: torch.device | None = None

    def _resolve_device(self) -> torch.device:
        if self.device == "auto":
            if torch.backends.mps.is_available():
                return torch.device("mps")
            return torch.device("cpu")
        return torch.device(self.device)

    def _load_processor(self) -> object | None:
        processor = None

        try:
            processor_cls = get_class_from_dynamic_module(
                class_reference="processing_gigaam.GigaAMProcessor",
                pretrained_model_name_or_path=self.model_id,
                trust_remote_code=True,
            )
            processor = processor_cls.from_pretrained(
                self.model_id,
                trust_remote_code=True,
            )
            logger.info("Loaded GigaAMProcessor via dynamic module")
        except Exception as exc:
            logger.warning("Failed to load GigaAMProcessor via dynamic module: %s", exc)
            processor = None

        if processor is None:
            try:
                processor = AutoProcessor.from_pretrained(
                    self.model_id,
                    trust_remote_code=True,
                )
                logger.info("Loaded AutoProcessor")
            except Exception as exc:
                logger.warning("Failed to load AutoProcessor: %s", exc)
                processor = None

        if processor is not None:
            tokenizer = getattr(processor, "tokenizer", None)
            if tokenizer is None:
                try:
                    tokenizer = AutoTokenizer.from_pretrained(
                        self.model_id,
                        trust_remote_code=True,
                    )
                    logger.info("Loaded AutoTokenizer for processor")
                except Exception as exc:
                    logger.warning("Failed to load AutoTokenizer for processor: %s", exc)
                    tokenizer = None
            if tokenizer is not None:
                self._tokenizer = tokenizer
            return processor

        try:
            feature_extractor = AutoFeatureExtractor.from_pretrained(
                self.model_id,
                trust_remote_code=True,
            )
            tokenizer = AutoTokenizer.from_pretrained(
                self.model_id,
                trust_remote_code=True,
            )
            self._tokenizer = tokenizer
            logger.info("Loaded AutoFeatureExtractor + AutoTokenizer fallback")
            return _FallbackProcessor(feature_extractor, tokenizer)
        except Exception as exc:
            logger.warning("Failed to load fallback feature_extractor/tokenizer: %s", exc)
            return None

    def _load_model(self) -> None:
        if self._model is not None:
            return
        self._torch_device = self._resolve_device()
        logger.info(
            "Loading model_id=%s device=%s transformers=%s torch=%s torchaudio=%s",
            self.model_id,
            self._torch_device,
            transformers.__version__,
            torch.__version__,
            torchaudio.__version__,
        )
        for pkg in ("sentencepiece", "tokenizers"):
            try:
                version = metadata.version(pkg)
            except metadata.PackageNotFoundError:
                version = "not-installed"
            logger.info("Dependency %s=%s", pkg, version)

        for filename in ("processing_gigaam.py", "preprocessor_config.json"):
            try:
                cached_path = cached_file(self.model_id, filename)
                logger.info("Model file %s cached at %s", filename, cached_path)
            except Exception as exc:
                logger.warning("Model file %s not found in cache: %s", filename, exc)

        self._model = AutoModel.from_pretrained(
            self.model_id,
            trust_remote_code=True,
        )
        self._model.to(self._torch_device)
        self._model.eval()
        self._processor = self._load_processor()
        if self._processor is None and not hasattr(self._model, "transcribe"):
            raise RuntimeError(
                "Не удалось загрузить процессор/токенайзер для модели. "
                "Модель не поддерживает transcribe(). "
                "Выберите модель с processor/tokenizer или обновите зависимости.",
            )

    def _load_audio(self, path: Path) -> tuple[torch.Tensor, int]:
        audio, sample_rate = sf.read(str(path))
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        audio_tensor = torch.tensor(audio, dtype=torch.float32)
        if sample_rate != 16000:
            audio_tensor = torchaudio.functional.resample(
                audio_tensor,
                sample_rate,
                16000,
            )
            sample_rate = 16000
        return audio_tensor, sample_rate

    def _split_wav(self, path: Path, chunk_seconds: float) -> Iterable[tuple[Path, float, float]]:
        info = sf.info(str(path))
        samplerate = info.samplerate
        total_frames = info.frames
        chunk_frames = int(chunk_seconds * samplerate)
        if chunk_frames <= 0:
            raise ValueError("Invalid chunk duration for splitting")

        with sf.SoundFile(str(path), mode="r") as src:
            idx = 0
            for start_frame in range(0, total_frames, chunk_frames):
                end_frame = min(total_frames, start_frame + chunk_frames)
                frames = end_frame - start_frame
                src.seek(start_frame)
                data = src.read(frames)
                sub_path = path.parent / f"{path.stem}_sub_{idx:04d}.wav"
                sf.write(
                    str(sub_path),
                    data,
                    samplerate,
                    format="WAV",
                    subtype="PCM_16",
                )
                start_sec = start_frame / samplerate
                end_sec = end_frame / samplerate
                yield sub_path, start_sec, end_sec
                idx += 1

    def _generate_text(self, audio: torch.Tensor, sample_rate: int) -> str:
        assert self._model is not None
        assert self._torch_device is not None

        if self._processor is None or self._tokenizer is None:
            raise RuntimeError(
                "Недоступен processor/tokenizer для fallback-генерации. "
                "Обновите transformers и установите зависимости модели.",
            )

        inputs = self._processor(
            audio,
            sampling_rate=sample_rate,
            return_tensors="pt",
        )
        input_features = inputs.get("input_features")
        attention_mask = inputs.get("attention_mask")
        if input_features is None:
            raise RuntimeError(
                "Processor не вернул input_features для генерации. "
                "Проверьте совместимость версии transformers.",
            )

        input_features = input_features.to(self._torch_device)
        generate_kwargs = {"input_features": input_features}
        if attention_mask is not None:
            generate_kwargs["attention_mask"] = attention_mask.to(self._torch_device)

        with torch.inference_mode():
            generated_ids = self._model.generate(**generate_kwargs)

        decoded = self._tokenizer.batch_decode(generated_ids, skip_special_tokens=True)
        return decoded[0].strip() if decoded else ""

    def _infer(self, path: Path, audio: torch.Tensor, sample_rate: int) -> object:
        assert self._model is not None

        audio_numpy = audio.cpu().numpy()

        def _try_attempts(attempts: Iterable[tuple[str, callable]], method_name: str) -> tuple[bool, object, str | None]:
            last_error: str | None = None
            for label, attempt in attempts:
                try:
                    return True, attempt(), None
                except TypeError as exc:
                    logger.warning("Model %s attempt failed (%s): %s", method_name, label, exc)
                    last_error = str(exc)
                except Exception as exc:
                    logger.warning("Model %s attempt failed (%s): %s", method_name, label, exc)
                    last_error = str(exc)
            return False, None, last_error

        last_error: str | None = None

        if hasattr(self._model, "transcribe_longform"):
            success, output, last_error = _try_attempts(
                (
                    ("path", lambda: self._model.transcribe_longform(str(path))),
                    ("numpy", lambda: self._model.transcribe_longform(audio_numpy)),
                    ("torch", lambda: self._model.transcribe_longform(audio)),
                    ("numpy+sampling_rate", lambda: self._model.transcribe_longform(audio_numpy, sampling_rate=sample_rate)),
                    ("torch+sampling_rate", lambda: self._model.transcribe_longform(audio, sampling_rate=sample_rate)),
                ),
                "transcribe_longform",
            )
            if success:
                return output

            logger.info("transcribe_longform failed; falling back to manual short-chunk transcription")

        if hasattr(self._model, "transcribe"):
            success, output, last_error = _try_attempts(
                (
                    ("path", lambda: self._model.transcribe(str(path))),
                    ("numpy", lambda: self._model.transcribe(audio_numpy)),
                    ("torch", lambda: self._model.transcribe(audio)),
                ),
                "transcribe",
            )
            if success:
                return output

            try:
                manual_segments: List[dict] = []
                for sub_path, start_sec, end_sec in self._split_wav(path, chunk_seconds=20.0):
                    try:
                        text = self._model.transcribe(str(sub_path))
                    except Exception as exc:
                        logger.warning("Model transcribe attempt failed (subchunk path): %s", exc)
                        raise
                    manual_segments.append({"start": start_sec, "end": end_sec, "text": text})
                    try:
                        sub_path.unlink(missing_ok=True)
                    except OSError:
                        pass
                if manual_segments:
                    return manual_segments
            except Exception as exc:
                last_error = str(exc)

        raise RuntimeError(
            "Не удалось вызвать transcribe_longform() или transcribe() для модели. "
            "Для длинных аудио используйте transcribe_longform() или уменьшите длительность чанков."
            + (f" Последняя ошибка: {last_error}" if last_error else "")
        )

    def _append_segment(
        self,
        segments: List[Segment],
        start: float,
        end: float,
        text: str,
        chunk: ChunkInfo,
    ) -> None:
        cleaned = text.strip()
        if not cleaned:
            return
        segments.append(
            Segment(
                start_sec=float(start) + chunk.start_sec,
                end_sec=float(end) + chunk.start_sec,
                text=cleaned,
            )
        )

    def _normalize_output(self, output: object, chunk: ChunkInfo) -> List[Segment]:
        segments: List[Segment] = []
        if output is None:
            return segments

        if isinstance(output, str):
            self._append_segment(segments, 0.0, chunk.end_sec - chunk.start_sec, output, chunk)
            return segments

        if isinstance(output, dict):
            if "segments" in output:
                for item in output["segments"]:
                    start = item.get("start", 0.0)
                    end = item.get("end", start)
                    text = item.get("text", "")
                    self._append_segment(segments, start, end, text, chunk)
                return segments
            if "chunks" in output:
                for item in output["chunks"]:
                    timestamp = item.get("timestamp") or (0.0, 0.0)
                    start = timestamp[0] if len(timestamp) > 0 else 0.0
                    end = timestamp[1] if len(timestamp) > 1 else start
                    text = item.get("text", "")
                    self._append_segment(segments, start, end, text, chunk)
                return segments
            if "text" in output:
                text = output.get("text", "")
                self._append_segment(segments, 0.0, chunk.end_sec - chunk.start_sec, text, chunk)
                return segments

        if isinstance(output, list):
            for item in output:
                if isinstance(item, dict):
                    start = item.get("start", 0.0)
                    end = item.get("end", start)
                    text = item.get("text", "")
                    self._append_segment(segments, start, end, text, chunk)
                elif isinstance(item, str):
                    self._append_segment(segments, 0.0, chunk.end_sec - chunk.start_sec, item, chunk)
            return segments

        return segments

    def transcribe_chunks(
        self,
        chunks: Iterable[ChunkInfo],
        progress_cb: Callable[[int, int], None] | None = None,
    ) -> List[Segment]:
        self._load_model()
        segments: List[Segment] = []

        chunk_list = list(chunks)
        total = len(chunk_list)
        processed = 0

        for chunk in chunk_list:
            audio, sample_rate = self._load_audio(chunk.path)
            output = self._infer(chunk.path, audio, sample_rate)
            segments.extend(self._normalize_output(output, chunk))
            processed += 1
            if progress_cb is not None:
                progress_cb(processed, total)

        return segments


# =============================================================================
# Sherpa-ONNX Transcriber
# =============================================================================

class SherpaTranscriber:
    """
    Транскрайбер на базе Sherpa-ONNX с опциональной диаризацией.
    
    Объединяет ASR транскрибацию и диаризацию спикеров в единый пайплайн.
    
    Пример использования:
        from .sherpa_asr import SherpaASR, SherpaASRConfig
        from .sherpa_diarizer import SherpaDiarizer, SherpaDiarizerConfig
        
        asr_config = SherpaASRConfig(
            encoder=Path("models/encoder.onnx"),
            decoder=Path("models/decoder.onnx"),
            joiner=Path("models/joiner.onnx"),
            tokens=Path("models/tokens.txt"),
        )
        
        diarizer_config = SherpaDiarizerConfig(
            speaker_embedding_model=Path("models/speaker-embedding.onnx"),
            max_speakers=4,
        )
        
        transcriber = SherpaTranscriber(
            asr_config=asr_config,
            diarizer_config=diarizer_config,
            enable_diarization=True,
        )
        
        segments = transcriber.transcribe_chunks(chunks, wav_path_for_diarization=wav_path)
    """
    
    def __init__(
        self,
        asr_config: "SherpaASRConfig",
        diarizer_config: "SherpaDiarizerConfig | None" = None,
        enable_diarization: bool = False,
    ) -> None:
        """
        Инициализировать SherpaTranscriber.
        
        Args:
            asr_config: Конфигурация ASR
            diarizer_config: Конфигурация диаризера (опционально)
            enable_diarization: Включить ли диаризацию
        """
        from .sherpa_asr import SherpaASR
        from .sherpa_diarizer import SherpaDiarizer, merge_speaker_segments
        
        self.asr = SherpaASR(asr_config)
        self.diarizer = SherpaDiarizer(diarizer_config) if diarizer_config else None
        self.enable_diarization = enable_diarization
        self._merge_speaker_segments = merge_speaker_segments
    
    def transcribe_chunks(
        self,
        chunks: Iterable[ChunkInfo],
        wav_path_for_diarization: Path | None = None,
        progress_cb: Callable[[int, int], None] | None = None,
    ) -> List[Segment]:
        """
        Транскрибировать чанки с опциональной диаризацией.
        
        Args:
            chunks: Список чанков для транскрибации
            wav_path_for_diarization: Путь к WAV файлу для диаризации
            progress_cb: Callback для обновления прогресса
            
        Returns:
            Список сегментов с текстом и спикерами
        """
        # Шаг 1: ASR транскрибация
        asr_segments = self.asr.transcribe_chunks(chunks, progress_cb)
        
        # Шаг 2: Диаризация (если включена)
        if self.enable_diarization and self.diarizer and wav_path_for_diarization:
            speaker_segments = self.diarizer.diarize(wav_path_for_diarization)
            
            # Объединение соседних сегментов одного спикера
            speaker_segments = self._merge_speaker_segments(speaker_segments)
            
            # Шаг 3: Мэппинг спикеров к ASR сегментам
            asr_segments = self._map_speakers_to_segments(
                asr_segments, speaker_segments
            )
        
        return asr_segments
    
    def _map_speakers_to_segments(
        self,
        asr_segments: List[Segment],
        speaker_segments: List["SpeakerSegment"],
    ) -> List[Segment]:
        """
        Сопоставить спикеров с ASR сегментами по временным интервалам.
        
        Для каждого ASR сегмента находится доминирующий спикер
        по максимальному перекрытию временных интервалов.
        
        Args:
            asr_segments: Сегменты ASR
            speaker_segments: Сегменты диаризации
            
        Returns:
            ASR сегменты с установленным полем speaker
        """
        # Логирование для отладки
        logger.info(f"=== Маппинг спикеров: {len(asr_segments)} ASR сегментов, {len(speaker_segments)} сегментов диаризации ===")
        
        # Статистика длин ASR сегментов
        asr_lengths = [seg.end_sec - seg.start_sec for seg in asr_segments]
        logger.info(f"ASR сегменты: min={min(asr_lengths):.2f}s, max={max(asr_lengths):.2f}s, avg={sum(asr_lengths)/len(asr_lengths):.2f}s")
        
        # Статистика длин сегментов диаризации
        diar_lengths = [seg.end_sec - seg.start_sec for seg in speaker_segments]
        logger.info(f"Сегменты диаризации: min={min(diar_lengths):.2f}s, max={max(diar_lengths):.2f}s, avg={sum(diar_lengths)/len(diar_lengths):.2f}s")
        
        # Распределение спикеров
        speaker_counts = {}
        for seg in speaker_segments:
            speaker_counts[seg.speaker] = speaker_counts.get(seg.speaker, 0) + 1
        logger.info(f"Распределение сегментов диаризации по спикерам: {speaker_counts}")
        
        # Разбиение ASR сегментов по границам спикеров из диаризации
        new_asr_segments = self._split_asr_segments_by_speakers(
            asr_segments, speaker_segments
        )
        
        # Итоговая статистика
        final_speaker_counts = {}
        for seg in new_asr_segments:
            final_speaker_counts[seg.speaker] = final_speaker_counts.get(seg.speaker, 0) + 1
        logger.info(f"Итоговое распределение спикеров в ASR сегментах: {final_speaker_counts}")
        
        return new_asr_segments
    
    def _split_asr_segments_by_speakers(
        self,
        asr_segments: List[Segment],
        speaker_segments: List["SpeakerSegment"],
    ) -> List[Segment]:
        """
        Разбить ASR сегменты по границам спикеров из диаризации.
        
        Для стабильности меток спикеров разбиение происходит только
        для очень длинных ASR-сегментов (>10 сек). Короткие сегменты
        не разбиваются, чтобы избежать хаотичного перескакивания спикеров.
        
        Args:
            asr_segments: Сегменты ASR
            speaker_segments: Сегменты диаризации
            
        Returns:
            Разбитые ASR сегменты с назначенными спикерами
        """
        results: List[Segment] = []
        original_count = len(asr_segments)
        
        for i, asr_seg in enumerate(asr_segments):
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
                # Нет перекрытий с диаризацией - назначаем SPK?
                asr_seg.speaker = "SPK?"
                results.append(asr_seg)
                continue
            
            # Сортируем по времени начала перекрытия
            overlapping_speaker_segments.sort(key=lambda x: x[1])
            
            # Если только один спикер - просто назначаем его
            if len(set(s[0].speaker for s in overlapping_speaker_segments)) == 1:
                asr_seg.speaker = overlapping_speaker_segments[0][0].speaker
                results.append(asr_seg)
                continue
            
            # Несколько спикеров - разбиваем ASR сегмент ТОЛЬКО если он очень длинный (>10 сек)
            # Это предотвращает хаотичное перескакивание спикеров на коротких сегментах
            if asr_duration <= 10.0:
                # Для коротких сегментов назначаем доминирующего спикера
                asr_seg.speaker = self._find_dominant_speaker(
                    asr_seg.start_sec, asr_seg.end_sec, speaker_segments
                )
                results.append(asr_seg)
                logger.info(f"ASR сегмент {i} ({asr_duration:.2f}s): назначен спикер {asr_seg.speaker} (без разбиения)")
                continue
            
            # Разбиваем длинный сегмент (>10 сек) по границам спикеров
            # Собираем все границы спикеров внутри ASR сегмента
            boundaries = set()
            boundaries.add(asr_seg.start_sec)
            boundaries.add(asr_seg.end_sec)
            
            for spk_seg, _, _, _ in overlapping_speaker_segments:
                # Добавляем границы сегментов диаризации, если они внутри ASR сегмента
                if asr_seg.start_sec < spk_seg.start_sec < asr_seg.end_sec:
                    boundaries.add(spk_seg.start_sec)
                if asr_seg.start_sec < spk_seg.end_sec < asr_seg.end_sec:
                    boundaries.add(spk_seg.end_sec)
            
            # Сортируем границы
            sorted_boundaries = sorted(boundaries)
            
            # Создаём под-сегменты
            sub_segments_count = 0
            words = asr_seg.text.split()
            total_duration = asr_seg.end_sec - asr_seg.start_sec
            words_per_second = len(words) / total_duration if total_duration > 0 else 0
            
            for j in range(len(sorted_boundaries) - 1):
                sub_start = sorted_boundaries[j]
                sub_end = sorted_boundaries[j + 1]
                sub_duration = sub_end - sub_start
                
                if sub_duration < 0.1:  # Пропускаем очень короткие сегменты
                    continue
                
                sub_segments_count += 1
                
                # Находим спикера для этого под-сегмента
                sub_speaker = self._find_dominant_speaker(sub_start, sub_end, speaker_segments)
                
                # Распределяем текст пропорционально длительности
                # Берём слова для этого под-сегмента
                # Используем простой подход: делим текст на части пропорционально времени
                start_word_idx = int((sub_start - asr_seg.start_sec) * words_per_second)
                end_word_idx = int((sub_end - asr_seg.start_sec) * words_per_second)
                
                # Убедимся, что индексы в пределах
                start_word_idx = max(0, min(start_word_idx, len(words)))
                end_word_idx = max(start_word_idx, min(end_word_idx, len(words)))
                
                sub_text = " ".join(words[start_word_idx:end_word_idx])
                
                # Пропускаем пустые под-сегменты
                if not sub_text.strip():
                    continue
                
                results.append(Segment(
                    start_sec=round(sub_start, 3),
                    end_sec=round(sub_end, 3),
                    text=sub_text,
                    speaker=sub_speaker,
                ))
            
            # Логирование для сегментов с несколькими спикерами
            if sub_segments_count > 1:
                speakers_in_segment = set(s[0].speaker for s in overlapping_speaker_segments)
                logger.info(f"ASR сегмент {i} ({asr_duration:.2f}s) разбит на {sub_segments_count} под-сегментов со спикерами: {speakers_in_segment}")
        
        logger.info(f"Разбиение ASR сегментов: {original_count} -> {len(results)} сегментов")
        return results
    
    def _find_dominant_speaker(
        self,
        start: float,
        end: float,
        speaker_segments: List["SpeakerSegment"],
    ) -> str:
        """
        Найти доминирующего спикера для интервала.
        
        Вычисляет перекрытие между ASR сегментом и каждым
        сегментом диаризации, возвращает спикера с максимальным
        перекрытием.
        
        Args:
            start: Начало ASR сегмента
            end: Конец ASR сегмента
            speaker_segments: Сегменты диаризации
            
        Returns:
            Идентификатор спикера (например, "SPK1") или "SPK?" если не найдено
        """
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
