from __future__ import annotations

import logging
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from typing import Callable, Iterable, List, Optional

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
    speaker: Optional[str] = None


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
        self._torch_device: Optional[torch.device] = None

    def _resolve_device(self) -> torch.device:
        if self.device == "auto":
            if torch.backends.mps.is_available():
                return torch.device("mps")
            return torch.device("cpu")
        return torch.device(self.device)

    def _load_processor(self) -> Optional[object]:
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

        if logger.isEnabledFor(logging.DEBUG):
            for pkg in ("sentencepiece", "tokenizers"):
                try:
                    version = metadata.version(pkg)
                except metadata.PackageNotFoundError:
                    version = "not-installed"
                logger.debug("Dependency %s=%s", pkg, version)

            for filename in ("processing_gigaam.py", "preprocessor_config.json"):
                try:
                    cached_path = cached_file(self.model_id, filename)
                    logger.debug("Model file %s cached at %s", filename, cached_path)
                except Exception as exc:
                    logger.debug("Model file %s not found in cache: %s", filename, exc)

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

        def _try_attempts(
            attempts: Iterable[tuple[str, callable]],
            method_name: str,
        ) -> tuple[bool, object, Optional[BaseException]]:
            last_exc: Optional[BaseException] = None
            for label, attempt in attempts:
                try:
                    return True, attempt(), None
                except TypeError as exc:
                    # Most common failure mode: wrong signature.
                    logger.debug("Model %s attempt failed (%s): %s", method_name, label, exc)
                    last_exc = exc
                except Exception as exc:
                    logger.warning("Model %s attempt failed (%s): %s", method_name, label, exc)
                    last_exc = exc
            return False, None, last_exc

        last_exc: Optional[BaseException] = None

        if hasattr(self._model, "transcribe_longform"):
            success, output, last_exc = _try_attempts(
                (
                    ("path", lambda: self._model.transcribe_longform(str(path))),
                    ("numpy", lambda: self._model.transcribe_longform(audio_numpy)),
                    ("torch", lambda: self._model.transcribe_longform(audio)),
                    (
                        "numpy+sampling_rate",
                        lambda: self._model.transcribe_longform(audio_numpy, sampling_rate=sample_rate),
                    ),
                    (
                        "torch+sampling_rate",
                        lambda: self._model.transcribe_longform(audio, sampling_rate=sample_rate),
                    ),
                ),
                "transcribe_longform",
            )
            if success:
                return output

            logger.info("transcribe_longform failed; falling back to manual short-chunk transcription")

        if hasattr(self._model, "transcribe"):
            success, output, last_exc = _try_attempts(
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
                        logger.warning("Failed to delete subchunk: %s", sub_path, exc_info=True)
                if manual_segments:
                    return manual_segments
            except Exception as exc:
                last_exc = exc

        last_error = None
        if last_exc is not None:
            last_error = f"{type(last_exc).__name__}: {last_exc}"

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

        def _pick_text(item: dict) -> str:
            return (
                item.get("text")
                or item.get("transcription")
                or item.get("utterance")
                or item.get("content")
                or ""
            )

        def _pick_time(item: dict) -> tuple[float, float]:
            # GigaAM may expose "boundaries".
            if "boundaries" in item:
                boundaries = item["boundaries"]
                if isinstance(boundaries, (tuple, list)) and len(boundaries) >= 2:
                    return float(boundaries[0]), float(boundaries[1])

            start = item.get("start")
            if start is None:
                start = item.get("start_time", 0.0)
            end = item.get("end")
            if end is None:
                end = item.get("end_time", start if start is not None else 0.0)
            return float(start or 0.0), float(end or start or 0.0)

        def _normalize_time(start: float, end: float) -> tuple[float, float]:
            if end <= start:
                return 0.0, max(chunk.end_sec - chunk.start_sec, 0.0)
            return start, end

        def _append_from_items(items: list) -> None:
            for item in items:
                if isinstance(item, dict):
                    start, end = _pick_time(item)
                    start, end = _normalize_time(start, end)
                    text = _pick_text(item)
                    self._append_segment(segments, start, end, text, chunk)
                elif isinstance(item, str):
                    self._append_segment(
                        segments,
                        0.0,
                        max(chunk.end_sec - chunk.start_sec, 0.0),
                        item,
                        chunk,
                    )

        if isinstance(output, str):
            self._append_segment(segments, 0.0, chunk.end_sec - chunk.start_sec, output, chunk)
            return segments

        if isinstance(output, dict):
            if "segments" in output:
                _append_from_items(output["segments"])
                return segments
            if "chunks" in output:
                for item in output["chunks"]:
                    if isinstance(item, dict) and "timestamp" in item:
                        timestamp = item.get("timestamp") or (0.0, 0.0)
                        start = timestamp[0] if len(timestamp) > 0 else 0.0
                        end = timestamp[1] if len(timestamp) > 1 else start
                        text = _pick_text(item)
                        self._append_segment(segments, start, end, text, chunk)
                    else:
                        start, end = _pick_time(item) if isinstance(item, dict) else (0.0, 0.0)
                        text = _pick_text(item) if isinstance(item, dict) else ""
                        self._append_segment(segments, start, end, text, chunk)
                return segments
            if "results" in output and isinstance(output["results"], list):
                _append_from_items(output["results"])
                return segments
            if "result" in output and isinstance(output["result"], list):
                _append_from_items(output["result"])
                return segments
            if "text" in output:
                text = output.get("text", "")
                self._append_segment(segments, 0.0, chunk.end_sec - chunk.start_sec, text, chunk)
                return segments

        if isinstance(output, list):
            _append_from_items(output)
            return segments

        return segments

    def transcribe_chunks(
        self,
        chunks: Iterable[ChunkInfo],
        progress_cb: Optional[Callable[[int, int], None]] = None,
    ) -> List[Segment]:
        self._load_model()
        segments: List[Segment] = []

        # Preserve existing progress_cb contract (processed/total).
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

        # Keep sorting here to preserve prior behavior.
        segments.sort(key=lambda x: x.start_sec)

        if logger.isEnabledFor(logging.DEBUG):
            starts = [seg.start_sec for seg in segments]
            inversions = [
                (idx - 1, idx, starts[idx - 1], starts[idx])
                for idx in range(1, len(starts))
                if starts[idx] < starts[idx - 1]
            ]
            if inversions:
                logger.debug(
                    "ASR output order issue: %d inversions detected (first=%s)",
                    len(inversions),
                    inversions[:5],
                )
            else:
                logger.debug("ASR output sorted by start_sec (count=%d)", len(starts))

        return segments
