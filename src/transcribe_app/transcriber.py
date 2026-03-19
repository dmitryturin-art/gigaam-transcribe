from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List

import soundfile as sf
import torch
import torchaudio
import transformers
from transformers import AutoFeatureExtractor, AutoModel, AutoProcessor, AutoTokenizer
from transformers.dynamic_module_utils import get_class_from_dynamic_module

from .chunker import ChunkInfo


@dataclass
class Segment:
    start_sec: float
    end_sec: float
    text: str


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
        except Exception:
            processor = None

        if processor is None:
            try:
                processor = AutoProcessor.from_pretrained(
                    self.model_id,
                    trust_remote_code=True,
                )
            except Exception:
                processor = None

        if processor is not None:
            tokenizer = getattr(processor, "tokenizer", None)
            if tokenizer is None:
                try:
                    tokenizer = AutoTokenizer.from_pretrained(
                        self.model_id,
                        trust_remote_code=True,
                    )
                except Exception:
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
            return _FallbackProcessor(feature_extractor, tokenizer)
        except Exception:
            return None

    def _load_model(self) -> None:
        if self._model is not None:
            return
        self._torch_device = self._resolve_device()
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
                "Обновите transformers и установите зависимости модели (trust_remote_code).",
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
        if hasattr(self._model, "transcribe"):
            for attempt in (
                lambda: self._model.transcribe(str(path)),
                lambda: self._model.transcribe(audio.cpu().numpy(), sampling_rate=sample_rate),
                lambda: self._model.transcribe(audio, sampling_rate=sample_rate),
            ):
                try:
                    return attempt()
                except Exception:
                    continue

        if self._processor is None or self._tokenizer is None:
            raise RuntimeError(
                "Model transcribe failed and no processor/tokenizer is "
                "available for fallback generation. "
                "Обновите transformers и установите зависимости модели.",
            )

        try:
            return {"text": self._generate_text(audio, sample_rate)}
        except Exception as gen_exc:
            raise RuntimeError(
                "Model transcribe failed and fallback generation failed. "
                "Обновите transformers и установите зависимости модели.",
            ) from gen_exc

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

    def transcribe_chunks(self, chunks: Iterable[ChunkInfo]) -> List[Segment]:
        self._load_model()
        segments: List[Segment] = []

        for chunk in chunks:
            audio, sample_rate = self._load_audio(chunk.path)
            output = self._infer(chunk.path, audio, sample_rate)
            segments.extend(self._normalize_output(output, chunk))

        return segments
