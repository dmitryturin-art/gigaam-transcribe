from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, List

import sherpa_onnx

from .chunker import ChunkInfo
from .transcriber import Segment

logger = logging.getLogger(__name__)


@dataclass
class SherpaASRConfig:
    """Конфигурация ASR движка Sherpa-ONNX."""
    
    encoder: Path
    decoder: Path
    joiner: Path
    tokens: Path
    
    num_threads: int = 2
    sample_rate: int = 16000
    feature_dim: int = 80
    use_gpu: bool = False
    
    # Настройки декодирования
    decoding_method: str = "greedy_search"  # greedy_search | modified_beam_search
    max_active_paths: int = 4  # Для beam search


class SherpaASR:
    """
    ASR движок на базе Sherpa-ONNX для транскрибации аудио.
    
    Использует модель GigaAM-v3 в формате ONNX для распознавания
    русской речи.
    
    Пример использования:
        config = SherpaASRConfig(
            encoder=Path("models/encoder.onnx"),
            decoder=Path("models/decoder.onnx"),
            joiner=Path("models/joiner.onnx"),
            tokens=Path("models/tokens.txt"),
        )
        asr = SherpaASR(config)
        segments = asr.transcribe_file(Path("audio.wav"))
    """
    
    def __init__(self, config: SherpaASRConfig) -> None:
        """
        Инициализировать ASR движок.
        
        Args:
            config: Конфигурация ASR
        """
        self.config = config
        self._recognizer = self._create_recognizer()
    
    def _create_recognizer(self) -> sherpa_onnx.OfflineRecognizer:
        """
        Создать offline recognizer для транскрибации.
        
        Returns:
            Настроенный экземпляр OfflineRecognizer
        """
        # Конфигурация транскрибации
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
            decoding_method=self.config.decoding_method,
            max_active_paths=self.config.max_active_paths,
            enable_truncation=False,  # Не обрезать длинные аудио
        )
        
        return sherpa_onnx.OfflineRecognizer(recognizer_config)
    
    def transcribe_file(self, audio_path: Path) -> List[Segment]:
        """
        Транскрибировать аудио файл.
        
        Args:
            audio_path: Путь к WAV файлу
            
        Returns:
            Список сегментов с текстом (без детальных таймкодов,
            так как Sherpa-ONNX возвращает только текст)
        """
        try:
            # Чтение аудио
            audio = sherpa_onnx.read_audio(str(audio_path))
            
            # Создание стрима
            stream = self._recognizer.create_stream()
            stream.accept_waveform(self.config.sample_rate, audio)
            
            # Декодирование
            self._recognizer.decode_stream(stream)
            
            # Получение результата
            text = stream.result.text.strip()
            
            if not text:
                logger.warning(f"Пустой результат для {audio_path}")
                return []
            
            # Для offline recognizer Sherpa-ONNX не возвращает детальные
            # таймкоды, поэтому используем длительность файла
            import soundfile as sf
            info = sf.info(str(audio_path))
            duration = info.frames / info.samplerate
            
            return [Segment(
                start_sec=0.0,
                end_sec=duration,
                text=text,
            )]
            
        except Exception as exc:
            logger.error(f"Ошибка транскрибации {audio_path}: {exc}")
            raise
    
    def transcribe_chunks(
        self,
        chunks: Iterable[ChunkInfo],
        progress_cb: Callable[[int, int], None] | None = None,
    ) -> List[Segment]:
        """
        Транскрибировать список чанков.
        
        Args:
            chunks: Итерируемый список ChunkInfo
            progress_cb: Опциональный callback для прогресса (processed, total)
            
        Returns:
            Список сегментов с корректными таймкодами
        """
        chunks_list = list(chunks)
        total = len(chunks_list)
        results: List[Segment] = []
        
        if total == 0:
            logger.warning("Нет чанков для транскрибации")
            return results
        
        for idx, chunk in enumerate(chunks_list):
            try:
                segments = self.transcribe_file(chunk.path)
                
                # Коррекция таймкодов относительно начала оригинального файла
                for seg in segments:
                    seg.start_sec += chunk.start_sec
                    seg.end_sec += chunk.start_sec
                
                results.extend(segments)
                
            except Exception as exc:
                logger.error(f"Ошибка обработки чанка {chunk.path}: {exc}")
                # Продолжаем обработку следующих чанков
            
            # Обновление прогресса
            if progress_cb:
                progress_cb(idx + 1, total)
        
        return results
    
    @classmethod
    def from_model_paths(
        cls,
        encoder: Path,
        decoder: Path,
        joiner: Path,
        tokens: Path,
        **kwargs,
    ) -> "SherpaASR":
        """
        Создать ASR из путей к моделям.
        
        Args:
            encoder: Путь к encoder.onnx
            decoder: Путь к decoder.onnx
            joiner: Путь к joiner.onnx
            tokens: Путь к tokens.txt
            **kwargs: Дополнительные параметры для SherpaASRConfig
            
        Returns:
            Настроенный экземпляр SherpaASR
        """
        config = SherpaASRConfig(
            encoder=encoder,
            decoder=decoder,
            joiner=joiner,
            tokens=tokens,
            **kwargs,
        )
        return cls(config)
