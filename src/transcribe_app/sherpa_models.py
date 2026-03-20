from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)


@dataclass
class SherpaModelPaths:
    """Пути к файлам моделей Sherpa-ONNX."""
    
    # ASR модель GigaAM-v3
    asr_encoder: Path | None = None
    asr_decoder: Path | None = None
    asr_joiner: Path | None = None
    asr_tokens: Path | None = None
    
    # Модель speaker embedding для диаризации
    speaker_embedding: Path | None = None
    
    @property
    def asr_model_complete(self) -> bool:
        """Проверка полноты ASR модели."""
        return all([
            self.asr_encoder,
            self.asr_decoder,
            self.asr_joiner,
            self.asr_tokens,
        ])
    
    @property
    def diarization_model_complete(self) -> bool:
        """Проверка наличия модели диаризации."""
        return self.speaker_embedding is not None


class SherpaModelManager:
    """
    Менеджер для управления загрузкой и кэшированием моделей Sherpa-ONNX.
    
    Поддерживает два источника моделей:
    1. Локальный кэш (предпочтительно)
    2. Hugging Face Hub (для загрузки)
    
    Модели:
    - ASR: istupakov/gigaam-v3-onnx (GigaAM-v3 RNN-T в формате ONNX)
    - Speaker Embedding: csukuangfj/speaker-embedding-models (3Dspeaker для мультиязычной поддержки)
    """
    
    # HF репозитории с моделями
    # GigaAM-v3 ONNX от istupakov (содержит правильные метаданные)
    HF_ASR_MODEL_ID = "istupakov/gigaam-v3-onnx"
    # Мультиязычная модель speaker embedding (поддерживает RU/EN/ZH)
    HF_SPEAKER_MODEL_ID = "csukuangfj/speaker-embedding-models"
    
    # Имена файлов в репозиториях
    # Для gigaam-v3-onnx: используем RNN-T модель (полная версия, не int8)
    ASR_FILES = [
        "v3_rnnt_encoder.onnx",
        "v3_rnnt_decoder.onnx",
        "v3_rnnt_joint.onnx",
        "v3_vocab.txt",
    ]
    # 3Dspeaker CAM++ модель с поддержкой нескольких языков
    SPEAKER_FILES = ["3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx"]
    
    def __init__(self, cache_dir: Path | None = None) -> None:
        """
        Инициализировать менеджер моделей.
        
        Args:
            cache_dir: Директория для кэширования моделей.
                       По умолчанию ~/.cache/sherpa-onnx
        """
        self.cache_dir = cache_dir or Path.home() / ".cache" / "sherpa-onnx"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        
        # Директории для конкретных моделей
        self.asr_model_dir = self.cache_dir / "gigaam-v3"
        self.speaker_model_dir = self.cache_dir / "speaker-reid"
    
    def get_model_paths(self) -> SherpaModelPaths:
        """
        Получить пути к моделям.
        
        Проверяет наличие моделей в локальном кэше.
        Если модели не найдены, возвращает None для соответствующих полей.
        
        Returns:
            SherpaModelPaths с путями к найденным моделям
        """
        paths = SherpaModelPaths()
        
        # Проверка ASR модели (gigaam-v3-onnx структура)
        if self.asr_model_dir.exists():
            # RNN-T модель
            encoder = self.asr_model_dir / "v3_rnnt_encoder.onnx"
            decoder = self.asr_model_dir / "v3_rnnt_decoder.onnx"
            joiner = self.asr_model_dir / "v3_rnnt_joint.onnx"
            tokens = self.asr_model_dir / "v3_vocab.txt"
            
            if encoder.exists():
                paths.asr_encoder = encoder
            if decoder.exists():
                paths.asr_decoder = decoder
            if joiner.exists():
                paths.asr_joiner = joiner
            if tokens.exists():
                paths.asr_tokens = tokens
        
        # Проверка модели speaker embedding
        if self.speaker_model_dir.exists():
            speaker_model = self.speaker_model_dir / "3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx"
            if speaker_model.exists():
                paths.speaker_embedding = speaker_model
        
        return paths
    
    def download_asr_model(self) -> SherpaModelPaths:
        """
        Скачать ASR модель GigaAM-v3.
        
        Использует huggingface_hub для загрузки файлов модели.
        
        Returns:
            SherpaModelPaths с путями к загруженным файлам
            
        Raises:
            RuntimeError: Если загрузка не удалась
        """
        try:
            from huggingface_hub import snapshot_download
            
            logger.info(f"Загрузка ASR модели {self.HF_ASR_MODEL_ID}...")
            
            download_path = snapshot_download(
                repo_id=self.HF_ASR_MODEL_ID,
                local_dir=self.asr_model_dir,
                allow_patterns=self.ASR_FILES,
            )
            
            logger.info(f"Модель загружена в {download_path}")
            
            return self.get_model_paths()
            
        except ImportError:
            logger.warning(
                "huggingface_hub не установлен. "
                "Установите: pip install huggingface_hub"
            )
            raise RuntimeError(
                "Требуется huggingface_hub для загрузки моделей. "
                "Установите: pip install huggingface_hub"
            )
        except Exception as exc:
            logger.error(f"Ошибка загрузки ASR модели: {exc}")
            raise RuntimeError(f"Не удалось загрузить ASR модель: {exc}")
    
    def download_speaker_model(self) -> SherpaModelPaths:
        """
        Скачать модель speaker embedding для диаризации.
        
        Returns:
            SherpaModelPaths с путём к загруженной модели
            
        Raises:
            RuntimeError: Если загрузка не удалась
        """
        try:
            from huggingface_hub import snapshot_download
            
            logger.info(f"Загрузка модели спикера {self.HF_SPEAKER_MODEL_ID}...")
            
            download_path = snapshot_download(
                repo_id=self.HF_SPEAKER_MODEL_ID,
                local_dir=self.speaker_model_dir,
                allow_patterns=self.SPEAKER_FILES,
            )
            
            logger.info(f"Модель спикера загружена в {download_path}")
            
            return self.get_model_paths()
            
        except ImportError:
            logger.warning(
                "huggingface_hub не установлен. "
                "Установите: pip install huggingface_hub"
            )
            raise RuntimeError(
                "Требуется huggingface_hub для загрузки моделей. "
                "Установите: pip install huggingface_hub"
            )
        except Exception as exc:
            logger.error(f"Ошибка загрузки модели спикера: {exc}")
            raise RuntimeError(f"Не удалось загрузить модель спикера: {exc}")
    
    def ensure_models_available(
        self,
        download_asr: bool = True,
        download_speaker: bool = True,
    ) -> SherpaModelPaths:
        """
        Убедиться, что модели доступны.
        
        Если модели отсутствуют в кэше и download_* = True,
        пытается загрузить их из Hugging Face.
        
        Args:
            download_asr: Загружать ли ASR модель при отсутствии
            download_speaker: Загружать ли модель спикера при отсутствии
            
        Returns:
            SherpaModelPaths с путями к моделям
            
        Raises:
            RuntimeError: Если не удалось загрузить требуемые модели
        """
        paths = self.get_model_paths()
        
        # Проверка и загрузка ASR модели
        if download_asr and not paths.asr_model_complete:
            logger.info("ASR модель не найдена в кэше, загрузка...")
            paths = self.download_asr_model()
        
        # Проверка и загрузка модели спикера
        if download_speaker and not paths.speaker_embedding:
            logger.info("Модель спикера не найдена в кэше, загрузка...")
            paths = self.download_speaker_model()
        
        return paths
    
    def clear_cache(self) -> None:
        """
        Очистить кэш моделей.
        
        Удаляет все загруженные модели из кэш-директории.
        """
        import shutil
        
        if self.cache_dir.exists():
            shutil.rmtree(self.cache_dir)
            logger.info(f"Кэш моделей очищен: {self.cache_dir}")
        
        self.cache_dir.mkdir(parents=True, exist_ok=True)


def get_model_paths(cache_dir: Path | None = None) -> SherpaModelPaths:
    """
    Удобная функция для получения путей к моделям.
    
    Args:
        cache_dir: Опциональная директория кэша
        
    Returns:
        SherpaModelPaths с путями к найденным моделям
    """
    manager = SherpaModelManager(cache_dir=cache_dir)
    return manager.get_model_paths()
