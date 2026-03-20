from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch
import torchaudio
from sklearn.cluster import AgglomerativeClustering

logger = logging.getLogger(__name__)


@dataclass
class SpeakerSegment:
    """Сегмент диаризации с информацией о спикере."""
    
    speaker: str
    start_sec: float
    end_sec: float
    
    def __repr__(self) -> str:
        return f"SpeakerSegment(speaker={self.speaker}, {self.start_sec:.2f}s-{self.end_sec:.2f}s)"


@dataclass
class VadSegment:
    """Сегмент голосовой активности от VAD."""
    
    start_sec: float
    end_sec: float
    
    @property
    def duration(self) -> float:
        return self.end_sec - self.start_sec


class SileroVAD:
    """
    Обёртка над Silero VAD для детекции голосовой активности.
    
    Использует модель Silero для определения участков аудио,
    содержащих речь.
    """
    
    def __init__(
        self,
        threshold: float = 0.5,
        min_speech_duration_ms: int = 250,
        min_silence_duration_ms: int = 100,
        sampling_rate: int = 16000,
    ) -> None:
        """
        Инициализировать Silero VAD.
        
        Args:
            threshold: Порог уверенности VAD (0-1)
            min_speech_duration_ms: Минимальная длительность речи (мс)
            min_silence_duration_ms: Минимальная длительность тишины (мс)
            sampling_rate: Частота дискретизации аудио
        """
        self.threshold = threshold
        self.min_speech_duration_ms = min_speech_duration_ms
        self.min_silence_duration_ms = min_silence_duration_ms
        self.sampling_rate = sampling_rate
        self._model = self._load_model()
    
    def _load_model(self):
        """
        Загрузить модель Silero VAD через пакет silero_vad.
        
        Returns:
            Загруженная модель VAD
        """
        try:
            from silero_vad import load_silero_vad
            model = load_silero_vad()
            model.eval()
            logger.info("Загружена модель Silero VAD через пакет silero_vad")
            return model
        except ImportError:
            # Fallback на torch.hub
            logger.warning("Пакет silero_vad не найден, используем torch.hub")
            model, _ = torch.hub.load(
                repo_or_dir="snakers4/silero-vad",
                model="silero_vad",
                force_reload=False,
                trust_repo=True,
            )
            model.eval()
            return model
    
    def get_speech_segments(
        self,
        audio: np.ndarray,
        sampling_rate: int,
    ) -> List[VadSegment]:
        """
        Получить сегменты речи из аудио.
        
        Args:
            audio: Аудио данные (моно, float32, нормализованное)
            sampling_rate: Частота дискретизации
            
        Returns:
            Список сегментов голосовой активности
        """
        # Ресемплинг если нужно
        if sampling_rate != self.sampling_rate:
            audio = self._resample(audio, sampling_rate, self.sampling_rate)
        
        # Нормализация аудио
        audio_tensor = torch.from_numpy(audio)
        max_val = torch.max(torch.abs(audio_tensor))
        if max_val > 0:
            audio_tensor = audio_tensor / max_val
        
        # Использование silero_vad пакета если доступен
        try:
            from silero_vad import get_speech_timestamps
            
            speech_timestamps = get_speech_timestamps(
                audio_tensor,
                self._model,
                sampling_rate=self.sampling_rate,
                threshold=self.threshold,
                min_speech_duration_ms=self.min_speech_duration_ms,
                min_silence_duration_ms=self.min_silence_duration_ms,
            )
        except ImportError:
            # Fallback на torch.hub
            _, utils = torch.hub.load(
                repo_or_dir="snakers4/silero-vad",
                model="silero_vad",
                force_reload=False,
                trust_repo=True,
            )
            get_speech_timestamps = utils[0]
            
            speech_timestamps = get_speech_timestamps(
                audio_tensor,
                self._model,
                threshold=int(self.threshold * 100),
                sampling_rate=self.sampling_rate,
                min_speech_duration_ms=self.min_speech_duration_ms,
                min_silence_duration_ms=self.min_silence_duration_ms,
            )
        
        # Преобразование в VadSegment
        segments = []
        for ts in speech_timestamps:
            start_sec = ts["start"] / self.sampling_rate
            end_sec = ts["end"] / self.sampling_rate
            segments.append(VadSegment(start_sec=start_sec, end_sec=end_sec))
        
        return segments
    
    def _resample(
        self,
        audio: np.ndarray,
        orig_sr: int,
        target_sr: int,
    ) -> np.ndarray:
        """
        Ресемплинг аудио.
        
        Args:
            audio: Исходное аудио
            orig_sr: Исходная частота дискретизации
            target_sr: Целевая частота дискретизации
            
        Returns:
            Ресемплированное аудио
        """
        if orig_sr == target_sr:
            return audio
        
        audio_tensor = torch.from_numpy(audio)
        resampled = torchaudio.functional.resample(
            audio_tensor,
            orig_freq=orig_sr,
            new_freq=target_sr,
        )
        return resampled.numpy()


class SpeakerEmbeddingExtractor:
    """
    Извлечение speaker embedding с использованием SpeechBrain.
    
    Использует предобученную модель для извлечения векторных
    представлений голоса (эмбеддингов) из аудио сегментов.
    """
    
    def __init__(
        self,
        model_name: str = "speechbrain/spkrec-ecapa-voxceleb",
        model_path: Optional[Path] = None,
    ) -> None:
        """
        Инициализировать экстрактор эмбеддингов.
        
        Args:
            model_name: Название модели SpeechBrain (по умолчанию spkrec-ecapa-voxceleb)
            model_path: Путь к модели (опционально, загрузка из HF если None)
        """
        self.model_name = model_name
        self._model = None
        self._model_path = model_path
    
    def _load_model(self) -> None:
        """Загрузить модель speaker embedding из SpeechBrain."""
        try:
            from speechbrain.inference.speaker import EncoderClassifier
            
            if self._model_path:
                # Загрузка из локального файла
                self._model = EncoderClassifier.from_hparams(
                    source=str(self._model_path),
                )
            else:
                # Загрузка модели из Hugging Face
                self._model = EncoderClassifier.from_hparams(
                    source=self.model_name,
                )
            
            logger.info(f"Загружена модель speaker embedding: {self.model_name}")
            
        except ImportError:
            raise ImportError(
                "speechbrain не установлен. Установите: pip install speechbrain"
            )
    
    def extract_embedding(
        self,
        audio: np.ndarray,
        sampling_rate: int,
    ) -> np.ndarray:
        """
        Извлечь speaker embedding из аудио.
        
        Args:
            audio: Аудио данные (моно, float32)
            sampling_rate: Частота дискретизации
            
        Returns:
            Speaker embedding вектор
        """
        if self._model is None:
            self._load_model()
        
        # Ресемплинг к 16kHz если нужно
        target_sr = 16000
        if sampling_rate != target_sr:
            audio_tensor = torch.from_numpy(audio)
            audio_resampled = torchaudio.functional.resample(
                audio_tensor,
                orig_freq=sampling_rate,
                new_freq=target_sr,
            )
            audio = audio_resampled.numpy()
        
        # Извлечение эмбеддинга через SpeechBrain
        # SpeechBrain ожидает тензор形状 [batch, time] или [time]
        audio_tensor = torch.from_numpy(audio).unsqueeze(0)
        embedding = self._model.encode_batch(audio_tensor)
        
        # Нормализация
        embedding = embedding.squeeze().cpu().numpy()
        norm = np.linalg.norm(embedding)
        if norm > 0:
            embedding = embedding / norm
        
        return embedding
    
    def extract_embeddings_from_segments(
        self,
        audio: np.ndarray,
        sampling_rate: int,
        segments: List[VadSegment],
        max_segment_duration_sec: float = 5.0,
    ) -> List[Tuple[VadSegment, np.ndarray]]:
        """
        Извлечь эмбеддинги для каждого VAD сегмента.
        
        Длинные сегменты (>10 сек) разбиваются на под-сегменты для улучшения
        гранулярности диаризации. Короткие сегменты не разбиваются для
        стабильности меток спикеров.
        
        Args:
            audio: Полное аудио
            sampling_rate: Частота дискретизации
            segments: Список VAD сегментов
            max_segment_duration_sec: Максимальная длительность сегмента (сек)
            
        Returns:
            Список кортежей (сегмент, эмбеддинг)
        """
        results = []
        
        # Статистика длин VAD сегментов
        segment_durations = [seg.duration for seg in segments]
        if segment_durations:
            logger.info(f"VAD сегменты: min={min(segment_durations):.2f}s, max={max(segment_durations):.2f}s, avg={np.mean(segment_durations):.2f}s")
            long_segments_count = sum(1 for d in segment_durations if d > max_segment_duration_sec)
            logger.info(f"Длинные сегменты (>{max_segment_duration_sec}s): {long_segments_count} из {len(segments)}")
        
        for i, seg in enumerate(segments):
            start_sample = int(seg.start_sec * sampling_rate)
            end_sample = int(seg.end_sec * sampling_rate)
            segment_audio = audio[start_sample:end_sample]
            
            if len(segment_audio) < 1600:  # Минимум 100ms
                logger.warning(f"Сегмент {i} слишком короткий, пропускаем")
                continue
            
            # Разбиение длинных сегментов на под-сегменты (только для очень длинных >10 сек)
            # Это предотвращает хаотичное перескакивание спикеров на коротких сегментах
            if seg.duration > 10.0:
                sub_segments = self._split_long_segment(seg, max_segment_duration_sec)
                logger.info(f"VAD сегмент {i}: {seg.duration:.2f}s -> {len(sub_segments)} под-сегментов (разбиение длинного сегмента)")
            else:
                sub_segments = [seg]
                logger.info(f"VAD сегмент {i}: {seg.duration:.2f}s (без разбиения)")
            
            for j, sub_seg in enumerate(sub_segments):
                sub_start_sample = int(sub_seg.start_sec * sampling_rate)
                sub_end_sample = int(sub_seg.end_sec * sampling_rate)
                sub_audio = audio[sub_start_sample:sub_end_sample]
                
                if len(sub_audio) < 1600:  # Минимум 100ms
                    continue
                
                try:
                    embedding = self.extract_embedding(sub_audio, sampling_rate)
                    results.append((sub_seg, embedding))
                    logger.debug(f"Извлечён эмбеддинг для под-сегмента {i}.{j} ({sub_seg.duration:.2f}s)")
                except Exception as e:
                    logger.warning(f"Ошибка извлечения эмбеддинга для под-сегмента {i}.{j}: {e}")
        
        logger.info(f"Всего извлечено {len(results)} эмбеддингов из {len(segments)} VAD сегментов")
        return results
    
    def _split_long_segment(
        self,
        segment: VadSegment,
        max_duration_sec: float = 5.0,
    ) -> List[VadSegment]:
        """
        Разбить длинный VAD сегмент на под-сегменты фиксированной длины.
        
        Args:
            segment: VAD сегмент для разбиения
            max_duration_sec: Максимальная длительность под-сегмента
            
        Returns:
            Список под-сегментов
        """
        if segment.duration <= max_duration_sec:
            return [segment]
        
        # Логирование разбиения длинного сегмента
        num_subsegments = int(np.ceil(segment.duration / max_duration_sec))
        logger.debug(f"Разбиение сегмента {segment.start_sec:.2f}s-{segment.end_sec:.2f}s ({segment.duration:.2f}s) на {num_subsegments} под-сегментов")
        
        sub_segments = []
        current_start = segment.start_sec
        
        while current_start < segment.end_sec:
            sub_end = min(current_start + max_duration_sec, segment.end_sec)
            sub_segments.append(VadSegment(start_sec=current_start, end_sec=sub_end))
            current_start = sub_end
        
        return sub_segments


class SpeakerDiarizer:
    """
    Диаризация спикеров через VAD + Speaker Embedding + Clustering.
    
    Пайплайн:
    1. Silero VAD детектирует сегменты речи
    2. Speaker embedding извлекает векторы для каждого сегмента
    3. AgglomerativeClustering группирует сегменты по спикерам
    
    Пример использования:
        config = SpeakerDiarizerConfig(
            max_speakers=4,
            min_speaker_duration=0.5,
        )
        diarizer = SpeakerDiarizer(config)
        segments = diarizer.diarize(Path("audio.wav"))
    """
    
    def __init__(
        self,
        max_speakers: int = 4,
        min_speaker_duration: float = 1.0,
        vad_threshold: float = 0.5,
        clustering_threshold: float = 0.5,
        max_segment_duration_sec: float = 7.0,
    ) -> None:
        """
        Инициализировать диаризер.
        
        Args:
            max_speakers: Максимальное количество спикеров
            min_speaker_duration: Минимальная длительность спикера (сек)
            vad_threshold: Порог VAD (0-1)
            clustering_threshold: Порог кластеризации (0-1)
            max_segment_duration_sec: Максимальная длительность сегмента для извлечения эмбеддингов (сек)
        """
        self.max_speakers = max_speakers
        self.min_speaker_duration = min_speaker_duration
        self.vad_threshold = vad_threshold
        self.clustering_threshold = clustering_threshold
        self.max_segment_duration_sec = max_segment_duration_sec
        
        self._vad = SileroVAD(threshold=vad_threshold)
        self._embedding_extractor = SpeakerEmbeddingExtractor()
    
    def diarize(self, wav_path: Path) -> List[SpeakerSegment]:
        """
        Выполнить диаризацию аудио файла.
        
        Args:
            wav_path: Путь к WAV файлу
            
        Returns:
            Список сегментов с информацией о спикерах
        """
        try:
            # Чтение аудио
            audio, sampling_rate = torchaudio.load(str(wav_path))
            
            # Конвертация в моно
            if audio.shape[0] > 1:
                audio = audio.mean(dim=0, keepdim=True)
            
            audio = audio.squeeze().numpy()
            
            logger.info(f"Загружено аудио: {len(audio) / sampling_rate:.2f}s @ {sampling_rate}Hz")
            
            # Шаг 1: VAD детекция
            vad_segments = self._vad.get_speech_segments(audio, sampling_rate)
            logger.info(f"VAD обнаружил {len(vad_segments)} сегментов речи")
            
            if not vad_segments:
                logger.warning("VAD не обнаружил речи")
                return []
            
            # Детальное логирование VAD сегментов
            vad_durations = [seg.duration for seg in vad_segments]
            logger.info(f"VAD сегменты: min={min(vad_durations):.2f}s, max={max(vad_durations):.2f}s, avg={sum(vad_durations)/len(vad_durations):.2f}s")
            long_vad_count = sum(1 for d in vad_durations if d > self.max_segment_duration_sec)
            logger.info(f"Длинные VAD сегменты (>{self.max_segment_duration_sec}s): {long_vad_count} из {len(vad_segments)}")
            
            # Логирование первых 10 самых длинных VAD сегментов
            sorted_vad = sorted(vad_segments, key=lambda x: x.duration, reverse=True)[:10]
            for i, seg in enumerate(sorted_vad):
                logger.info(f"  VAD[{i}]: {seg.start_sec:.2f}s - {seg.end_sec:.2f}s ({seg.duration:.2f}s)")
            
            if not vad_segments:
                logger.warning("VAD не обнаружил речи")
                return []
            
            # Шаг 2: Извлечение speaker embeddings
            embedded_segments = self._embedding_extractor.extract_embeddings_from_segments(
                audio,
                sampling_rate,
                vad_segments,
                max_segment_duration_sec=self.max_segment_duration_sec,
            )
            logger.info(f"Извлечено {len(embedded_segments)} эмбеддингов (после разбиения длинных сегментов)")
            
            if len(embedded_segments) < 2:
                # Только один сегмент - один спикер
                if embedded_segments:
                    seg, _ = embedded_segments[0]
                    return [
                        SpeakerSegment(
                            speaker="SPK0",
                            start_sec=round(seg.start_sec, 3),
                            end_sec=round(seg.end_sec, 3),
                        )
                    ]
                return []
            
            # Шаг 3: Кластеризация эмбеддингов
            segments, embeddings = zip(*embedded_segments)
            embeddings_matrix = np.vstack(embeddings)
            
            # Логирование статистики эмбеддингов
            logger.info(f"Матрица эмбеддингов: {embeddings_matrix.shape}")
            logger.info(f"Среднее значение эмбеддингов: {np.mean(embeddings_matrix):.6f}")
            logger.info(f"Стд отклонение эмбеддингов: {np.std(embeddings_matrix):.6f}")
            
            # Вычисление попарных косинусных расстояний
            from sklearn.metrics import pairwise_distances
            cosine_distances = pairwise_distances(embeddings_matrix, metric="cosine")
            
            # Оценка количества спикеров через анализ распределения расстояний
            valid_distances = cosine_distances[np.triu_indices(len(cosine_distances), k=1)]
            
            # Статистики расстояний
            mean_distance = np.mean(valid_distances)
            std_distance = np.std(valid_distances)
            cv = std_distance / mean_distance if mean_distance > 0 else 0.5
            
            # Процентили расстояний для анализа распределения
            p25 = np.percentile(valid_distances, 25)
            p50 = np.percentile(valid_distances, 50)
            p75 = np.percentile(valid_distances, 75)
            p90 = np.percentile(valid_distances, 90)
            
            # Доли пар в разных диапазонах
            close_pairs_ratio = np.sum(valid_distances < 0.3) / len(valid_distances)
            far_pairs_ratio = np.sum(valid_distances > 0.9) / len(valid_distances)
            very_far_pairs_ratio = np.sum(valid_distances > 1.0) / len(valid_distances)
            
            logger.info(f"Расстояния: mean={mean_distance:.4f}, std={std_distance:.4f}, CV={cv:.4f}")
            logger.info(f"Перцентили: p25={p25:.4f}, p50={p50:.4f}, p75={p75:.4f}, p90={p90:.4f}")
            logger.info(f"Близкие пары (<0.3): {close_pairs_ratio:.2%}, далёкие (>0.9): {far_pairs_ratio:.2%}, очень далёкие (>1.0): {very_far_pairs_ratio:.2%}")
            
            # Эвристика для оценки количества спикеров
            # 1. Если CV > 0.25 и есть далёкие пары - минимум 2 спикера
            # 2. Если есть очень далёкие пары (>1.0) - возможен третий спикер
            # 3. Если близкие пары > 1% - возможны повторы одного спикера
            
            estimated_speakers = 2  # По умолчанию
            
            # Третий спикер обнаруживается по:
            # - Очень далёким парам (>1.0) > 5%
            # - Или p90 > 1.05
            if very_far_pairs_ratio > 0.05 or p90 > 1.05:
                estimated_speakers = 3
                logger.info("Обнаружен потенциальный третий спикер (очень далёкие пары)")
            
            # Четвёртый спикер - если p90 > 1.15 или CV > 0.3
            if p90 > 1.15 or cv > 0.3:
                estimated_speakers = max(estimated_speakers, 4)
                logger.info("Обнаружен потенциальный четвёртый спикер")
            
            # Ограничиваем количество спикеров
            estimated_speakers = max(2, min(estimated_speakers, self.max_speakers))
            logger.info(f"Оценено спикеров: {estimated_speakers}")
            
            # AgglomerativeClustering с linkage="ward" и евклидовой метрикой
            # Это стандартный подход для speaker embeddings
            clustering = AgglomerativeClustering(
                n_clusters=estimated_speakers,
                metric="euclidean",
                linkage="ward",
            )
            labels = clustering.fit_predict(embeddings_matrix)
            
            # Логирование распределения меток кластеров
            unique_labels, counts = np.unique(labels, return_counts=True)
            logger.info(f"Распределение меток кластеров: {dict(zip(unique_labels, counts))}")
            logger.info(f"Количество уникальных кластеров: {len(unique_labels)}")
            
            # Шаг 4: Преобразование в SpeakerSegment
            speaker_segments = []
            for seg, label in zip(segments, labels):
                duration = seg.duration
                if duration < self.min_speaker_duration:
                    continue
                
                speaker_segments.append(
                    SpeakerSegment(
                        speaker=f"SPK{label}",
                        start_sec=round(seg.start_sec, 3),
                        end_sec=round(seg.end_sec, 3),
                    )
                )
            
            # Сортировка по времени начала
            speaker_segments.sort(key=lambda x: x.start_sec)
            
            # Переименование спикеров по порядку появления
            speaker_segments = self._rename_speakers(speaker_segments)
            
            # Подсчёт количества уникальных спикеров
            n_speakers = len(set(seg.speaker for seg in speaker_segments))
            logger.info(f"Диаризация завершена: {len(speaker_segments)} сегментов, {n_speakers} спикеров")
            
            return speaker_segments
            
        except Exception as exc:
            logger.error(f"Ошибка диаризации {wav_path}: {exc}")
            raise
    
    def _estimate_num_speakers(
        self,
        embeddings: np.ndarray,
        min_distance: float = 0.12,
    ) -> int:
        """
        Оценить количество спикеров на основе расстояний между эмбеддингами.
        
        Args:
            embeddings: Матрица эмбеддингов
            min_distance: Минимальное расстояние между спикерами
            
        Returns:
            Оценённое количество спикеров
        """
        from sklearn.metrics import pairwise_distances
        
        # Вычисление попарных расстояний
        distances = pairwise_distances(embeddings, metric="cosine")
        
        # Логирование распределения расстояний
        np.fill_diagonal(distances, np.nan)
        logger.info(f"[Estimate] Распределение расстояний: mean={np.nanmean(distances):.4f}, std={np.nanstd(distances):.4f}")
        logger.info(f"[Estimate] min_distance порог: {min_distance}")
        
        # Подсчёт уникальных спикеров
        n_samples = len(embeddings)
        speaker_count = 1
        speaker_representatives = [0]
        speaker_distances = []  # Для отладки: расстояния до представителей
        
        for i in range(1, n_samples):
            is_new_speaker = True
            min_dist_to_rep = float('inf')
            closest_rep = -1
            
            for rep_idx in speaker_representatives:
                dist = distances[i, rep_idx]
                if dist < min_dist_to_rep:
                    min_dist_to_rep = dist
                    closest_rep = rep_idx
                if dist < min_distance:
                    is_new_speaker = False
                    break
            
            speaker_distances.append(min_dist_to_rep)
            
            if is_new_speaker:
                logger.debug(f"[Estimate] Сегмент {i} - новый спикер (мин. расстояние {min_dist_to_rep:.4f})")
                speaker_count += 1
                speaker_representatives.append(i)
            else:
                logger.debug(f"[Estimate] Сегмент {i} - тот же спикер что и {closest_rep} (расстояние {min_dist_to_rep:.4f})")
        
        logger.info(f"[Estimate] Оценено спикеров: {speaker_count}, макс: {self.max_speakers}")
        logger.info(f"[Estimate] Среднее мин. расстояние до представителя: {np.mean(speaker_distances):.4f}")
        
        return min(speaker_count, self.max_speakers)
    
    def _rename_speakers(
        self,
        segments: List[SpeakerSegment],
    ) -> List[SpeakerSegment]:
        """
        Переименовать спикеров по порядку первого появления.
        
        Args:
            segments: Список сегментов
            
        Returns:
            Список с переименованными спикерами
        """
        speaker_map = {}
        next_speaker_id = 0
        renamed = []
        
        for seg in sorted(segments, key=lambda x: x.start_sec):
            old_speaker = seg.speaker
            if old_speaker not in speaker_map:
                speaker_map[old_speaker] = f"SPK{next_speaker_id}"
                next_speaker_id += 1
            
            renamed.append(
                SpeakerSegment(
                    speaker=speaker_map[old_speaker],
                    start_sec=seg.start_sec,
                    end_sec=seg.end_sec,
                )
            )
        
        return renamed


def merge_speaker_segments(
    segments: List[SpeakerSegment],
    gap_threshold: float = 0.15,
) -> List[SpeakerSegment]:
    """
    Объединить соседние сегменты одного спикера.
    
    Если между двумя сегментами одного спикера меньше gap_threshold,
    они объединяются в один сегмент.
    
    Args:
        segments: Список сегментов для объединения
        gap_threshold: Максимальный разрыв для объединения (сек)
        
    Returns:
        Объединённый список сегментов
    """
    if not segments:
        return []
    
    # Логирование до объединения
    logger.info(f"merge_speaker_segments: {len(segments)} сегментов до объединения, gap_threshold={gap_threshold}s")
    
    # Статистика длин сегментов до объединения
    lengths_before = [seg.end_sec - seg.start_sec for seg in segments]
    logger.info(f"  До: min={min(lengths_before):.2f}s, max={max(lengths_before):.2f}s, avg={sum(lengths_before)/len(lengths_before):.2f}s")
    
    # Распределение спикеров до объединения
    speaker_counts_before = {}
    for seg in segments:
        speaker_counts_before[seg.speaker] = speaker_counts_before.get(seg.speaker, 0) + 1
    logger.info(f"  До: распределение по спикерам: {speaker_counts_before}")
    
    # Сортировка по времени начала
    sorted_segments = sorted(segments, key=lambda x: x.start_sec)
    
    merged: List[SpeakerSegment] = []
    current = sorted_segments[0]
    merge_count = 0
    
    for next_seg in sorted_segments[1:]:
        if (
            next_seg.speaker == current.speaker
            and (next_seg.start_sec - current.end_sec) <= gap_threshold
        ):
            # Объединение сегментов
            current = SpeakerSegment(
                speaker=current.speaker,
                start_sec=current.start_sec,
                end_sec=max(current.end_sec, next_seg.end_sec),
            )
            merge_count += 1
        else:
            # Сохранение текущего и переход к следующему
            merged.append(current)
            current = next_seg
    
    merged.append(current)
    
    # Логирование после объединения
    logger.info(f"merge_speaker_segments: {len(merged)} сегментов после объединения (объединено {merge_count} сегментов)")
    
    # Статистика длин сегментов после объединения
    lengths_after = [seg.end_sec - seg.start_sec for seg in merged]
    logger.info(f"  После: min={min(lengths_after):.2f}s, max={max(lengths_after):.2f}s, avg={sum(lengths_after)/len(lengths_after):.2f}s")
    
    # Распределение спикеров после объединения
    speaker_counts_after = {}
    for seg in merged:
        speaker_counts_after[seg.speaker] = speaker_counts_after.get(seg.speaker, 0) + 1
    logger.info(f"  После: распределение по спикерам: {speaker_counts_after}")
    
    # Логирование длинных сегментов (>10 сек) после объединения
    long_segments = [seg for seg in merged if seg.end_sec - seg.start_sec > 10]
    if long_segments:
        logger.warning(f"  Обнаружено {len(long_segments)} длинных сегментов (>10s) после объединения:")
        for seg in long_segments[:5]:
            logger.warning(f"    {seg.speaker}: {seg.start_sec:.2f}s - {seg.end_sec:.2f}s ({seg.end_sec - seg.start_sec:.2f}s)")
    
    return merged
