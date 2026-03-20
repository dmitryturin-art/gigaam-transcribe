from __future__ import annotations

import logging
import re
import shutil
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict

from fastapi import BackgroundTasks, FastAPI, File, Form, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .assembler import assemble_segments
from .chunker import chunk_wav
from .config import AppConfig
from .converter import convert_m4a_to_wav
from .transcriber import GigaAMTranscriber, SherpaTranscriber
from .utils import ensure_dir

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parents[2]
OUTPUTS_DIR = BASE_DIR / "outputs"
UPLOADS_DIR = OUTPUTS_DIR / "uploads"
RESULTS_DIR = OUTPUTS_DIR / "results"
WORK_DIR = OUTPUTS_DIR / "_work"

ensure_dir(UPLOADS_DIR)
ensure_dir(RESULTS_DIR)
ensure_dir(WORK_DIR)

app = FastAPI(title="GigaAM Transcribe Web")
app.mount("/outputs", StaticFiles(directory=OUTPUTS_DIR), name="outputs")

jobs: Dict[str, Dict[str, Any]] = {}


def _update_progress(job_id: str, processed: int, total: int) -> None:
    job = jobs.get(job_id)
    if not job:
        return
    total_safe = max(total, 1)
    progress = int(round(processed / total_safe * 100))
    job["progress"] = min(100, max(0, progress))
    job["processed"] = processed
    job["total"] = total


def _run_transcription(
    job_id: str,
    input_path: Path,
    output_path: Path,
    chunk_min: int,
    model_id: str,
    device: str,
    keep_wav: bool,
    use_sherpa: bool = False,
    diarize: bool = False,
    max_speakers: int = 4,
) -> None:
    job = jobs[job_id]
    job["status"] = "running"
    try:
        from .sherpa_models import SherpaModelManager
        from .sherpa_asr import SherpaASR, SherpaASRConfig
        from .sherpa_diarizer import SherpaDiarizer, SherpaDiarizerConfig

        config = AppConfig(
            model_id=model_id,
            device=device,
            chunk_minutes=chunk_min,
            keep_wav=keep_wav,
            work_dir=WORK_DIR / job_id,
            use_sherpa=use_sherpa,
            diarization_enabled=diarize,
            diarization_max_speakers=max_speakers,
        )
        ensure_dir(config.work_dir)

        wav_path = config.work_dir / "input.wav"
        convert_m4a_to_wav(input_path, wav_path, config)

        chunks_dir = config.work_dir / "chunks"
        chunks = list(chunk_wav(wav_path, chunks_dir, config.chunk_minutes))

        # Выбор транскрайбера
        if config.use_sherpa:
            # Получение путей к моделям
            model_manager = SherpaModelManager(cache_dir=config.sherpa_cache_dir)
            model_paths = model_manager.get_model_paths()

            # Проверка наличия моделей
            if not model_paths.asr_model_complete:
                logger.info("ASR модель не найдена, попытка загрузки...")
                model_paths = model_manager.download_asr_model()

            if config.diarization_enabled and not model_paths.speaker_embedding:
                logger.info("Модель спикера не найдена, попытка загрузки...")
                model_paths = model_manager.download_speaker_model()

            # Создание конфигурации ASR
            asr_config = SherpaASRConfig(
                encoder=model_paths.asr_encoder,
                decoder=model_paths.asr_decoder,
                joiner=model_paths.asr_joiner,
                tokens=model_paths.asr_tokens,
            )

            # Создание конфигурации диаризера (если включено)
            diarizer_config = None
            if config.diarization_enabled and model_paths.speaker_embedding:
                diarizer_config = SherpaDiarizerConfig(
                    speaker_embedding_model=model_paths.speaker_embedding,
                    max_speakers=config.diarization_max_speakers,
                )
            elif config.diarization_enabled:
                logger.warning("Диаризация включена, но модель спикера не найдена")

            # Создание транскрайбера
            transcriber = SherpaTranscriber(
                asr_config=asr_config,
                diarizer_config=diarizer_config,
                enable_diarization=config.diarization_enabled,
            )

            segments = transcriber.transcribe_chunks(
                chunks,
                wav_path_for_diarization=wav_path if config.diarization_enabled else None,
                progress_cb=lambda processed, total: _update_progress(job_id, processed, total),
            )

        else:
            # Существующий GigaAMTranscriber
            transcriber = GigaAMTranscriber(model_id=config.model_id, device=config.device)
            segments = transcriber.transcribe_chunks(
                chunks,
                progress_cb=lambda processed, total: _update_progress(job_id, processed, total),
            )

        assemble_segments(segments, output_path)

        if not config.keep_wav:
            try:
                wav_path.unlink(missing_ok=True)
            except OSError:
                pass

        try:
            input_path.unlink(missing_ok=True)
        except OSError:
            pass

        try:
            shutil.rmtree(chunks_dir, ignore_errors=True)
        except OSError:
            pass

        job["status"] = "done"
        job["progress"] = 100
        job["result_url"] = f"/outputs/results/{output_path.name}"
    except Exception as exc:  # pragma: no cover - runtime handling
        job["status"] = "error"
        job["error"] = str(exc)


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    html = """
    <!doctype html>
    <html lang="ru">
      <head>
        <meta charset="utf-8" />
        <meta name="viewport" content="width=device-width, initial-scale=1" />
        <title>GigaAM Transcribe</title>
        <style>
          :root {
            color-scheme: light;
            --bg: #f6f7fb;
            --card: #ffffff;
            --text: #1f2937;
            --muted: #6b7280;
            --accent: #2563eb;
            --accent-hover: #1d4ed8;
            --border: #e5e7eb;
            --success: #16a34a;
            --error: #dc2626;
            --shadow: 0 10px 30px rgba(15, 23, 42, 0.08);
          }
          * { box-sizing: border-box; }
          body {
            margin: 0;
            font-family: "Inter", "Segoe UI", Arial, sans-serif;
            background: var(--bg);
            color: var(--text);
            display: flex;
            justify-content: center;
            padding: 48px 16px;
          }
          .container {
            width: min(860px, 100%);
          }
          header {
            margin-bottom: 24px;
          }
          h1 {
            margin: 0 0 6px;
            font-size: 32px;
            font-weight: 700;
          }
          .subtitle {
            margin: 0;
            color: var(--muted);
            font-size: 15px;
          }
          .card {
            background: var(--card);
            border: 1px solid var(--border);
            border-radius: 16px;
            padding: 24px;
            box-shadow: var(--shadow);
          }
          form {
            display: grid;
            gap: 16px;
          }
          label {
            display: flex;
            flex-direction: column;
            gap: 6px;
            font-size: 14px;
            color: var(--muted);
          }
          input[type="file"],
          input[type="number"],
          input[type="text"] {
            padding: 10px 12px;
            border-radius: 10px;
            border: 1px solid var(--border);
            font-size: 14px;
            color: var(--text);
          }
          input[type="file"] {
            padding: 9px;
          }
          .row {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 12px;
          }
          .actions {
            display: flex;
            align-items: center;
            gap: 16px;
            flex-wrap: wrap;
          }
          button {
            background: var(--accent);
            color: #fff;
            border: none;
            border-radius: 10px;
            padding: 12px 18px;
            font-size: 15px;
            cursor: pointer;
            transition: background 0.2s ease;
          }
          button:hover {
            background: var(--accent-hover);
          }
          .hint {
            font-size: 13px;
            color: var(--muted);
          }
          .status {
            margin-top: 18px;
            padding: 14px 16px;
            border-radius: 12px;
            border: 1px solid var(--border);
            background: #f9fafb;
            font-size: 14px;
          }
          .status.success { border-color: rgba(22, 163, 74, 0.2); color: var(--success); }
          .status.error { border-color: rgba(220, 38, 38, 0.2); color: var(--error); }
          .status a { color: var(--accent); text-decoration: none; font-weight: 600; }
          .status a:hover { text-decoration: underline; }
          .progress {
            margin-top: 12px;
            height: 10px;
            background: #e5e7eb;
            border-radius: 999px;
            overflow: hidden;
          }
          .progress > span {
            display: block;
            height: 100%;
            background: linear-gradient(90deg, #2563eb, #60a5fa);
            width: 0%;
            transition: width 0.3s ease;
          }
        </style>
      </head>
      <body>
        <div class="container">
          <header>
            <h1>GigaAM Transcribe</h1>
            <p class="subtitle">Загрузите аудио и получите текстовую расшифровку с удобным именем файла.</p>
          </header>
          <div class="card">
            <form id="upload-form">
              <label>
                Аудио файл (M4A/MP3)
                <input type="file" name="file" accept=".m4a,.mp3,audio/m4a,audio/mp3" required />
              </label>
              <div class="row">
                <label>
                  Chunk минут
                  <input type="number" name="chunk_min" value="15" min="5" max="30" />
                </label>
                <label>
                  Model ID
                  <input type="text" name="model_id" value="ai-sage/GigaAM-v3" />
                </label>
                <label>
                  Device
                  <input type="text" name="device" value="auto" />
                </label>
              </div>
              <div class="row">
                <label style="display: flex; flex-direction: row; align-items: center; gap: 8px;">
                  <input type="checkbox" name="diarize" value="1" />
                  <span>Диаризация спикеров (Sherpa-ONNX)</span>
                </label>
                <label>
                  Макс. спикеров
                  <input type="number" name="max_speakers" value="4" min="1" max="10" />
                </label>
              </div>
              <div class="actions">
                <button type="submit">Загрузить и транскрибировать</button>
                <span class="hint">Результат будет сохранён в TXT с датой/временем. Диаризация использует Sherpa-ONNX.</span>
              </div>
            </form>
            <div id="status" class="status" hidden></div>
            <div id="progress" class="progress" hidden><span></span></div>
          </div>
        </div>
        <script>
          const form = document.getElementById('upload-form');
          const statusBox = document.getElementById('status');
          const progressBar = document.querySelector('#progress span');
          const progressWrap = document.getElementById('progress');

          form.addEventListener('submit', async (e) => {
            e.preventDefault();
            statusBox.hidden = false;
            statusBox.className = 'status';
            statusBox.textContent = 'Загрузка...';
            progressWrap.hidden = false;
            progressBar.style.width = '0%';

            const formData = new FormData(form);
            const res = await fetch('/upload', { method: 'POST', body: formData });
            const data = await res.json();

            if (!res.ok) {
              statusBox.classList.add('error');
              statusBox.textContent = data.detail || 'Ошибка загрузки';
              return;
            }

            const jobId = data.job_id;
            statusBox.textContent = `Задача ${jobId} создана. Ожидание...`;

            const poll = async () => {
              const statusRes = await fetch(`/status/${jobId}`);
              const statusData = await statusRes.json();

              if (statusData.status === 'done') {
                statusBox.classList.add('success');
                statusBox.innerHTML = `Готово: <a href="${statusData.result_url}" target="_blank">Скачать результат</a>`;
                progressBar.style.width = '100%';
                return;
              }
              if (statusData.status === 'error') {
                statusBox.classList.add('error');
                statusBox.textContent = `Ошибка: ${statusData.error}`;
                progressBar.style.width = '0%';
                return;
              }

              const progress = Number.isFinite(statusData.progress) ? statusData.progress : 0;
              const processed = statusData.processed ?? 0;
              const total = statusData.total ?? '...';
              progressBar.style.width = `${progress}%`;
              statusBox.textContent = `Статус: ${statusData.status}. Прогресс: ${progress}% (${processed}/${total})`;
              setTimeout(poll, 2000);
            };

            setTimeout(poll, 1000);
          });
        </script>
      </body>
    </html>
    """
    return HTMLResponse(content=html)


@app.post("/upload")
async def upload(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    chunk_min: int = Form(15),
    model_id: str = Form("ai-sage/GigaAM-v3"),
    device: str = Form("auto"),
    diarize: str = Form("0"),
    max_speakers: int = Form(4),
) -> JSONResponse:
    """
    Загрузка файла и запуск транскрипции.
    
    При включенной диаризации автоматически используется Sherpa-ONNX.
    """
    job_id = uuid.uuid4().hex
    filename = file.filename or "input.m4a"
    suffix = Path(filename).suffix or ".m4a"
    safe_stem = re.sub(r"[^a-zA-Z0-9а-яА-Я_-]+", "_", Path(filename).stem).strip("_")
    if not safe_stem:
        safe_stem = "audio"
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    input_path = UPLOADS_DIR / f"{job_id}{suffix}"
    output_path = RESULTS_DIR / f"{safe_stem}_{timestamp}_{job_id[:8]}.txt"

    jobs[job_id] = {
        "status": "queued",
        "result_url": None,
        "error": None,
        "progress": 0,
        "processed": 0,
        "total": None,
    }

    with input_path.open("wb") as f:
        while True:
            chunk = await file.read(1024 * 1024)
            if not chunk:
                break
            f.write(chunk)

    # Диаризация автоматически включает Sherpa-ONNX
    enable_diarization = diarize == "1"
    
    background_tasks.add_task(
        _run_transcription,
        job_id,
        input_path,
        output_path,
        chunk_min,
        model_id,
        device,
        False,
        enable_diarization,  # use_sherpa = diarize
        enable_diarization,  # diarize
        max_speakers,
    )

    return JSONResponse({"job_id": job_id})


@app.get("/status/{job_id}")
def status(job_id: str) -> JSONResponse:
    job = jobs.get(job_id)
    if not job:
        return JSONResponse({"status": "not_found"}, status_code=404)
    return JSONResponse(job)
