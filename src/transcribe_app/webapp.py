from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any, Dict

from fastapi import BackgroundTasks, FastAPI, File, Form, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .assembler import assemble_segments
from .chunker import chunk_wav
from .config import AppConfig
from .converter import convert_m4a_to_wav
from .transcriber import GigaAMTranscriber
from .utils import ensure_dir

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


def _run_transcription(
    job_id: str,
    input_path: Path,
    output_path: Path,
    chunk_min: int,
    model_id: str,
    device: str,
    keep_wav: bool,
) -> None:
    job = jobs[job_id]
    job["status"] = "running"
    try:
        config = AppConfig(
            model_id=model_id,
            device=device,
            chunk_minutes=chunk_min,
            keep_wav=keep_wav,
            work_dir=WORK_DIR / job_id,
        )
        ensure_dir(config.work_dir)

        wav_path = config.work_dir / "input.wav"
        convert_m4a_to_wav(input_path, wav_path, config)

        chunks_dir = config.work_dir / "chunks"
        chunks = list(chunk_wav(wav_path, chunks_dir, config.chunk_minutes))

        transcriber = GigaAMTranscriber(model_id=config.model_id, device=config.device)
        segments = transcriber.transcribe_chunks(chunks)

        assemble_segments(segments, output_path)

        if not config.keep_wav:
            try:
                wav_path.unlink(missing_ok=True)
            except OSError:
                pass

        job["status"] = "done"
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
        <title>GigaAM Transcribe Web</title>
        <style>
          body { font-family: Arial, sans-serif; margin: 32px; max-width: 720px; }
          .row { margin-bottom: 12px; }
          .status { margin-top: 16px; padding: 12px; background: #f5f5f5; }
        </style>
      </head>
      <body>
        <h1>GigaAM Transcribe</h1>
        <form id="upload-form">
          <div class="row">
            <label>Аудио файл (M4A): <input type="file" name="file" accept=".m4a" required /></label>
          </div>
          <div class="row">
            <label>Chunk минут: <input type="number" name="chunk_min" value="15" min="5" max="30" /></label>
          </div>
          <div class="row">
            <label>Model ID: <input type="text" name="model_id" value="ai-sage/GigaAM-v3" /></label>
          </div>
          <div class="row">
            <label>Device: <input type="text" name="device" value="auto" /></label>
          </div>
          <button type="submit">Загрузить и транскрибировать</button>
        </form>
        <div id="status" class="status" hidden></div>
        <script>
          const form = document.getElementById('upload-form');
          const statusBox = document.getElementById('status');

          form.addEventListener('submit', async (e) => {
            e.preventDefault();
            statusBox.hidden = false;
            statusBox.textContent = 'Загрузка...';

            const formData = new FormData(form);
            const res = await fetch('/upload', { method: 'POST', body: formData });
            const data = await res.json();

            if (!res.ok) {
              statusBox.textContent = data.detail || 'Ошибка загрузки';
              return;
            }

            const jobId = data.job_id;
            statusBox.textContent = `Задача ${jobId} создана. Ожидание...`;

            const poll = async () => {
              const statusRes = await fetch(`/status/${jobId}`);
              const statusData = await statusRes.json();

              if (statusData.status === 'done') {
                statusBox.innerHTML = `Готово: <a href="${statusData.result_url}" target="_blank">Скачать результат</a>`;
                return;
              }
              if (statusData.status === 'error') {
                statusBox.textContent = `Ошибка: ${statusData.error}`;
                return;
              }

              statusBox.textContent = `Статус: ${statusData.status}`;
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
) -> JSONResponse:
    job_id = uuid.uuid4().hex
    suffix = Path(file.filename or "input.m4a").suffix or ".m4a"
    input_path = UPLOADS_DIR / f"{job_id}{suffix}"
    output_path = RESULTS_DIR / f"{job_id}.txt"

    jobs[job_id] = {
        "status": "queued",
        "result_url": None,
        "error": None,
    }

    with input_path.open("wb") as f:
        while True:
            chunk = await file.read(1024 * 1024)
            if not chunk:
                break
            f.write(chunk)

    background_tasks.add_task(
        _run_transcription,
        job_id,
        input_path,
        output_path,
        chunk_min,
        model_id,
        device,
        False,
    )

    return JSONResponse({"job_id": job_id})


@app.get("/status/{job_id}")
def status(job_id: str) -> JSONResponse:
    job = jobs.get(job_id)
    if not job:
        return JSONResponse({"status": "not_found"}, status_code=404)
    return JSONResponse(job)
