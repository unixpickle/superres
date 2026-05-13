from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import html
import io
import shutil
import threading
import time
import uuid
from pathlib import Path

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from PIL import Image, UnidentifiedImageError

from .inference import ModelPool, choose_device, normalize_model_specs


@dataclass
class Job:
    id: str
    filename: str
    model_name: str
    state: str = "queued"
    status: str = "Queued"
    completed_tiles: int = 0
    total_tiles: int = 1
    error: str | None = None
    created_at: float = field(default_factory=time.time)

    @property
    def progress(self) -> float:
        if self.state == "done":
            return 1.0
        if self.total_tiles <= 0:
            return 0.0
        return max(0.0, min(1.0, self.completed_tiles / self.total_tiles))


class JobStore:
    def __init__(self, root: Path):
        self.root = root
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()
        self.root.mkdir(parents=True, exist_ok=True)
        self._load_existing()

    def create(self, filename: str, model_name: str, input_image: Image.Image) -> Job:
        job = Job(id=uuid.uuid4().hex, filename=filename, model_name=model_name)
        with self._lock:
            self.job_dir(job.id).mkdir(parents=True, exist_ok=False)
            input_image.convert("RGB").save(self.input_path(job.id), format="PNG")
            self._jobs[job.id] = job
            self._write_metadata_locked(job)
            return Job(**job.__dict__)

    def list(self) -> list[Job]:
        with self._lock:
            return [Job(**job.__dict__) for job in sorted(self._jobs.values(), key=lambda item: item.created_at, reverse=True)]

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            job = self._jobs.get(job_id)
            return Job(**job.__dict__) if job is not None else None

    def mark_running(self, job_id: str, status: str):
        self.update(job_id, state="running", status=status)

    def mark_progress(self, job_id: str, completed_tiles: int, total_tiles: int):
        self.update(
            job_id,
            state="running",
            status=f"Processing tile {completed_tiles} of {total_tiles}",
            completed_tiles=completed_tiles,
            total_tiles=max(1, total_tiles),
        )

    def mark_done(self, job_id: str):
        self.update(
            job_id,
            state="done",
            status="Done",
            completed_tiles=1,
            total_tiles=1,
        )

    def mark_error(self, job_id: str, error: str):
        self.update(job_id, state="error", status="Failed", error=error)

    def update(self, job_id: str, **fields):
        with self._lock:
            job = self._jobs[job_id]
            for key, value in fields.items():
                setattr(job, key, value)
            self._write_metadata_locked(job)

    def job_dir(self, job_id: str) -> Path:
        return self.root / job_id

    def input_path(self, job_id: str) -> Path:
        return self.job_dir(job_id) / "input.png"

    def result_path(self, job_id: str) -> Path:
        return self.job_dir(job_id) / "result.png"

    def metadata_path(self, job_id: str) -> Path:
        return self.job_dir(job_id) / "job.json"

    def _load_existing(self):
        for metadata_path in sorted(self.root.glob("*/job.json")):
            try:
                data = json.loads(metadata_path.read_text())
                job = Job(**{key: data[key] for key in Job.__dataclass_fields__ if key in data})
            except (OSError, json.JSONDecodeError, TypeError, KeyError):
                continue
            if job.state == "running":
                job.state = "error"
                job.status = "Interrupted"
                job.error = "Server stopped before this job finished."
            self._jobs[job.id] = job

    def _write_metadata_locked(self, job: Job):
        data = {
            "id": job.id,
            "filename": job.filename,
            "model_name": job.model_name,
            "state": job.state,
            "status": job.status,
            "completed_tiles": job.completed_tiles,
            "total_tiles": job.total_tiles,
            "error": job.error,
            "created_at": job.created_at,
        }
        tmp_path = self.metadata_path(job.id).with_suffix(".tmp")
        tmp_path.write_text(json.dumps(data, indent=2, sort_keys=True))
        tmp_path.replace(self.metadata_path(job.id))


def create_app(
    model_paths: list[str],
    device_name: str = "auto",
    tile_size: int = 128,
    tile_pad: int = 32,
    jobs_dir: str = "jobs",
) -> FastAPI:
    device = choose_device(device_name)
    specs = normalize_model_specs(model_paths)
    pool = ModelPool(specs, device)

    app = FastAPI(title="Superres")
    app.state.model_pool = pool
    app.state.tile_size = tile_size
    app.state.tile_pad = tile_pad
    app.state.jobs = JobStore(Path(jobs_dir).expanduser().resolve())
    app.state.executor = ThreadPoolExecutor(max_workers=1)

    @app.on_event("shutdown")
    def shutdown_executor():
        app.state.executor.shutdown(wait=False, cancel_futures=True)

    @app.get("/", response_class=HTMLResponse)
    async def index():
        return render_page(pool=pool)

    @app.post("/api/jobs")
    async def create_job(
        request: Request,
        image: UploadFile = File(...),
        model_name: str = Form(...),
    ):
        payload = await image.read()
        try:
            source = Image.open(io.BytesIO(payload))
            source.load()
        except (UnidentifiedImageError, OSError) as error:
            raise HTTPException(status_code=400, detail="Upload a valid image file.") from error

        if model_name not in {spec.name for spec in request.app.state.model_pool.specs}:
            raise HTTPException(status_code=400, detail=f"Unknown model: {model_name}")

        filename = Path(image.filename or "image").stem
        job = request.app.state.jobs.create(filename=filename, model_name=model_name, input_image=source)
        request.app.state.executor.submit(
            run_job,
            request.app.state.jobs,
            request.app.state.model_pool,
            job.id,
            request.app.state.tile_size,
            request.app.state.tile_pad,
        )
        return JSONResponse({"job_id": job.id})

    @app.get("/api/jobs")
    async def list_jobs(request: Request):
        return JSONResponse({"jobs": [job_to_json(job) for job in request.app.state.jobs.list()]})

    @app.get("/api/jobs/{job_id}")
    async def get_job(request: Request, job_id: str):
        job = request.app.state.jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Unknown job.")
        return JSONResponse(job_to_json(job))

    @app.get("/api/jobs/{job_id}/input")
    async def get_input(request: Request, job_id: str):
        job = request.app.state.jobs.get(job_id)
        path = request.app.state.jobs.input_path(job_id)
        if job is None or not path.exists():
            raise HTTPException(status_code=404, detail="Input is not available.")
        return FileResponse(path, media_type="image/png")

    @app.get("/api/jobs/{job_id}/result")
    async def get_result(request: Request, job_id: str):
        job = request.app.state.jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Unknown job.")
        path = request.app.state.jobs.result_path(job_id)
        if not path.exists():
            raise HTTPException(status_code=404, detail="Result is not ready.")
        safe_filename = "".join(ch for ch in job.filename if ch.isalnum() or ch in ("-", "_")) or "superres"
        return FileResponse(
            path,
            media_type="image/png",
            headers={"Content-Disposition": f'inline; filename="{safe_filename}_superres.png"'},
        )

    return app


def run_job(
    jobs: JobStore,
    pool: ModelPool,
    job_id: str,
    tile_size: int,
    tile_pad: int,
):
    try:
        jobs.mark_running(job_id, "Loading image")
        source = Image.open(jobs.input_path(job_id))
        source.load()

        job = jobs.get(job_id)
        if job is None:
            return

        jobs.mark_running(job_id, "Loading model")
        model = pool.get(job.model_name)

        def progress(completed_tiles: int, total_tiles: int):
            jobs.mark_progress(job_id, completed_tiles, total_tiles)

        result = model.upscale(source, tile_size=tile_size, tile_pad=tile_pad, progress_callback=progress)
        tmp_path = jobs.result_path(job_id).with_suffix(".tmp.png")
        result.save(tmp_path, format="PNG")
        shutil.move(tmp_path, jobs.result_path(job_id))
        jobs.mark_done(job_id)
    except Exception as error:
        jobs.mark_error(job_id, str(error))


def job_to_json(job: Job) -> dict:
    return {
        "id": job.id,
        "state": job.state,
        "status": job.status,
        "progress": job.progress,
        "completed_tiles": job.completed_tiles,
        "total_tiles": job.total_tiles,
        "error": job.error,
        "input_url": f"/api/jobs/{job.id}/input",
        "result_url": f"/api/jobs/{job.id}/result" if job.state == "done" else None,
        "filename": job.filename,
        "model_name": job.model_name,
        "created_at": job.created_at,
    }


def render_page(pool: ModelPool) -> str:
    options = "\n".join(
        f'<option value="{html.escape(spec.name)}">{html.escape(spec.name)}</option>' for spec in pool.specs
    )
    device = html.escape(str(pool.device))
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Superres</title>
  <style>
    :root {{
      color-scheme: light dark;
      --bg: #f6f7f8;
      --fg: #17191c;
      --panel: #ffffff;
      --line: #d9dee5;
      --accent: #0f766e;
      --accent-hover: #0b5f59;
      --muted: #5d6875;
      --danger: #b91c1c;
      --track: #e3e7ec;
    }}
    @media (prefers-color-scheme: dark) {{
      :root {{
        --bg: #111315;
        --fg: #f0f3f5;
        --panel: #1a1d21;
        --line: #323842;
        --accent: #2dd4bf;
        --accent-hover: #5eead4;
        --muted: #a4adb8;
        --danger: #f87171;
        --track: #2a3038;
      }}
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      background: var(--bg);
      color: var(--fg);
    }}
    main {{
      width: min(1120px, calc(100vw - 32px));
      margin: 32px auto;
    }}
    header {{
      display: flex;
      align-items: baseline;
      justify-content: space-between;
      gap: 16px;
      margin-bottom: 20px;
    }}
    h1 {{
      margin: 0;
      font-size: 28px;
      line-height: 1.1;
      font-weight: 700;
    }}
    .device {{
      color: var(--muted);
      font-size: 14px;
      white-space: nowrap;
    }}
    form {{
      display: grid;
      grid-template-columns: 1fr 1fr auto;
      gap: 12px;
      align-items: end;
      padding: 16px;
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 8px;
    }}
    label {{
      display: grid;
      gap: 6px;
      color: var(--muted);
      font-size: 13px;
      font-weight: 600;
    }}
    input, select, button, .download {{
      min-height: 42px;
      border-radius: 6px;
      font: inherit;
    }}
    input, select {{
      width: 100%;
      border: 1px solid var(--line);
      background: transparent;
      color: var(--fg);
      padding: 8px 10px;
    }}
    button, .download {{
      border: 0;
      background: var(--accent);
      color: #ffffff;
      padding: 0 16px;
      font-weight: 700;
      cursor: pointer;
      text-decoration: none;
      display: inline-flex;
      align-items: center;
      justify-content: center;
    }}
    button:hover, .download:hover {{ background: var(--accent-hover); }}
    button:disabled {{
      cursor: wait;
      opacity: 0.7;
    }}
    .status {{
      margin-top: 14px;
      padding: 14px 16px;
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 8px;
      display: none;
      gap: 10px;
    }}
    .status.visible {{ display: grid; }}
    .status-line {{
      display: flex;
      justify-content: space-between;
      gap: 16px;
      color: var(--muted);
      font-size: 14px;
      font-weight: 600;
    }}
    .progress {{
      width: 100%;
      height: 12px;
      overflow: hidden;
      border-radius: 999px;
      background: var(--track);
    }}
    .bar {{
      width: 0%;
      height: 100%;
      background: var(--accent);
      transition: width 180ms ease;
    }}
    .error {{
      color: var(--danger);
      font-weight: 700;
    }}
    .jobs {{
      margin-top: 22px;
      display: grid;
      gap: 10px;
    }}
    .jobs-head {{
      display: flex;
      align-items: baseline;
      justify-content: space-between;
      gap: 16px;
    }}
    .jobs-head h2 {{
      margin: 0;
      font-size: 20px;
      line-height: 1.2;
    }}
    .muted {{
      color: var(--muted);
      font-size: 14px;
    }}
    .job {{
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 8px;
      overflow: hidden;
    }}
    .job-toggle {{
      width: 100%;
      min-height: 58px;
      border: 0;
      border-radius: 0;
      padding: 10px 14px;
      background: transparent;
      color: var(--fg);
      display: grid;
      grid-template-columns: minmax(120px, 1fr) minmax(120px, 180px) minmax(120px, 220px) 72px;
      gap: 12px;
      align-items: center;
      text-align: left;
      cursor: pointer;
    }}
    .job-toggle:hover {{ background: color-mix(in srgb, var(--accent) 8%, transparent); }}
    .job-main {{
      min-width: 0;
      display: grid;
      gap: 2px;
    }}
    .job-title {{
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
      font-weight: 700;
    }}
    .job-meta {{
      color: var(--muted);
      font-size: 13px;
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
    }}
    .state {{
      width: max-content;
      border: 1px solid var(--line);
      border-radius: 999px;
      padding: 4px 9px;
      color: var(--muted);
      font-size: 12px;
      font-weight: 800;
      text-transform: uppercase;
    }}
    .state.done {{ color: var(--accent); }}
    .state.error {{ color: var(--danger); }}
    .job-progress {{
      display: grid;
      gap: 6px;
    }}
    .job-progress .progress {{ height: 8px; }}
    .job-progress-text {{
      color: var(--muted);
      font-size: 12px;
      font-weight: 700;
    }}
    .job-percent {{
      color: var(--muted);
      font-size: 13px;
      font-weight: 800;
      text-align: right;
    }}
    .job-detail {{
      display: none;
      padding: 0 14px 14px;
    }}
    .job.open .job-detail {{ display: block; }}
    .job-images {{
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 12px;
      align-items: start;
    }}
    figure {{
      margin: 0;
      padding: 12px;
      border: 1px solid var(--line);
      border-radius: 8px;
    }}
    figcaption {{
      color: var(--muted);
      font-size: 13px;
      font-weight: 700;
      margin-bottom: 10px;
    }}
    img {{
      display: block;
      width: 100%;
      height: auto;
      border-radius: 4px;
      background: #0d0f11;
    }}
    .download {{
      margin-top: 12px;
      width: 100%;
    }}
    @media (max-width: 760px) {{
      main {{ width: min(100vw - 20px, 1120px); margin: 20px auto; }}
      header {{ display: grid; }}
      form {{ grid-template-columns: 1fr; }}
      .job-toggle {{ grid-template-columns: 1fr; }}
      .job-percent {{ text-align: left; }}
      .job-images {{ grid-template-columns: 1fr; }}
      .device {{ white-space: normal; }}
    }}
  </style>
</head>
<body>
  <main>
    <header>
      <h1>Superres</h1>
      <div class="device">Device: {device}</div>
    </header>
    <form id="upload-form">
      <label>Image
        <input id="image" type="file" name="image" accept="image/*" required>
      </label>
      <label>Model
        <select name="model_name">{options}</select>
      </label>
      <button id="run" type="submit">Run</button>
    </form>
    <section id="status" class="status" aria-live="polite">
      <div class="status-line">
        <span id="status-text">Queued</span>
        <span id="status-percent">0%</span>
      </div>
      <div class="progress"><div id="bar" class="bar"></div></div>
    </section>
    <section class="jobs">
      <div class="jobs-head">
        <h2>Jobs</h2>
        <div id="jobs-count" class="muted"></div>
      </div>
      <div id="jobs-list"></div>
    </section>
  </main>
  <script>
    const form = document.getElementById("upload-form");
    const imageInput = document.getElementById("image");
    const runButton = document.getElementById("run");
    const statusBox = document.getElementById("status");
    const statusText = document.getElementById("status-text");
    const statusPercent = document.getElementById("status-percent");
    const bar = document.getElementById("bar");
    const jobsList = document.getElementById("jobs-list");
    const jobsCount = document.getElementById("jobs-count");
    const expandedJobs = new Set();

    refreshJobs();
    setInterval(refreshJobs, 1500);

    form.addEventListener("submit", async (event) => {{
      event.preventDefault();
      const file = imageInput.files[0];
      if (!file) return;

      setStatus("Uploading", 0, false);
      runButton.disabled = true;

      try {{
        const response = await fetch("/api/jobs", {{
          method: "POST",
          body: new FormData(form),
        }});
        if (!response.ok) throw new Error(await errorText(response));
        const data = await response.json();
        expandedJobs.add(data.job_id);
        await refreshJobs();
        await pollJob(data.job_id);
      }} catch (error) {{
        setStatus(error.message || String(error), 0, true);
      }} finally {{
        runButton.disabled = false;
      }}
    }});

    async function pollJob(jobId) {{
      while (true) {{
        const response = await fetch(`/api/jobs/${{jobId}}`, {{ cache: "no-store" }});
        if (!response.ok) throw new Error(await errorText(response));
        const job = await response.json();
        setStatus(job.status, job.progress, job.state === "error");
        await refreshJobs();

        if (job.state === "done") {{
          await refreshJobs();
          return;
        }}
        if (job.state === "error") {{
          throw new Error(job.error || "Inference failed");
        }}
        await sleep(750);
      }}
    }}

    async function refreshJobs() {{
      const response = await fetch("/api/jobs", {{ cache: "no-store" }});
      if (!response.ok) return;
      const data = await response.json();
      jobsCount.textContent = `${{data.jobs.length}} job${{data.jobs.length === 1 ? "" : "s"}}`;
      jobsList.innerHTML = data.jobs.map(renderJob).join("");
      for (const button of jobsList.querySelectorAll(".job-toggle")) {{
        button.addEventListener("click", () => {{
          const id = button.closest(".job").dataset.jobId;
          if (expandedJobs.has(id)) expandedJobs.delete(id);
          else expandedJobs.add(id);
          refreshJobs();
        }});
      }}
    }}

    function renderJob(job) {{
      const percent = Math.round((job.progress || 0) * 100);
      const open = expandedJobs.has(job.id);
      const created = new Date(job.created_at * 1000).toLocaleString();
      const stateClass = `state ${{escapeHtml(job.state)}}`;
      const detail = open ? renderJobDetail(job) : "";
      return `
        <article class="job ${{open ? "open" : ""}}" data-job-id="${{escapeHtml(job.id)}}">
          <button type="button" class="job-toggle">
            <span class="job-main">
              <span class="job-title">${{escapeHtml(job.filename || job.id)}}</span>
              <span class="job-meta">${{escapeHtml(job.model_name)}} · ${{escapeHtml(created)}}</span>
            </span>
            <span class="${{stateClass}}">${{escapeHtml(job.state)}}</span>
            <span class="job-progress">
              <span class="progress"><span class="bar" style="width: ${{percent}}%"></span></span>
              <span class="job-progress-text">${{escapeHtml(job.status || "")}}</span>
            </span>
            <span class="job-percent">${{percent}}%</span>
          </button>
          <div class="job-detail">${{detail}}</div>
        </article>
      `;
    }}

    function renderJobDetail(job) {{
      const cacheKey = encodeURIComponent(job.id + "-" + job.state + "-" + job.progress);
      const result = job.result_url
        ? `<figure>
             <figcaption>Superres</figcaption>
             <img src="${{job.result_url}}?v=${{cacheKey}}" alt="Super-resolution output">
             <a class="download" href="${{job.result_url}}" download="${{escapeHtml(job.filename || "superres")}}_superres.png">Download PNG</a>
           </figure>`
        : `<figure>
             <figcaption>Superres</figcaption>
             <div class="${{job.state === "error" ? "error" : "muted"}}">${{escapeHtml(job.error || job.status || "Waiting")}}</div>
           </figure>`;
      return `
        <div class="job-images">
          <figure>
            <figcaption>Input</figcaption>
            <img src="${{job.input_url}}?v=${{cacheKey}}" alt="Input image">
          </figure>
          ${{result}}
        </div>
      `;
    }}

    function setStatus(text, progress, isError) {{
      const percent = Math.round((progress || 0) * 100);
      statusBox.classList.add("visible");
      statusText.textContent = text;
      statusText.classList.toggle("error", Boolean(isError));
      statusPercent.textContent = `${{percent}}%`;
      bar.style.width = `${{percent}}%`;
    }}

    async function errorText(response) {{
      try {{
        const body = await response.json();
        return body.detail || response.statusText;
      }} catch {{
        return response.statusText;
      }}
    }}

    function sleep(ms) {{
      return new Promise((resolve) => setTimeout(resolve, ms));
    }}

    function escapeHtml(value) {{
      return String(value ?? "")
        .replaceAll("&", "&amp;")
        .replaceAll("<", "&lt;")
        .replaceAll(">", "&gt;")
        .replaceAll('"', "&quot;")
        .replaceAll("'", "&#039;");
    }}
  </script>
</body>
</html>"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a local HAT super-resolution web app.")
    parser.add_argument("paths", nargs="*", help="Checkpoint paths. Equivalent to repeated --model flags.")
    parser.add_argument("--model", action="append", default=[], help="Checkpoint path. Can be passed more than once.")
    parser.add_argument("--host", default="127.0.0.1", help="Host to bind.")
    parser.add_argument("--port", type=int, default=8000, help="Port to bind.")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "mps"], help="Inference device.")
    parser.add_argument("--tile-size", type=int, default=128, help="Input tile size before x4 upscaling; 0 disables tiling.")
    parser.add_argument("--tile-pad", type=int, default=32, help="Input tile overlap.")
    parser.add_argument("--jobs-dir", default="jobs", help="Directory where job metadata and images are stored.")
    return parser.parse_args()


def main():
    args = parse_args()
    model_paths = [*args.model, *args.paths]
    if not model_paths:
        raise SystemExit("Pass at least one checkpoint path with --model or as a positional argument.")
    app = create_app(
        model_paths=model_paths,
        device_name=args.device,
        tile_size=args.tile_size,
        tile_pad=args.tile_pad,
        jobs_dir=args.jobs_dir,
    )
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
