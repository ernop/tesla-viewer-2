# Tesla Viewer 2

Turns Tesla (and other) dashcam video into a persistent, browsable body of
evidence: video sets, license-plate detections, plate identities and their
full history — all stored in SQLite and connected through a Django admin.

Everything runs locally. Video files are read in place and never modified.

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python manage.py migrate
.venv/bin/python manage.py createsuperuser
```

ffmpeg/ffprobe must be on PATH. GPU plate recognition uses onnxruntime-gpu
(CUDA); it falls back to CPU automatically.

Build the viewer UI once (rebuild after frontend changes):

```bash
cd frontend && npm install && npm run build
```

## Running

Two processes:

```bash
# 1. Web: viewer at /, admin at /admin/, API at /api/
.venv/bin/python manage.py runserver

# 2. Background worker (scans, plate recognition)
.venv/bin/python manage.py worker
```

For frontend development, `npm run dev` in `frontend/` serves a hot-reloading
copy on port 5199 that proxies `/api` and `/media` to Django.

## Adding footage

```bash
# Register a TeslaCam folder (USB drive, copied archive, ...) and queue a scan
.venv/bin/python manage.py addsource /path/to/TeslaCam --label "USB drive"

# Re-scan all sources for new footage
.venv/bin/python manage.py scan

# Queue plate recognition for every unprocessed video set
.venv/bin/python manage.py scanplates --all

# Queue or run vehicle detection + make/model/year recognition (requires local Ollama)
.venv/bin/python manage.py scanvehicles --set 30 --sync
```

Sources, scan progress, video sets, plates, detections, and tracked vehicles are
all visible in the admin. Plate and vehicle scans can also be queued from a
VideoSet's admin actions or the VideoSet page.

## Data layout

All derived state lives under `data/` (override with `TV2_DATA_DIR`):

- `data/db.sqlite3` — the database (WAL mode; safe for web + worker).
- `data/derived/` — plate crops, vehicle-context crops, saved frames, and `vehicle_tracks/`.
- `data/models/` — cached ONNX detection models (`yolo26m-coco.onnx`).

## Structure

- `library/` — media sources, video sets, video files, TeslaCam scanning.
- `plates/` — plates, detections, frame samples, sightings, quality scoring,
  US jurisdiction classification, the fast-alpr pipeline.
- `vehicles/` — YOLO26m ONNX vehicle detection, ByteTrack-style multi-object
  tracking, plate cross-linking, local Ollama VLM make/model/year classifier
  (`qwen3-vl:30b-a3b-instruct-q4_K_M` default), GPU gate integration, and
  make/model summary rollups. See `docs/VEHICLE-RECOGNITION-SURVEY.md`.
- `jobs/` — durable ORM-backed job queue and the `worker` command.
- `api/` — django-ninja JSON API consumed by the viewer UI.
- `frontend/` — Vite + React viewer (library calendar, day view, plate
  catalog, plate profiles). Built output is served by Django.
- `server/` — Django project settings, URLs, SPA serving.
