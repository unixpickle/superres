# superres

Apple-friendly HAT super-resolution inference with a small local web app.

## Requirements

- macOS with Python 3.12
- `uv`
- One or more HAT x4 checkpoints, such as:
  - `~/Downloads/Real_HAT_GAN_SRx4.pth`
  - `~/Downloads/Real_HAT_GAN_sharper.pth`

## Setup

```bash
uv sync
```

This installs PyTorch, FastAPI, Pillow, and the local `superres` command.

## Launch

Pass one or more checkpoints. Each checkpoint is shown as a model option in the UI.

```bash
uv run superres \
  --model ~/Downloads/Real_HAT_GAN_SRx4.pth \
  --model ~/Downloads/Real_HAT_GAN_sharper.pth
```

Open:

```text
http://127.0.0.1:8000
```

To listen on all network interfaces:

```bash
uv run superres \
  --host 0.0.0.0 \
  --port 8001 \
  --model ~/Downloads/Real_HAT_GAN_SRx4.pth \
  --model ~/Downloads/Real_HAT_GAN_sharper.pth
```

Then open `http://<this-mac-ip>:8001` from another device on the network.

## Usage

Upload an image, choose a model, and run x4 super-resolution. The browser submits a background job and polls progress, so long GPU runs do not depend on one long page-load request.

The homepage lists all jobs from disk. Click a job to expand it and view the input and output images.

## Job Storage

Jobs are written to `jobs/` by default. Each job is stored as:

```text
jobs/<job_id>/job.json
jobs/<job_id>/input.png
jobs/<job_id>/result.png
```

To store jobs somewhere else:

```bash
uv run superres --jobs-dir ~/superres-jobs ~/Downloads/Real_HAT_GAN_SRx4.pth
```

## Device

The app uses MPS automatically when PyTorch reports that it is available. To force CPU:

```bash
uv run superres --device cpu ~/Downloads/Real_HAT_GAN_SRx4.pth
```

## Tiling

Larger images are processed in overlapping tiles by default. Progress is reported after each tile. You can tune this if needed:

```bash
uv run superres --tile-size 96 --tile-pad 32 ~/Downloads/Real_HAT_GAN_SRx4.pth
```

Use a smaller tile size for more frequent progress updates and lower peak memory use. Use a larger tile size for fewer seams and less overhead.

Use `--tile-size 0` to disable tiling and process the image in one model call.
