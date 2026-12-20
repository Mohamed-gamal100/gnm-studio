# GNM Studio

A small web app for Google's **GNM Head** model: a 3D human head you can reshape,
give expressions to, turn, and export — in the browser, with a Python backend
doing the actual mesh generation.

- Model: [google/GNM](https://github.com/google/GNM), `gnm/shape`, GNM Head v4
  (17,821 vertices, 35,324 triangles, skin + eyeballs + teeth + tongue).
- Licence: Apache-2.0 for the code and for the weights. Free for personal and
  commercial use.
- Backend: Python 3.12, FastAPI, NumPy.
- Front end: three.js, vendored in `frontend/vendor/` so it works offline.

## What it does today

- Renders the GNM head live in the browser (WebGL), orbit + zoom.
- **Face tab:** sample an identity from GNM's identity decoder (gender ×
  ethnicity classes), regenerate it with one button, scale identity strength.
- **Expression tab:** 20 expression presets from GNM's expression sampler
  (`happy`, `surprise`, `smile_wide`, `wink_left`, `snarl`, `tongue_center`, …).
  Tap one, or tap several to blend them, with an intensity slider.
- **Pose tab:** yaw / pitch / roll sliders for head, neck and both eyes.
- **Export tab:** skin tone, wireframe toggle, PNG snapshot, GLB and OBJ
  download with per-part vertex colours, and a preset JSON holding the exact
  parameter vectors so the same head can be rebuilt later.
- **Photo tab:** upload a portrait and fit the head to it. This needs the
  optional `gnm/prediction` stack — see [Photo mode](#photo-mode-optional).

## Quick start

Requires **Python 3.12+** and git. Tested on Linux; macOS should behave the same.

```bash
git clone <this repo> gnm-studio
cd gnm-studio

python3.12 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
pip install --no-deps "google-gnm @ git+https://github.com/google/gnm.git"

python tools/fetch_model.py          # downloads the 54 MB model once
uvicorn backend.main:app --port 8000
```

Open <http://127.0.0.1:8000>. The first request loads the model (about 1 second);
every slider move asks the backend for a fresh mesh (30–60 ms on one CPU core).

`./run.sh` does the same thing in one step and takes an optional port.

Why the `--no-deps` on the GNM install: the package declares TensorFlow as a
dependency, but this app only uses the NumPy backend. Installing it without
dependencies keeps the environment at a few hundred MB instead of several GB.
If you also want the TensorFlow backend, drop `--no-deps`.

## Hardware

| What | Minimum | Comfortable |
| --- | --- | --- |
| CPU | 1 core | 2+ cores |
| RAM | 1 GB | 2 GB |
| Disk | ~500 MB (deps) + 54 MB weights | same |
| GPU | not needed | not needed |

The shape model is linear algebra on a small matrix (636 basis vectors), so it
runs fine on a laptop or the smallest cloud instance. A mesh takes ~10 ms of CPU
here and ~40 ms end to end including HTTP.

The optional photo mode is a different story: see below.

## Photo mode (optional)

`gnm/shape` is purely parametric — it never looks at a photo. Google's second
package, `gnm/prediction`, does: a landmark model (GLR) and a mesh regressor
(GMR) predict GNM parameters from an image.

```bash
pip install -r requirements-photo.txt
pip install --no-deps "google-gnm @ git+https://github.com/google/gnm.git"  # already installed
```

Restart the server; `/api/capabilities` then reports `"photo": true` and the
Photo tab's button becomes active. On first use it downloads about 3.5 GB of
weights (GLR vit_large ≈ 1.6 GB, GMR vit_large ≈ 1.9 GB) into
`~/.cache/gnm/prediction/`.

Realistic requirements for photo mode: **8 GB RAM or more**, ideally a GPU.
The ViT-large mesh regressor is slow on CPU — expect tens of seconds per photo,
and a machine with 2 GB of RAM will not fit the model at all. If the stack is
missing or too small, the app says so in the Photo tab and keeps working in
parameter mode; it never fakes a fit.

## Running it on a server

The app is a normal ASGI service with no database and no per-user state, so any
small VM works.

**Docker (weights baked in, starts offline):**

```bash
docker build -t gnm-studio .
docker run -p 8000:8000 gnm-studio
```

**systemd, on a plain VM:**

```ini
[Unit]
Description=GNM Studio
After=network.target

[Service]
User=gnm
WorkingDirectory=/opt/gnm-studio
Environment=GNM_CACHE_DIR=/opt/gnm-studio/models
ExecStart=/opt/gnm-studio/.venv/bin/uvicorn backend.main:app --host 127.0.0.1 --port 8000
Restart=always

[Install]
WantedBy=multi-user.target
```

Put nginx or Caddy in front for TLS. One worker is enough; each mesh request
costs milliseconds, and the model is loaded once per process. Set
`GNM_CACHE_DIR` so the weights survive restarts, and `GNM_MODEL_FILE` if you
want to point at a specific `.npz` instead of the download cache.

## API

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/api/meta` | model info, dimensions, expression labels, capabilities |
| GET | `/api/capabilities` | whether the optional photo stack is available |
| GET | `/api/topology` | triangle indices (binary, uint32) |
| GET | `/api/components` | per-vertex part id for colouring (binary, uint8) |
| POST | `/api/mesh` | parameters → vertices + normals (binary, float32) |
| POST | `/api/expression/preset` | `{label}` → 383-number expression vector |
| POST | `/api/expression/blend` | `{weights: {label: weight}}` → blended vector |
| POST | `/api/identity/sample` | `{gender, ethnicity, seed}` → 253-number identity |
| POST | `/api/export/glb` | parameters → GLB file |
| POST | `/api/export/obj` | parameters → OBJ file |
| POST | `/api/fit/photo` | multipart image → fitted parameters (501 without the optional stack) |
| GET | `/api/health` | liveness |

`POST /api/mesh` body:

```json
{
  "identity": [253 numbers],
  "expression": [383 numbers],
  "pose": {"head": {"yaw": 0.3, "pitch": 0.0, "roll": 0.0}},
  "translation": [0, 0, 0]
}
```

`pose` is per joint in radians (`neck`, `head`, `left_eye`, `right_eye`);
`rotations` (axis-angle, 4×3) can be sent instead, which is what photo mode
returns. The response is `uint32 vertex_count`, then `float32` positions, then
`float32` normals.

## How it is put together

```
backend/
  main.py          FastAPI routes + static hosting
  gnm_service.py   loads GNM Head, builds meshes, samplers, colours
  eye_paint.py     paints iris + pupil onto the cornea (the iris sits behind it)
  photo.py         optional GLR + GMR photo fitting
frontend/
  index.html       panel + canvas
  app.js           three.js viewer, sliders, presets, exports
  styles.css
  vendor/          three.js r169 + OrbitControls
tools/
  fetch_model.py   pre-download the weights
  smoke_test.py    build three meshes and export a GLB without the web server
```

`python tools/smoke_test.py` is the quickest way to check an install: it loads
the model, builds neutral / smiling / turned meshes, prints timings, and writes
`/tmp/gnm_smoke.glb`.

## Verified, and not

Verified in this build, on Linux, Python 3.12, one CPU core:

- GNM Head v4 loads (0.6 s) and generates meshes (10 ms each).
- Identity sampling, 20 expression presets, expression blending.
- Pose sliders through all four joints.
- GLB and OBJ export with per-part vertex colours (17,821 vertices, 35,324 faces).
- The browser UI: rendering, all tabs, presets, pose sliders, PNG/GLB/OBJ/JSON
  download, driven headlessly and screenshotted.

Not verified here:

- Photo mode. The code follows Google's own `run_gmr_on_image.py` example, and
  the optional stack imports cleanly, but the ViT-large regressor (1.9 GB) does
  not fit in the 2 GB machine this was built on, so the fit itself has never
  run end to end here. Expect the first real run to need patience: 3.5 GB of
  downloads, then a slow first inference.
- Windows and macOS.

## Credit

Model, weights and reference implementation: Google, Apache-2.0.
This app is not affiliated with Google.
