# Compressor blade airflow surrogate API

An HTTP API for the trained AI models that predict the airflow through a transonic compressor blade row. A CFD simulation takes
minutes to hours; this API answers in milliseconds.

For each blade and operating point it returns:

- **Flow maps**: pressure, temperature, density, air speed and Mach number.
  - `2d` model: the mid-height slice of the blade passage, 256 × 64 points (about 5 ms on a GPU, about 40 ms on a CPU).
  - `3d` model: the whole blade, 32 heights from the bottom wall to the top wall, 32 × 256 × 64 points (about 40–70 ms on a GPU, about 1.1 s on a CPU).
- **5 performance numbers**: pressure loss, exit flow angle, exit Mach number, shock position and shock strength.
- **Warnings** when a prediction should be treated with care, for example inputs outside the training range or a rare shock pattern.

The models are frozen; nothing is trained here. Read [`models/MODEL_CARD.md`](models/MODEL_CARD.md) before relying on the numbers.

**Release:** service version 1.0.0, git tag `v1.0.0` (see [`CHANGELOG.md`](CHANGELOG.md)).
**API reference:** [`docs/API.md`](docs/API.md) (fields, units, errors, limitations), [`docs/openapi.json`](docs/openapi.json),
real sample requests and responses in [`examples/requests`](examples/requests) / [`examples/responses`](examples/responses).

## Quick start

### With Docker (recommended)

```bash
docker compose up --build
```

Open http://localhost:8000/docs for interactive documentation: every endpoint can be tried from the browser.

With an NVIDIA GPU (needs the NVIDIA Container Toolkit):

```bash
docker compose --profile gpu up --build api-gpu
```

### Without Docker (Python 3.12)

```bash
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu    # or /whl/cu126 for an NVIDIA GPU
pip install -r requirements-dev.txt
uvicorn app.main:app --port 8000
```

### First call

```bash
curl -X POST http://localhost:8000/v1/predict -H "Content-Type: application/json" \
  -d '{"blade_id": 241, "inlet_angle_deg": 43.5, "exit_pressure_pa": 144815, "model": "3d"}'
```

A full Python example, including uploading your own blade, is in [`examples/client.py`](examples/client.py).

## Endpoints

| Method | Path | What it does |
|---|---|---|
| GET | `/health` | 200 once the models are loaded (used by the Docker health check) |
| GET | `/v1/info` | Inputs, training ranges, units, tested accuracy |
| GET | `/v1/blades` | The 52 example blades: shape numbers and the conditions they were simulated at |
| GET | `/v1/blades/{id}?include_grid=true` | One example blade; with `include_grid`, its grid and maps (a template for your own blade) |
| POST | `/v1/predict` | Predict for an example blade. JSON: performance, warnings, map statistics; maps only if `return_maps` |
| POST | `/v1/predict/npz` | Same request, returns every map as a compressed NumPy `.npz` file |
| POST | `/v1/predict/upload` | Predict for **your own blade**, sent as a `.npz` file (`output=json` or `npz`) |
| POST | `/v1/predict/batch` | Up to 64 example-blade cases in one call (screening): performance numbers, max Mach and warnings |

### Request fields

| Field | Meaning |
|---|---|
| `blade_id` | Example blade id from `/v1/blades` |
| `inlet_angle_deg` | Inlet flow angle, degrees (training range 15.2–68.8) |
| `exit_pressure_pa` | Exit static pressure, Pa (training range 116,783–151,024) |
| `model` | `2d` or `3d` (default `3d`) |
| `return_maps`, `fields`, `heights` | Optional: include maps in the JSON, choose which fields, and for 3D which height layers (0–31) |

### Sending your own blade

The models read a blade as a 256 × 64 grid, the same format as the BladeNet dataset. Upload a `.npz` file in one of these layouts:

1. **Compact:** `coords_yz` (2, 256, 64), meaning the grid's y (across) and z (along the flow) coordinates, plus four maps of
   shape (256, 64): `sdf` (distance to the blade), `wall_mask` (1 on the blade surface: grid lines 31 and 32 along the blade),
   `normals_y` and `normals_z` (surface direction).
2. **A BladeNet dataset sample** (`coordinates` + the same four maps over 32 heights); the mid-height slice is used.

The 7 shape numbers (stagger, thickness and its position, camber and its position, pitch, solidity) are measured from the grid
and returned in `inputs`. `GET /v1/blades/{id}?include_grid=true` gives a complete example of the format.

### Outputs and units

Pressure in Pa, temperature in K, density in kg/m³, speed in m/s, Mach number without a unit. Map axes: 2D = (along the flow,
across the passage); 3D = (height from bottom to top wall, along the flow, across the passage). The first 10 columns along the
flow are a boundary artifact of the training data; ignore them.

## How accurate is it?

Tested once on 52 blades the models never saw in training (282 CFD runs). Error = size of (prediction − CFD) relative to the CFD.

| | Mach map error | Notes |
|---|---|---|
| 2D model | 4.35% | median run 2.6%; 72% of runs below 5% |
| 3D model | 4.27% (whole blade) | median run 2.5%; 76% of runs below 5%; same accuracy near the walls (4.2%) |
| Performance numbers | R² 0.97 pressure loss, 1.00 exit angle, 0.95 exit Mach, 0.77 shock position, 0.72 shock strength | validation set |

**Known weak spots:** runs where the shock sits far behind the blade (errors about 3× higher) and cases where the shock flips
between its two usual positions. Inputs outside the training ranges are extrapolation. The API reports these in `warnings`.

## Configuration

| Environment variable | Default | Meaning |
|---|---|---|
| `DEVICE` | `auto` | `cpu`, `cuda` or `auto` (GPU if available) |
| `TORCH_THREADS` | PyTorch default | CPU threads for inference |
| `MODELS_DIR`, `DATA_DIR` | `./models`, `./data` | Where the model files and example blades are |
| `MAX_UPLOAD_MB` | `20` | Largest accepted blade file |
| `MAX_BATCH` | `64` | Largest batch |

One process holds all models (about 0.55 GB of memory in the CPU container, about 1.3 GB with a GPU). To serve more requests, run more containers behind a load balancer
rather than more workers in one container. Predictions inside one process run one at a time.

## Deployment

| | |
|---|---|
| Image | `docker build -t blade-surrogate-api .` (CPU), or the published `ghcr.io/khaildalbugami/blade-surrogate-api:v1.0.0` |
| Container port | `8000` (HTTP) |
| Health / readiness | `GET /health` returns 200 once the models are loaded (allow about 60 s at start) |
| Configuration | environment variables only, all optional; template in [`.env.example`](.env.example). No secrets, keys or database |
| Resources | CPU: about 0.6 GB RAM, 1–4 cores; GPU image: about 1.3 GB GPU memory. Image size about 2.3 GB (CPU) |
| State | none: models and example blades are inside the image; nothing is written to disk |
| Scaling | one uvicorn process per container; add replicas for more throughput |

```bash
docker run -d -p 8000:8000 --env-file .env ghcr.io/khaildalbugami/blade-surrogate-api:v1.0.0
```

## Tests

```bash
pytest -q
```

The tests check that the API gives the same answers as the research code, and that run 241_22 (a test blade) is as close to
its CFD as in the final test (2.47% for 2D, 1.82% for 3D). GitHub Actions runs them and builds the Docker image on every push.

## Project layout

```
app/            FastAPI service: main.py (endpoints), surrogate.py (prediction), network.py (U-Net), geometry.py (shape numbers)
models/         frozen model files + manifest, normalization and model card
data/           52 example blades (test set) and the conditions they were simulated at
tests/          API tests + reference answers from the research code
tools/          scripts that packed the models and test references from the research project (not needed to run the API)
examples/       Python client example + sample requests and real responses
docs/           API reference and OpenAPI spec
```

## About the models

- **Flow maps:** U-Net with FiLM conditioning (about 8 M parameters each), trained with 4 physics rules (gas law, speed of
  sound, no slip at the walls, smooth gradients). The 3D model is the same network given the height as an extra input.
- **Performance numbers:** one Gaussian process per number, on the same 10 inputs.
- Trained on the BladeNet dataset (Blade3DNO study, https://huggingface.co/datasets/lrwei/bladenet, CC BY 4.0):
  1,828 steady RANS simulations of 359 blades.
