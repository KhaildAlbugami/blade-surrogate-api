# API reference

Service version **1.0.0**. Base URL in the examples: `http://localhost:8000`.
Machine-readable spec: [`openapi.json`](openapi.json) (also served live at `GET /openapi.json`, interactive at `/docs`).
Real request/response pairs: [`examples/requests/`](../examples/requests) and [`examples/responses/`](../examples/responses)
(made by `python tools/make_examples.py`, CPU; only `inference_ms` is removed because it changes every call).

No authentication is built in; put the service behind your gateway if it needs one. All bodies are JSON unless stated.

## What the model needs (preprocessing)

- **One operating point per call, not a time series.** There is no data window, history or sequence: each request is
  one blade + one inlet flow angle + one exit pressure, and the answer is a steady flow (the CFD it learned from is steady RANS).
- **The blade** is either an example blade id (`GET /v1/blades`, 52 test blades the models never saw) or your own blade
  uploaded as a 256 × 64 grid (see *Upload format*). The 7 shape numbers are measured from the grid by the service.
- **All scaling is done inside the service** (training-set normalization in `models/normalization.json`). Send raw values in
  the units below.
- The incidence angle is computed by the service from the inlet angle and the blade's inlet metal angle.

## Inputs and units

| Field | Type | Unit | Allowed | Training range (outside = extrapolation, a warning is returned) |
|---|---|---|---|---|
| `blade_id` | int | – | an id from `/v1/blades` | – |
| `inlet_angle_deg` | float | degrees | −90 < x < 90 | 15.2 – 68.8 |
| `exit_pressure_pa` | float | Pa (static) | > 0 | 116,783 – 151,024 |
| `model` | `"2d"` \| `"3d"` | – | default `"3d"` | – |
| `return_maps` | bool | – | default `false` | – |
| `fields` | list | – | subset of `pressure, temperature, density, velocity, mach` | – |
| `heights` | list[int] | layer index | 0 – 31, 3D only | – |

## Outputs and units

| Output | Unit | Notes |
|---|---|---|
| `pressure` map | Pa | static pressure |
| `temperature` map | K | static temperature |
| `density` map | kg/m³ | |
| `velocity` map | m/s | speed (magnitude only; the data has no flow direction) |
| `mach` map | – | |
| `performance.pressure_loss` | – (fraction) | total-pressure loss coefficient |
| `performance.outlet_flow_angle_deg` | degrees | |
| `performance.outlet_mach_number` | – | |
| `performance.shock_position` | – (fraction of chord) | |
| `performance.shock_strength` | – (pressure ratio across the shock) | |

Map shapes: 2D = `[256, 64]` = (along the flow, across the passage), mid-height slice.
3D = `[32, 256, 64]` = (height from bottom wall to top wall, along the flow, across the passage). Layers 0 and 31 are the walls
(speed 0). **The first 10 columns along the flow (index 0–9) are a boundary artifact of the training data: ignore them.**

## Endpoints

### `GET /health`
200 `{"status": "ok", "device": "cpu", "version": "1.0.0"}` once the models are loaded and warmed up; 503 before that.
Use it for liveness and readiness probes (start-up takes about 10–30 s).

### `GET /v1/info`
Inputs, training ranges, units, model runs and tested accuracy. Example: `examples/responses/info.json`.

### `GET /v1/blades`
List of the 52 example blades: `blade_id`, `shape` (7 numbers), `simulated_inlet_angles_deg`, `simulated_exit_pressure_pa`.
Example (first 3): `examples/responses/blades.json`.

### `GET /v1/blades/{blade_id}?include_grid=false`
One blade. With `include_grid=true` also `coords_yz` (2 × 256 × 64) and the four geometry maps: a ready template for the upload format.
404 if the id is unknown.

### `POST /v1/predict`
Request (`examples/requests/predict_3d.json`):
```json
{"blade_id": 241, "inlet_angle_deg": 43.5, "exit_pressure_pa": 144815, "model": "3d"}
```
Response (`examples/responses/predict_3d.json`, shortened):
```json
{
  "model": "3d",
  "blade": "blade 241",
  "inputs": {"inlet_angle_deg": 43.5, "outlet_static_pressure_p2": 144815.0, "incidence_deg": -1.0, "stagger_deg": 41.05, "...": "..."},
  "performance": {"pressure_loss": 0.0282, "outlet_flow_angle_deg": 41.42, "outlet_mach_number": 0.727, "shock_position": 0.695, "shock_strength": 1.85},
  "warnings": [],
  "inference_ms": 45.0,
  "map_shape": [32, 256, 64],
  "map_summary": {"mach": {"unit": "-", "min": 0.0, "max": 1.444, "mean": 0.902}, "...": "..."},
  "maps": null
}
```
`maps` is filled only when `return_maps` is true (a 3D map with all fields is large: prefer `/v1/predict/npz`).

### `POST /v1/predict/npz`
Same request; returns `application/octet-stream`, a compressed NumPy `.npz` with one array per field (SI units):
`np.load(io.BytesIO(r.content))["mach"]`.

### `POST /v1/predict/upload` (multipart/form-data)
Your own blade. Form fields: `file` (the `.npz`), `inlet_angle_deg`, `exit_pressure_pa`, `model` (`2d`/`3d`, default `3d`),
`output` (`json` default, or `npz`). Max file size `MAX_UPLOAD_MB` (default 20 MB).

**Upload format** (one of):
1. Compact: `coords_yz` float (2, 256, 64) = grid y (across) and z (along the flow) coordinates in the dataset's units, plus
   `sdf`, `wall_mask`, `normals_y`, `normals_z`, each (256, 64). `wall_mask` is 1 on the blade surface (grid lines j = 31 and 32).
2. A BladeNet dataset sample (`coordinates` + the same four maps over 32 heights); the mid-height slice is used.

Invalid grids (wrong shape, NaN, no blade surface found) return 422 `{"detail": "invalid blade: ..."}`.
`examples/client.py` shows a full upload.

### `POST /v1/predict/batch`
Up to `MAX_BATCH` (64) example-blade cases in one call, no maps. One bad item does not fail the batch: it gets `error` set.
Request/response: `examples/requests/predict_batch.json`, `examples/responses/predict_batch.json`.

## Errors

| Status | When | Body |
|---|---|---|
| 404 | unknown `blade_id` | `{"detail": "blade 99999 is not an example blade; ..."}` |
| 413 | upload too large, or batch too long | `{"detail": "..."}` |
| 422 | invalid field value (FastAPI validation) or invalid blade grid | see `examples/responses/error_validation.json` |
| 503 | `/health` before the models are loaded | `{"detail": "models not loaded yet"}` |

## Warnings (always read them)

Returned in `warnings` with status 200. They are produced when:
- an input is outside the training range (extrapolation; example: `examples/responses/predict_outside_range.json`);
- an example blade is asked at an exit pressure, or an inlet angle, it was never simulated at;
- the predicted shock may sit far behind the blade (rare pattern, errors about 3× higher);
- the predicted shock sits near the blade's back edge (the model sometimes picks the wrong one of its two usual positions).

## Known limitations

- Accuracy (test set, 52 unseen blades, 282 runs): Mach map error 4.35% (2D) and 4.27% (3D whole blade); median run about 2.5%.
- Runs where the shock sits far behind the blade: errors about 3× higher (about 13–14%).
- Shock "flips" between its two usual positions: about 9% of test runs place the shock in the wrong spot.
- Only one exit pressure was simulated per blade, so pressure sweeps on one blade are less certain.
- Extrapolation outside the training ranges is not reliable.
- Speed maps are magnitude only (no flow direction). Performance numbers come from a separate Gaussian-process model
  (validation R²: loss 0.97, exit angle 1.00, exit Mach 0.95, shock position 0.77, shock strength 0.72).
- Steady flow only; one blade row (cascade passage); blades are prismatic (same section at every height).
- Predictions inside one process run one at a time (thread lock); scale with more containers.

Full details: [`models/MODEL_CARD.md`](../models/MODEL_CARD.md).
