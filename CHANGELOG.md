# Changelog

## 1.0.0 (2026-12-02): first release

Service version `1.0.0` (`app/config.py: API_VERSION`, also returned by `/health` and `/v1/info`). Git tag `v1.0.0`.

Models (frozen, in `models/`, details in `models/MODEL_CARD.md`):

| Part | Model | Training run | Test result (52 unseen blades, 282 runs) |
|---|---|---|---|
| 2D maps (mid-height slice) | U-Net + FiLM, 4 physics rules | `phys_all` | Mach map error 4.35% |
| 3D maps (32 heights) | same U-Net with height as an extra input, 4 physics rules | `slice_phys_s0` | Mach map error 4.27% (whole blade) |
| 5 performance numbers | Gaussian process per number | scalar GP | validation R² 0.72–1.00 |

Endpoints: `/health`, `/v1/info`, `/v1/blades`, `/v1/blades/{id}`, `/v1/predict`, `/v1/predict/npz`, `/v1/predict/upload`,
`/v1/predict/batch`. Docker image (CPU; GPU via build arg), docker compose, tests, CI, OpenAPI spec and sample requests/responses.
