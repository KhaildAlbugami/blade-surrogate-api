"""Write sample requests and the responses the service really returns, plus the OpenAPI spec.

    python tools/make_examples.py

-> examples/requests/*.json, examples/responses/*.json   one pair per endpoint (responses are real outputs, CPU)
-> docs/openapi.json                                       machine-readable API description (same as GET /openapi.json)
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import os  # noqa: E402

os.environ.setdefault("DEVICE", "cpu")                     # examples made on CPU so anyone can reproduce them
from fastapi.testclient import TestClient  # noqa: E402

from app.main import app  # noqa: E402

REQ, RES = ROOT / "examples" / "requests", ROOT / "examples" / "responses"
REQ.mkdir(parents=True, exist_ok=True); RES.mkdir(parents=True, exist_ok=True)
(ROOT / "docs").mkdir(exist_ok=True)
RUN = {"blade_id": 241, "inlet_angle_deg": 43.5, "exit_pressure_pa": 144815}   # test run 241_22 (CFD exists, never seen in training)


def save(name, body, resp):
    if body is not None:
        (REQ / f"{name}.json").write_text(json.dumps(body, indent=2) + "\n")
    out = resp.json()
    out.pop("inference_ms", None)                          # timing changes every call
    (RES / f"{name}.json").write_text(json.dumps(out, indent=2) + "\n")
    print(name, resp.status_code)


with TestClient(app) as c:
    save("health", None, c.get("/health"))
    save("info", None, c.get("/v1/info"))
    blades = c.get("/v1/blades").json()
    (RES / "blades.json").write_text(json.dumps(blades[:3], indent=2) + "\n")   # first 3 of 52, to keep it short
    save("predict_2d", {**RUN, "model": "2d"}, c.post("/v1/predict", json={**RUN, "model": "2d"}))
    save("predict_3d", {**RUN, "model": "3d"}, c.post("/v1/predict", json={**RUN, "model": "3d"}))
    save("predict_outside_range", {**RUN, "model": "2d", "exit_pressure_pa": 100000},
         c.post("/v1/predict", json={**RUN, "model": "2d", "exit_pressure_pa": 100000}))
    batch = {"model": "2d", "items": [RUN, {**RUN, "inlet_angle_deg": 45.5}, {"blade_id": 99999, "inlet_angle_deg": 40, "exit_pressure_pa": 140000}]}
    save("predict_batch", batch, c.post("/v1/predict/batch", json=batch))
    save("error_unknown_blade", {**RUN, "blade_id": 99999}, c.post("/v1/predict", json={**RUN, "blade_id": 99999}))
    save("error_validation", {**RUN, "exit_pressure_pa": -5}, c.post("/v1/predict", json={**RUN, "exit_pressure_pa": -5}))
    (ROOT / "docs" / "openapi.json").write_text(json.dumps(app.openapi(), indent=2) + "\n")
print("done")
