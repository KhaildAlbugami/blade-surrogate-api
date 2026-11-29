"""API tests. Reference numbers come from the research project's predict.py (tools/make_test_reference.py).

    pytest -q
"""
import io
import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import app

REF = json.loads((Path(__file__).parent / "reference" / "run_241_22.json").read_text())
CFD = np.load(Path(__file__).parent / "reference" / "run_241_22_cfd.npz")


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def body(model, **kw):
    return {"blade_id": REF["blade"], "inlet_angle_deg": REF["inlet_angle_deg"], "exit_pressure_pa": REF["exit_pressure_pa"], "model": model, **kw}


def rel_err(pred, true):
    """Project error %: size of (prediction - CFD) relative to the CFD, first 10 inlet columns left out."""
    p, t = pred[..., 10:, :].astype(np.float64), true[..., 10:, :].astype(np.float64)
    return 100 * np.sqrt(((p - t) ** 2).sum() / (t ** 2).sum())


def test_health_and_info(client):
    assert client.get("/health").json()["status"] == "ok"
    info = client.get("/v1/info").json()
    assert set(info["fields"]) == {"pressure", "temperature", "density", "velocity", "mach"}
    assert info["models"]["3d"]["map_shape"] == [32, 256, 64]


def test_blades(client):
    blades = client.get("/v1/blades").json()
    assert len(blades) == 52 and REF["blade"] in [b["blade_id"] for b in blades]
    assert client.get("/v1/blades/99999").status_code == 404


@pytest.mark.parametrize("model", ["2d", "3d"])
def test_matches_research_code(client, model):
    r = client.post("/v1/predict", json=body(model)).json()
    ref = REF[model]
    for k, v in ref["performance"].items():
        assert r["performance"][k] == pytest.approx(v, rel=1e-6, abs=1e-9)
    for k, v in ref["inputs"].items():
        assert r["inputs"][k] == pytest.approx(v, rel=1e-6)
    assert r["map_summary"]["mach"]["max"] == pytest.approx(ref["mach_max"], abs=2e-3)       # CPU vs GPU float differences
    assert r["map_summary"]["mach"]["mean"] == pytest.approx(ref["mach_mean"], abs=1e-3)
    assert r["warnings"] == [] and r["maps"] is None


@pytest.mark.parametrize("model,limit", [("2d", 2.6), ("3d", 2.0)])
def test_accuracy_against_cfd(client, model, limit):
    """The full maps from the .npz endpoint are as close to this run's CFD as in the final test (2.47% / 1.82%)."""
    r = client.post("/v1/predict/npz", json=body(model))
    d = np.load(io.BytesIO(r.content))
    truth = CFD["mach_2d"] if model == "2d" else CFD["mach_3d"].astype(np.float32)
    assert d["mach"].shape == truth.shape
    assert rel_err(d["mach"], truth) < limit
    assert json.loads(str(d["units"]))["pressure"] == "Pa"


def test_maps_subset(client):
    r = client.post("/v1/predict", json=body("3d", return_maps=True, fields=["mach"], heights=[16])).json()
    assert list(r["maps"]) == ["mach"] and np.array(r["maps"]["mach"]).shape == (1, 256, 64)
    assert client.post("/v1/predict", json=body("2d", return_maps=True, heights=[3])).status_code == 422


def test_warnings_outside_training(client):
    r = client.post("/v1/predict", json=body("2d", exit_pressure_pa=90_000)).json()
    assert any("outside the training range" in w for w in r["warnings"])


def test_upload_roundtrip(client):
    """A blade sent as a file gives the same answer as the same blade from the library."""
    g = client.get(f"/v1/blades/{REF['blade']}", params={"include_grid": True}).json()
    buf = io.BytesIO()
    np.savez(buf, coords_yz=np.array(g["coords_yz"], np.float32), **{k: np.array(v, np.float32) for k, v in g["maps"].items()})
    r = client.post("/v1/predict/upload", files={"file": ("my_blade.npz", buf.getvalue())},
                    data={"inlet_angle_deg": REF["inlet_angle_deg"], "exit_pressure_pa": REF["exit_pressure_pa"], "model": "2d"}).json()
    assert r["blade"] == "my_blade"
    assert r["performance"]["outlet_flow_angle_deg"] == pytest.approx(REF["2d"]["performance"]["outlet_flow_angle_deg"], abs=1e-3)
    bad = client.post("/v1/predict/upload", files={"file": ("x.npz", b"not a file")}, data={"inlet_angle_deg": 40, "exit_pressure_pa": 140000})
    assert bad.status_code == 422


def test_batch(client):
    items = [{"blade_id": REF["blade"], "inlet_angle_deg": REF["inlet_angle_deg"], "exit_pressure_pa": REF["exit_pressure_pa"]},
             {"blade_id": 99999, "inlet_angle_deg": 40, "exit_pressure_pa": 140000}]
    r = client.post("/v1/predict/batch", json={"items": items, "model": "2d"}).json()
    assert r["results"][0]["performance"] and r["results"][1]["error"]
