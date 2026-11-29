"""Compressor blade airflow surrogate: HTTP API.

Run locally:   uvicorn app.main:app --host 0.0.0.0 --port 8000
Docs:          http://localhost:8000/docs
"""
import logging
import time
from contextlib import asynccontextmanager
from typing import Literal

import numpy as np
import torch
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse, Response

from . import config
from .geometry import BladeError
from .schemas import (BatchRequest, BatchResponse, BatchResult, FieldSummary, PredictRequest, PredictResponse)
from .surrogate import NK, SHAPE_KEYS, UNITS, Blade, BladeLibrary, Result, Surrogate

log = logging.getLogger("blade_api")
STATE = {}


@asynccontextmanager
async def lifespan(app):
    if config.TORCH_THREADS > 0:
        torch.set_num_threads(config.TORCH_THREADS)
    t0 = time.perf_counter()
    STATE["model"] = Surrogate(config.MODELS_DIR, config.DEVICE)
    STATE["blades"] = BladeLibrary(config.DATA_DIR)
    lib = STATE["blades"]                               # warm-up: the first prediction is slow (GPU kernels, memory), do it now
    for m in ("2d", "3d"):
        STATE["model"].predict(lib.get(lib.ids[0]), 40.0, 140_000, m)
    log.info("models loaded on %s in %.1f s", STATE["model"].dev, time.perf_counter() - t0)
    yield
    STATE.clear()


app = FastAPI(
    title="Compressor blade airflow surrogate",
    version=config.API_VERSION,
    description="Predicts the airflow through a transonic compressor blade row in milliseconds instead of hours of CFD. "
                "Flow maps (pressure, temperature, density, speed, Mach) for the mid-height slice (2D) or the whole blade (3D), "
                "plus 5 performance numbers and warnings. Read GET /v1/info and models/MODEL_CARD.md before relying on the numbers.",
    lifespan=lifespan,
)


@app.exception_handler(BladeError)
async def blade_error(request: Request, exc: BladeError):
    return JSONResponse(status_code=422, content={"detail": f"invalid blade: {exc}"})


def _model() -> Surrogate:
    return STATE["model"]


def _blade(blade_id: int) -> Blade:
    try:
        return STATE["blades"].get(blade_id)
    except KeyError:
        raise HTTPException(404, f"blade {blade_id} is not an example blade; see GET /v1/blades, or send your own with /v1/predict/upload") from None


def _response(res: Result, return_maps=False, fields=None, heights=None) -> PredictResponse:
    m = res.maps["mach"]
    summary = {k: FieldSummary(unit=UNITS[k], min=float(v.min()), max=float(v.max()), mean=float(v.mean())) for k, v in res.maps.items()}
    maps = None
    if return_maps:
        names = fields or list(res.maps)
        if heights is not None:
            if res.model != "3d":
                raise HTTPException(422, "'heights' only applies to the 3D model")
            bad = [h for h in heights if not 0 <= h < NK]
            if bad:
                raise HTTPException(422, f"heights must be 0-{NK - 1}, got {bad}")
        maps = {k: np.round(res.maps[k][heights] if heights is not None else res.maps[k], 5).tolist() for k in names}
    return PredictResponse(model=res.model, blade=res.inputs["blade"], inputs={k: v for k, v in res.inputs.items() if k != "blade"},
                           performance=res.performance, warnings=res.warnings, inference_ms=round(res.ms, 2),
                           map_shape=list(m.shape), map_summary=summary, maps=maps)


def _npz(res: Result) -> Response:
    name = res.inputs["blade"].replace(" ", "_")
    return Response(res.to_npz(), media_type="application/octet-stream",
                    headers={"Content-Disposition": f'attachment; filename="{name}_{res.model}.npz"'})


@app.get("/health", tags=["service"])
def health():
    """Liveness/readiness: 200 once the models are loaded."""
    if "model" not in STATE:
        raise HTTPException(503, "models not loaded yet")
    return {"status": "ok", "device": _model().dev, "version": config.API_VERSION}


@app.get("/v1/info", tags=["service"])
def info():
    """What the models take and return, the training ranges, units and tested accuracy."""
    man = _model().man
    return {
        "api_version": config.API_VERSION,
        "device": _model().dev,
        "inputs": {"inlet_angle_deg": "inlet flow angle (deg)", "exit_pressure_pa": "exit static pressure (Pa)",
                   "blade": "a 256 x 64 grid: coords_yz + sdf, wall_mask, normals_y, normals_z (the 7 shape numbers are measured from it)"},
        "model_inputs": man["inputs"],
        "training_ranges": man["input_ranges_train"],
        "fields": {k: UNITS[k] for k in man["fields"]},
        "performance_numbers": man["targets"],
        "models": {
            "2d": {"map_shape": [256, 64], "test_mach_error_pct": man["model_2d"]["test_mach_error_pct"], "run": man["model_2d"]["run"]},
            "3d": {"map_shape": [NK, 256, 64], "test_mach_error_pct": man["model_3d"].get("test_mach_error_pct"), "run": man["model_3d"]["run"]},
            "performance": {"kind": man["scalar_model"]["kind"], "validation_r2": man["scalar_model"]["validation_r2"]},
        },
        "notes": ["Errors are relative to the CFD on 52 blades never seen in training (282 runs).",
                  "First 10 grid columns at the inlet are a boundary artifact of the data; ignore them.",
                  "Read the warnings in every response."],
    }


@app.get("/v1/blades", tags=["blades"])
def list_blades():
    """The example blades (52 test blades the models never saw), with their shape numbers and simulated conditions."""
    lib = STATE["blades"]
    out = []
    for b in lib.ids:
        r = lib.runs[lib.runs.blade == b]
        out.append({"blade_id": b, "shape": {k: round(lib.get(b).shape[k], 5) for k in SHAPE_KEYS},
                    "simulated_inlet_angles_deg": sorted(round(a, 2) for a in r.inlet_angle_deg),
                    "simulated_exit_pressure_pa": float(r.outlet_static_pressure_p2.iloc[0])})
    return out


@app.get("/v1/blades/{blade_id}", tags=["blades"])
def get_blade(blade_id: int, include_grid: bool = False):
    """One example blade: shape numbers, simulated conditions, and (optionally) its grid and maps as a template for your own."""
    b = _blade(blade_id)
    out = {"blade_id": blade_id, "shape": b.shape,
           "simulated_inlet_angles_deg": sorted(round(a, 2) for a in b.known_runs.inlet_angle_deg),
           "simulated_exit_pressure_pa": float(b.known_runs.outlet_static_pressure_p2.iloc[0])}
    if include_grid:
        out["coords_yz"] = b.coords_yz.tolist()                       # full precision: the shape numbers are measured from it
        out["maps"] = {k: v.tolist() for k, v in b.maps.items()}
    return out


@app.post("/v1/predict", response_model=PredictResponse, tags=["predict"])
def predict(req: PredictRequest):
    """Predict for an example blade. Returns performance numbers, warnings and map statistics (maps only if return_maps)."""
    res = _model().predict(_blade(req.blade_id), req.inlet_angle_deg, req.exit_pressure_pa, req.model)
    return _response(res, req.return_maps, req.fields, req.heights)


@app.post("/v1/predict/npz", tags=["predict"], response_class=Response,
          responses={200: {"content": {"application/octet-stream": {}}, "description": "compressed .npz with every map in SI units"}})
def predict_npz(req: PredictRequest):
    """Same as /v1/predict but returns the full maps as a compressed NumPy .npz file (np.load(...)['mach'])."""
    return _npz(_model().predict(_blade(req.blade_id), req.inlet_angle_deg, req.exit_pressure_pa, req.model))


@app.post("/v1/predict/upload", tags=["predict"],
          responses={200: {"description": "JSON summary (output=json) or a .npz file (output=npz)"}})
async def predict_upload(file: UploadFile = File(..., description="Blade .npz: coords_yz (2,256,64) + sdf, wall_mask, normals_y, "
                                                                 "normals_z (256,64), or a BladeNet dataset sample"),
                         inlet_angle_deg: float = Form(..., gt=-90, lt=90), exit_pressure_pa: float = Form(..., gt=0),
                         model: Literal["2d", "3d"] = Form("3d"), output: Literal["json", "npz"] = Form("json")):
    """Predict for your own blade, sent as a .npz file in the dataset's grid format."""
    data = await file.read()
    if len(data) > config.MAX_UPLOAD_MB * 1e6:
        raise HTTPException(413, f"file larger than {config.MAX_UPLOAD_MB:g} MB")
    blade = Blade.from_npz_bytes(data, (file.filename or "uploaded blade").rsplit(".", 1)[0])
    res = _model().predict(blade, inlet_angle_deg, exit_pressure_pa, model)
    return _npz(res) if output == "npz" else _response(res)


@app.post("/v1/predict/batch", response_model=BatchResponse, tags=["predict"])
def predict_batch(req: BatchRequest):
    """Many example-blade cases in one call (screening): performance numbers, max Mach and warnings for each, no maps."""
    if len(req.items) > config.MAX_BATCH:
        raise HTTPException(413, f"at most {config.MAX_BATCH} items per batch")
    t0, out = time.perf_counter(), []
    for it in req.items:
        try:
            res = _model().predict(_blade(it.blade_id), it.inlet_angle_deg, it.exit_pressure_pa, req.model)
            out.append(BatchResult(blade_id=it.blade_id, performance=res.performance, mach_max=float(res.maps["mach"].max()),
                                   warnings=res.warnings))
        except HTTPException as e:
            out.append(BatchResult(blade_id=it.blade_id, error=e.detail))
    return BatchResponse(model=req.model, results=out, total_ms=round(1000 * (time.perf_counter() - t0), 1))
