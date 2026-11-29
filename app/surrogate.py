"""Blade + Surrogate: load the frozen models once, predict flow maps and performance numbers, and say when to be careful.

Same maths as the research project's bladenet_pinn/predict.py (tests/test_api.py checks the results match it).
"""
import io
import json
import threading
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from .geometry import BladeError, measure
from .network import UNet

GRID = (256, 64)                     # grid points along the flow x across the passage
NK = 32                              # heights in the 3D model, bottom wall (0) -> top wall (31)
GEOM_MAPS = ["sdf", "wall_mask", "normals_y", "normals_z"]
SHAPE_KEYS = ["stagger_deg", "max_thickness", "max_thickness_pos", "max_camber", "max_camber_pos", "pitch", "solidity"]
UNITS = {"pressure": "Pa", "temperature": "K", "density": "kg/m3", "velocity": "m/s", "mach": "-"}


class Blade:
    """A blade as the models see it: its grid (y, z coordinates) and geometry maps on the 256 x 64 slice.
    The blade has the same shape at every height, so one slice describes it for both models."""

    def __init__(self, coords_yz, maps, name="uploaded blade", known_runs=None):
        self.coords_yz = np.asarray(coords_yz, np.float32)
        if self.coords_yz.shape != (2, *GRID):
            raise BladeError(f"coords_yz must have shape (2, 256, 64), got {self.coords_yz.shape}")
        self.maps = {}
        for k in GEOM_MAPS:
            if k not in maps:
                raise BladeError(f"missing blade map '{k}' (need {', '.join(GEOM_MAPS)})")
            self.maps[k] = np.asarray(maps[k], np.float32)
            if self.maps[k].shape != GRID:
                raise BladeError(f"map '{k}' must have shape (256, 64), got {self.maps[k].shape}")
        if not all(np.isfinite(a).all() for a in [self.coords_yz, *self.maps.values()]):
            raise BladeError("the blade grid or maps contain NaN or infinite values")
        self.name = name
        self.known_runs = known_runs                      # simulated conditions of this blade (None for a new blade)
        self.shape = measure(self.coords_yz, self.maps["wall_mask"])

    @classmethod
    def from_npz_bytes(cls, data, name="uploaded blade"):
        """Two accepted .npz layouts:
        1. compact: coords_yz (2, 256, 64) + sdf, wall_mask, normals_y, normals_z (each 256, 64)
        2. a BladeNet dataset sample: coordinates (256, 64, 32, 3) + the four maps as (256, 64, 32); the mid-height slice is used."""
        try:
            d = np.load(io.BytesIO(data), allow_pickle=False)
        except Exception as e:
            raise BladeError(f"not a readable .npz file ({e})") from None
        with d:
            if "coords_yz" in d.files:
                return cls(d["coords_yz"], {k: d[k] for k in GEOM_MAPS if k in d.files}, name)
            if "coordinates" in d.files:
                coords = np.moveaxis(d["coordinates"][:, :, 16, 1:], -1, 0)
                return cls(coords, {k: d[k][:, :, 16] for k in GEOM_MAPS if k in d.files}, name)
        raise BladeError("the .npz needs either 'coords_yz' + the four maps, or a dataset sample with 'coordinates'")


class BladeLibrary:
    """The example blades shipped with the service: the 52 test blades the models never saw in training."""

    def __init__(self, data_dir):
        d = np.load(Path(data_dir) / "example_blades.npz", allow_pickle=False)
        self.ids = [int(b) for b in d["blade_id"]]
        self._coords, self._geom, self._names = d["coords_yz"], d["geom"], [str(n) for n in d["geom_names"]]
        self.runs = pd.read_csv(Path(data_dir) / "example_blades.csv")
        self._cache = {}

    def get(self, blade_id):
        if blade_id not in self.ids:
            raise KeyError(blade_id)
        if blade_id not in self._cache:
            i = self.ids.index(blade_id)
            maps = {k: self._geom[i, self._names.index(k)] for k in GEOM_MAPS}
            self._cache[blade_id] = Blade(self._coords[i], maps, f"blade {blade_id}", self.runs[self.runs.blade == blade_id])
        return self._cache[blade_id]


class Result:
    def __init__(self, model, maps, performance, warnings, inputs, ms):
        self.model, self.maps, self.performance, self.warnings, self.inputs, self.ms = model, maps, performance, warnings, inputs, ms

    def to_npz(self):
        buf = io.BytesIO()
        np.savez_compressed(buf, **self.maps, **{f"perf_{k}": np.float64(v) for k, v in self.performance.items()},
                            inputs=json.dumps(self.inputs), warnings=json.dumps(self.warnings), model=self.model,
                            units=json.dumps(UNITS))
        return buf.getvalue()


class Surrogate:
    def __init__(self, models_dir, device="auto"):
        models_dir = Path(models_dir)
        self.dev = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        self.man = json.loads((models_dir / "manifest.json").read_text())
        self.norm = json.loads((models_dir / "normalization.json").read_text())
        self.fields = self.man["fields"]
        self.net2d = self._load(UNet(cin=6, ncond=10, width=self.man["model_2d"]["width"]), models_dir / self.man["model_2d"]["file"])
        self.net3d = self._load(UNet(cin=6, ncond=11, width=self.man["model_3d"]["width"]), models_dir / self.man["model_3d"]["file"])
        gp = joblib.load(models_dir / self.man["scalar_model"]["file"])
        self.targets, self.gp = gp["targets"], gp["models"]
        self._lock = threading.Lock()                    # one prediction at a time on the shared networks

    def _load(self, net, path):
        net.load_state_dict(torch.load(path, map_location=self.dev, weights_only=True))
        return net.to(self.dev).eval()

    def _inputs(self, blade, inlet_angle_deg, exit_pressure_pa):
        s = blade.shape
        x = {"inlet_angle_deg": float(inlet_angle_deg), "outlet_static_pressure_p2": float(exit_pressure_pa),
             "incidence_deg": float(inlet_angle_deg) - s["blade_inlet_angle_deg"], **{k: s[k] for k in SHAPE_KEYS}}
        st = self.norm["table"]
        cond = np.array([(x[c] - st[c]["mean"]) / st[c]["std"] for c in self.man["inputs"]], np.float32)
        g, c = self.norm["geom"], self.norm["coords"]
        maps = [blade.maps[k] if k not in g else (blade.maps[k] - g[k]["mean"]) / g[k]["std"] for k in GEOM_MAPS]
        maps += [(blade.coords_yz[0] - c["y"]["mean"]) / c["y"]["std"], (blade.coords_yz[1] - c["z"]["mean"]) / c["z"]["std"]]
        return x, torch.from_numpy(np.stack(maps).astype(np.float32))[None], torch.from_numpy(cond)[None]

    def warnings(self, blade, x, perf):
        w = []
        for k, (lo, hi) in self.man["input_ranges_train"].items():
            if not (lo <= x[k] <= hi):
                w.append(f"{k} = {x[k]:.4g} is outside the training range [{lo:.4g}, {hi:.4g}]: this is extrapolation; expect larger errors.")
        if blade.known_runs is not None and len(blade.known_runs):
            p_sim = blade.known_runs.outlet_static_pressure_p2.unique()
            if np.min(np.abs(p_sim - x["outlet_static_pressure_p2"])) > 1000:
                w.append(f"{blade.name} was only simulated at {', '.join(f'{p / 1e3:.0f}' for p in p_sim)} kPa exit pressure; "
                         "other exit pressures were never tested for this blade.")
            a_sim = blade.known_runs.inlet_angle_deg.to_numpy()
            if not (a_sim.min() - 0.5 <= x["inlet_angle_deg"] <= a_sim.max() + 0.5):
                w.append(f"{blade.name} was simulated at inlet angles {a_sim.min():.1f}-{a_sim.max():.1f} deg; this angle is outside them.")
        if perf["shock_position"] > self.man["far_shock_limit"]:
            w.append("The shock may sit far behind the blade: a rare pattern (4% of training runs) where errors are about 3x higher (~13% Mach).")
        if 0.85 < perf["shock_position"] < 1.15:
            w.append("The shock sits near the blade's back edge: in about 9% of such cases the model places it in the wrong one of its two usual positions.")
        return w

    def performance(self, cond):
        X = cond.cpu().numpy().astype(np.float64)
        return {k: float(m.predict(X)[0]) for k, m in zip(self.targets, self.gp)}

    @torch.no_grad()
    def predict(self, blade, inlet_angle_deg, exit_pressure_pa, model="3d"):
        x, maps, cond = self._inputs(blade, inlet_angle_deg, exit_pressure_pa)
        with self._lock:
            t0 = time.perf_counter()
            maps, cond = maps.to(self.dev), cond.to(self.dev)
            if model == "2d":
                out = self.net2d(maps, cond)[0].float().cpu().numpy()                              # (5, 256, 64) scaled
                fs = self.norm["fields"]
                real = {n: out[k] * fs[n]["std"] + fs[n]["mean"] for k, n in enumerate(self.fields)}
            elif model == "3d":
                h = torch.linspace(-1, 1, NK, device=self.dev)[:, None]                            # height of each slice
                out = self.net3d(maps.expand(NK, -1, -1, -1), torch.cat([cond.expand(NK, -1), h], 1)).float().cpu().numpy()
                mean, std = self.man["model_3d"]["norm_mean"], self.man["model_3d"]["norm_std"]
                real = {n: out[:, k] * std[k] + mean[k] for k, n in enumerate(self.fields)}
                real["pressure"] = real["pressure"] * 1e3                                           # kPa -> Pa
            else:
                raise ValueError("model must be '2d' or '3d'")
            if self.dev == "cuda":
                torch.cuda.synchronize()
            ms = 1000 * (time.perf_counter() - t0)
        real["mach"] = np.maximum(real["mach"], 0); real["velocity"] = np.maximum(real["velocity"], 0)   # no negative speeds
        perf = self.performance(cond)
        return Result(model, {k: v.astype(np.float32) for k, v in real.items()}, perf, self.warnings(blade, x, perf),
                      {**x, "blade": blade.name}, ms)
