"""Save reference answers for the tests, made with the research project's own predict.py (run once).

    python tools/make_test_reference.py "C:/Users/Kaled/Desktop/Air compressor blade"

-> tests/reference/run_241_22.json   inputs, performance numbers and Mach statistics from the research code (2D and 3D)
-> tests/reference/run_241_22_cfd.npz  this run's CFD Mach map (mid-height 2D slice and all 32 heights), to check the error
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(sys.argv[1])
DST = Path(__file__).resolve().parents[1] / "tests" / "reference"
DST.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(SRC / "bladenet_pinn"))
from predict import Blade, Surrogate, rel_err  # noqa: E402

RUN = "241_22_computation_1"
t = pd.read_csv(SRC / "features" / "model_table.csv")
row = t[t.design_id == RUN].iloc[0]
S = Surrogate(device="cpu")
blade = Blade.from_dataset(int(row.blade))
mf = np.load(SRC / "features" / "model_fields.npz", mmap_mode="r")
cfd2 = np.asarray(mf["fields"][int(row.row), list(mf["field_names"]).index("mach")], np.float32)
cfd3 = np.asarray(np.load(SRC / "features" / "fields3d.npy", mmap_mode="r")[int(row.row), :, 4], np.float32)
ref = {"run": RUN, "blade": int(row.blade), "inlet_angle_deg": float(row.inlet_angle_deg),
       "exit_pressure_pa": float(row.outlet_static_pressure_p2)}
for model, truth in [("2d", cfd2), ("3d", cfd3)]:
    r = S.predict(blade, ref["inlet_angle_deg"], ref["exit_pressure_pa"], model)
    ref[model] = {"performance": r.performance, "mach_mean": float(r.maps["mach"].mean()), "mach_max": float(r.maps["mach"].max()),
                  "inputs": {k: v for k, v in r.inputs.items() if k != "blade"}, "mach_error_vs_cfd_pct": float(rel_err(r.maps["mach"], truth))}
    print(model, ref[model]["mach_error_vs_cfd_pct"])
(DST / "run_241_22.json").write_text(json.dumps(ref, indent=1))
np.savez_compressed(DST / "run_241_22_cfd.npz", mach_2d=cfd2, mach_3d=cfd3.astype(np.float16))
