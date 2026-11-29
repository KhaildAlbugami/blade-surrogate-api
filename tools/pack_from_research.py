"""Copy the frozen models and the example blades from the research project into this service.

    python tools/pack_from_research.py "C:/Users/Kaled/Desktop/Air compressor blade"

Run once (already done for this repo). It only re-packs files; nothing is trained here.
  models/unet2d_physics.pt, models/unet3d_slice_physics.pt   network weights (copied unchanged)
  models/scalar_gp.joblib                                     the 5 performance-number models, as plain scikit-learn objects
  models/manifest.json, models/normalization.json, models/MODEL_CARD.md
  data/example_blades.npz + data/example_blades.csv           the 52 test blades (never seen in training) and their 282 simulated conditions
"""
import json
import shutil
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

SRC = Path(sys.argv[1])
DST = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC / "bladenet_pinn"))            # the research code is only needed here, to unpickle the scalar model

(DST / "models").mkdir(exist_ok=True); (DST / "data").mkdir(exist_ok=True)
for f in ["unet2d_physics.pt", "unet3d_slice_physics.pt", "manifest.json", "normalization.json", "MODEL_CARD.md"]:
    shutil.copy2(SRC / "models" / f, DST / "models" / f)

gp = joblib.load(SRC / "models" / "scalar_gp.joblib")      # research class ScalarModel -> list of sklearn GaussianProcessRegressor
man = json.loads((SRC / "models" / "manifest.json").read_text())
joblib.dump({"targets": man["targets"], "models": gp.models}, DST / "models" / "scalar_gp.joblib", compress=3)

t = pd.read_csv(SRC / "features" / "model_table.csv")
test = t[(t.blade_split == "test") & ~t.suspicious.astype(bool)]           # the 282 scored test runs (52 blades)
first = test.groupby("blade").row.first()
mf = np.load(SRC / "features" / "model_fields.npz", mmap_mode="r")
names = [str(n) for n in mf["geom_names"]]
np.savez_compressed(DST / "data" / "example_blades.npz", blade_id=first.index.to_numpy(np.int32),
                    coords_yz=np.asarray(mf["coords_yz"][first.to_numpy()], np.float32),
                    geom=np.asarray(mf["geom"][first.to_numpy()], np.float32), geom_names=np.array(names))
test[["design_id", "blade", "inlet_angle_deg", "outlet_static_pressure_p2", "suspicious", "has_passage_shock"]].to_csv(
    DST / "data" / "example_blades.csv", index=False)
print(f"packed {len(first)} example blades, {len(test)} simulated conditions")
