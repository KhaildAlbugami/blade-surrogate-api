"""Example client: call the running API from Python (needs only `requests` and `numpy`).

    python examples/client.py                       # API at http://localhost:8000
    python examples/client.py http://my-server:8000
"""
import io
import sys
from pathlib import Path

import numpy as np
import requests

API = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000"
OUT = Path(__file__).parent / "output"; OUT.mkdir(exist_ok=True)

# 1. What the service offers
print(requests.get(f"{API}/health").json())
blades = requests.get(f"{API}/v1/blades").json()
b = blades[0]
angle, p2 = b["simulated_inlet_angles_deg"][len(b["simulated_inlet_angles_deg"]) // 2], b["simulated_exit_pressure_pa"]
print(f"{len(blades)} example blades; using blade {b['blade_id']} at {angle} deg, {p2 / 1e3:.0f} kPa")

# 2. Summary prediction (performance numbers + warnings + map statistics)
r = requests.post(f"{API}/v1/predict", json={"blade_id": b["blade_id"], "inlet_angle_deg": angle, "exit_pressure_pa": p2, "model": "3d"})
r.raise_for_status(); res = r.json()
print("performance:", {k: round(v, 4) for k, v in res["performance"].items()})
print("max Mach:", round(res["map_summary"]["mach"]["max"], 3), "| warnings:", res["warnings"] or "none", f"| {res['inference_ms']} ms")

# 3. Full maps as a .npz file
r = requests.post(f"{API}/v1/predict/npz", json={"blade_id": b["blade_id"], "inlet_angle_deg": angle, "exit_pressure_pa": p2, "model": "3d"})
maps = np.load(io.BytesIO(r.content))
print("3D Mach map:", maps["mach"].shape, "(height, along the flow, across the passage)")
(OUT / "prediction_3d.npz").write_bytes(r.content)

# 4. Your own blade: save it in the compact .npz layout and upload it (here we reuse an example blade's grid as a template)
g = requests.get(f"{API}/v1/blades/{b['blade_id']}", params={"include_grid": True}).json()
np.savez(OUT / "my_blade.npz", coords_yz=np.array(g["coords_yz"], np.float32), **{k: np.array(v, np.float32) for k, v in g["maps"].items()})
with open(OUT / "my_blade.npz", "rb") as f:
    r = requests.post(f"{API}/v1/predict/upload", files={"file": ("my_blade.npz", f)},
                      data={"inlet_angle_deg": angle, "exit_pressure_pa": p2, "model": "2d"})
print("uploaded blade:", r.json()["inputs"])
