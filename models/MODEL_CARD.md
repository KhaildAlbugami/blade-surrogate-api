# Model card: compressor blade airflow surrogate

Fast AI models that predict the airflow through a transonic compressor blade row in milliseconds, instead of running a CFD simulation that takes hours.

## What it does

Given a **blade** and its **operating conditions**, the models return:

- **Flow maps** of pressure, temperature, density, air speed and Mach number:
  - **2D model:** the mid-height slice of the blade passage (256 × 64 points).
  - **3D model:** the whole blade, from the bottom wall to the top wall (32 heights × 256 × 64 points).
- **Five performance numbers:** pressure loss (energy the blade wastes), exit flow angle, exit Mach number, shock position and shock strength.
- **Warnings** when a prediction should be treated with care (see "Built-in warnings").

## Intended use

- **Screening blade designs quickly:** compare many designs and operating points, then send the most promising ones to full CFD.
- **Use the 2D model for fast first screening** of many designs. It ranks designs almost as well as the 3D model and is about 10× faster (about 5 ms vs 50–70 ms per design).
- **Use the 3D model when the flow near the end walls matters,** or for whole-blade numbers. This is where much of the energy loss happens, and the 2D model cannot see it.

**Not intended for:** final design sign-off without CFD, blade shapes very different from the training set, conditions outside the training ranges, or real-machine effects that the CFD itself does not include.

## Inputs

| Input | Meaning | Training range |
|---|---|---|
| Inlet flow angle | Direction the air arrives from | 15–69° |
| Exit pressure | How hard the air is pushed back at the outlet | 117–152 kPa |
| The blade | Its grid in the dataset's format (256 × 64 points with blade distance, surface and direction maps) | 359 blade shapes |

From the blade grid, the tool measures the 7 shape numbers itself: tilt, thickness and where it is thickest, curvature and where it peaks, spacing to the next blade, and crowding. It also measures the incidence (how far the incoming air is off the blade's nose direction). The incoming air speed and temperature are the same as in every training run (Mach 1.3, 288 K).

**A brand-new blade needs its grid first.** The networks read the blade as a grid in the dataset's format. A new shape must be meshed that way before the models can use it. That meshing step is not part of this tool.

## The models, and why each was chosen

| Part | What it is | Why |
|---|---|---|
| **2D model** | U-Net neural network trained with 4 physics rules | Picture-in, picture-out on a regular grid is what U-Nets do best, and it keeps sharp shock waves. The physics rules (gas law, speed of sound, zero speed at walls, matching gradients) make the outputs consistent with each other. |
| **3D model** | The same U-Net applied at each height, with the height as an extra input, plus the same 4 physics rules | It matched a full 3D network on accuracy, trains faster, and was better on the strongly 3D cases. |
| **Performance numbers** | Gaussian process (a model that blends similar known cases), one per number | Reliable for about 1,200 examples of smooth trends, and the best of the simple models tried. |

## Training data

- Public BladeNet dataset (Blade3DNO study, CC BY 4.0): 1,828 steady CFD simulations of 359 blade shapes, each simulated at one exit pressure and 5–7 inlet angles.
- Trained on **1,231 runs from 243 blades**. Validation and test blades were never used for training.
- 50 simulations that had not fully converged were left out.

## How it was tested

- **Test blades:** 282 runs from 52 blades the models never saw during development, scored once at the end.
- **Repeat training:** each model was trained several times (2D: 5 runs; 3D: 2 runs) and the average is reported, so no lucky run is hand-picked.
- **Error %:** the size of the difference between the predicted and true map, relative to the true map (Mach number unless stated).

## Performance on unseen test blades

| Measure | Result |
|---|---|
| 2D model, mid-height Mach error | **4.35%** (baseline method: 6.81%) |
| 2D model, shock region | 8.8% |
| 2D model, typical (median) run | 2.6%; 72% of runs under 5% |
| 3D model, whole-blade Mach error | **4.27%** (the 2D answer copied to every height: 27%) |
| 3D model, near the top and bottom walls | 4.2% |
| 3D model, strongly 3D runs (corner separation) | 3.1% |
| Finding the best 10% of designs (2D model) | 80% of them found (baseline: 61%) |
| Ranking designs by whole-blade loss (rank correlation; 1 = perfect) | 3D 0.94, 2D 0.90 |
| Performance numbers, validation fit (1 = perfect) | loss 0.97, exit angle 1.00, exit Mach 0.95, shock position 0.77, shock strength 0.72 |
| Prediction time on our GPU | 2D about 5 ms, 3D about 50–70 ms (first call slower while the GPU warms up) |

Scores on new blades were about 0.3–0.4 points worse than during development, the same for every model. The test blades were slightly harder; the models were not over-tuned.

## Where it works well, and where to be careful

**Works well:** the smooth flow (92% of the passage), the slow layers near the walls (3D model), blades and conditions similar to the training set.

**Be careful:**

1. **Rare flow patterns.**
   - When the shock wave sits far behind the blade (4% of training runs), the error is about 3× higher (~13%).
   - In about 9% of cases the shock is placed in the wrong one of its two usual positions (inside the passage or at the blade's back edge).
   - More simulations of these patterns would help most.
2. **Shock numbers are the least reliable outputs.** Shock position and strength explain only 72–77% of the variation; the other performance numbers explain 95–100%.
3. **Untested combinations.** Each training blade was simulated at only **one** exit pressure. A known blade at a different exit pressure is a combination the models have never seen.
4. **New blade shapes.** Accuracy depends strongly on the number of blade designs seen (3.9% with all 243 training blades vs 6.9% with a quarter of them). Shapes unlike the 359 in the data can be much less accurate.
5. **Air speed, not direction.** The data stores how fast the air moves but not its direction. The models predict speed only, and the strongest physics laws (conservation of mass and momentum) could not be used in training.
6. **CFD, not reality.** The models reproduce the CFD simulations, including any of their modelling errors. They were never compared with experiments.
7. **One blade row, flow repeating from blade to blade.** The data is a single blade passage of a straight blade row (a cascade). Effects between rows in a real multi-stage machine are not included.
8. **The pressure-loss number** is learned from the dataset's own summary column, whose averaging method is not documented (about 8% of its values are slightly negative).

## Built-in warnings

`predict.py` adds a warning to the result when:

- an input is outside the training range (extrapolation);
- a dataset blade is used at an exit pressure or inlet angle it was never simulated at;
- the blade was used in training (its errors will look better than on new blades);
- the predicted shock sits far behind the blade, or near the blade's back edge (the two weak spots above).

## How to use

```bash
cd bladenet_pinn
python predict.py --blade 241 --inlet-angle 45 --exit-pressure 140000 --model 3d --out pred.npz --png pred.png
python predict.py --blade-file my_blade.npz --inlet-angle 45 --exit-pressure 140000
python predict.py --run 241_22_computation_1      # a dataset run: also reports the error against its CFD
```

From Python: `Surrogate().predict(Blade.from_dataset(241), inlet_angle_deg=45, exit_pressure_pa=140000, model="3d")` returns `.maps`, `.performance` and `.warnings`.

**Requirements:** Python with PyTorch, NumPy, scikit-learn and joblib. A GPU is optional; on a CPU predictions take longer but work the same.

## Files

| File | Content |
|---|---|
| `unet2d_physics.pt` | Final 2D model |
| `unet3d_slice_physics.pt` | Final 3D model |
| `scalar_gp.joblib` | Model for the 5 performance numbers |
| `normalization.json` | Scaling of inputs and outputs, computed from training data only |
| `manifest.json` | Training ranges, test scores and which training run each file came from |

Rebuild this folder with `python bladenet_pinn/export_models.py`. Details of every step are in notebooks 01–08 and the technical report.
