# Magnet Position and Angle Optimization

Optimize the positions and angles of 726 main magnets and 50 shim magnets using a 3D CNN and a differentiable dipole field model. The final optimized geometry is included for independent verification.

## Environment

The author's environment is Linux with an NVIDIA A6000 GPU:

| Component | Version |
|---|---|
| Python | 3.9.13 |
| PyTorch | 1.11.0 |
| PyTorch CUDA runtime | 11.3 |
| cuDNN | 8.2.0 |
| NumPy | 1.22.4 |

The reported system CUDA support is 12.8; the supplied PyTorch environment uses CUDA 11.3.

```bash
conda env create -f environment.yml
conda activate magnet_dl
```

## Run optimization

```bash
python train.py --output runs/my_run
```

Defaults: 250 epochs, 300 steps per epoch, seed 118, Adam with AMSGrad, learning rate 0.001, weight decay 0, and StepLR with step size 50 and gamma 0.1. Training requires CUDA. The network input is the fixed initial field of the main magnets; the loss evaluates the combined main and shim fields.

A short run:

```bash
python train.py --epochs 1 --steps-per-epoch 1 --output runs/smoke
```

Each run saves `config.json` once. When an evaluated geometry sets a new lowest ppm for the run, it overwrites `best_result.npz` and `best_metrics.json`. Training progress appears in the terminal. Verify a new run with the command below.

```bash
python verify.py --result runs/my_run/best_result.npz
```

The field equations, movement/angle constraints, network forward computation, and default optimization settings follow the supplied code. Unused layers and historical code have been removed. Random optimization trajectories can differ across systems; verification of the supplied final geometry does not require retraining.

## Verify the published result

```bash
python verify.py --check-reference --output verification.json
```

Verification uses an independent NumPy float64 implementation on CPU. PyTorch and a GPU are not required. For verification only:

```bash
python -m pip install -r requirements-verify.txt
python verify.py --check-reference
```

| Metric | Initial main + shim magnets | Optimized |
|---|---:|---:|
| Mean Bx (mT) | 84.862004 | **82.161104** |
| Maximum Bx (mT) | 87.519979 | 82.168613 |
| Minimum Bx (mT) | 81.824271 | 82.151488 |
| Peak-to-peak variation (μT) | 5695.708052 | 17.125023 |
| Inhomogeneity (ppm) | 67117.293428 | **208.432237** |

The original PyTorch float32 calculation gives approximately **208.57 ppm** and **82.1611 mT**. The small difference from the CPU result is due to numerical precision and reduction order. The reference check allows 0.5 ppm and 0.0001 mT deviation.

Evaluation uses a sphere of radius 0.1 m (diameter 20 cm), a 51 × 51 × 51 grid with 4 mm spacing, and 65,267 points inside the sphere. All reported field values are the **Bx component**, not the vector magnitude. The definition is:

```text
ppm = (max(abs(Bx)) - min(abs(Bx))) / mean(abs(Bx)) × 1,000,000
```

Bx is positive throughout the reference region. These results describe the sampled dipole model. Main and shim cube side lengths are 25.4 mm and 20 mm, respectively; remanence is 1.47 T. The saved geometry is already expressed as physical displacements and angle offsets and must not be transformed again.

## Files

```text
train.py                       Optimization entry point
verify.py                      Independent CPU result verification
magnetopt/                     Network, constraints, field model and training
data/coordinates.npz           Main and shim coordinates, in meters
data/provenance.json           Original filenames and SHA-256 hashes
results/reference/             Published geometry and expected metrics
environment.yml                Linux optimization environment
requirements-verify.txt        CPU verification dependency
```

The NPZ files contain numeric arrays only. `coordinates.npz` stores `main_coordinates_m` (726, 3) and `shim_coordinates_m` (50, 3). Results store `moves_m` (776, 3) and `angles_rad` (776, 1); the first 726 rows belong to the main magnets. Conversion preserves the original float32 values and ordering.

Run the basic checks with `python -m unittest discover -s tests`.

No repository-wide license has been added. See `NOTICE.md` for the source attribution retained from the supplied entry script.
