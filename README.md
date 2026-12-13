# NEXUS-L

Extensions of NEXUS (Ying et al., NeurIPS 2026, [code](https://github.com/StephenYing/NEXUS)): Coulomb friction and rigid-body (constrained Lagrangian) dynamics.

## Layout
| Folder | What |
|---|---|
| `NEXUS_upstream/` | Original NEXUS code (submodule, pinned at `26f49b7`). |
| `NEXUS_fric/` | NEXUS + object–floor Coulomb friction. Friction is applied as an implicit (proximal) velocity step. The normal force comes from NEXUS's own floor contact, and μ is an input. With friction off, outputs are bit-identical to upstream. |
| `probe_tests/` | Known-answer tests of the original code: the floor never pushes sideways, so objects slide forever and slide down any slope. |
| `friction_tests/` | Known-answer tests of the friction step, data generation, training and evaluation scripts, and results. |
| `nexus_rigid/` | Rigid-body engine, work in progress: Newton–Euler bodies with velocity-level contact (no penetration, restitution, friction cone). |
| `viz/` | Page that visualises the probe tests (`python viz/build_page.py`). |

## Results so far (2 objects, 168 held-out episodes, 12 epochs, one seed)
Position error after 48 frames:

| μ | 0 | 0.15 | 0.3 | 0.5 | 0.8 | all |
|---|---|---|---|---|---|---|
| NEXUS | 0.331 | 0.397 | 0.448 | 0.481 | 0.540 | 0.448 |
| NEXUS + friction | 0.425 | 0.272 | 0.258 | 0.312 | 0.270 | 0.297 |

Open issues:
- The friction model is worse at μ = 0.
- Stopping distances vary too little with μ (see `friction_tests/probe_*.json`).

## Setup
```
python3 -m venv --system-site-packages .venv && .venv/bin/pip install mujoco
git submodule update --init
```
Generated data and checkpoints live outside the repo. The paths are set in the scripts.

NEXUS code is MIT-licensed (see `NEXUS_fric/LICENSE`).
