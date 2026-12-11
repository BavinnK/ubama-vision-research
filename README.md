# UBAMA Vision Research — Phase 1 (Python Validation)

Research repository for **UBAMA (Uncertainty-Bounded Adaptive Moment Analysis)**, an uncertainty-aware geometric shape recognition algorithm benchmarked against Hu Moment Invariants (`M1`), Zernike Moments (`M2`), and MCUNet (`M3`).

For full project specifications, datasets, pipeline architecture, evaluation metrics, and Phase 2 scope boundaries, see [`docs/PROJECT_SPEC.md`](docs/PROJECT_SPEC.md).

## Key Documentation
- [`docs/PROJECT_SPEC.md`](docs/PROJECT_SPEC.md) — Single source of truth for Phase 1 scope and specifications
- [`AGENTS.md`](AGENTS.md) — Mandatory workflow, branching, and mathematical verification rules
- [`docs/UBAMA_MATH.md`](docs/UBAMA_MATH.md) — Formal interval-bound derivations for UBAMA
- [`docs/DECISIONS.md`](docs/DECISIONS.md) — Dated engineering decision log

---

## Conda Environment Setup (Placeholder)

> **Note:** Exact dependency pins will be finalized when Phase 1 environment setup begins.

```bash
conda create -n ubama-p1 python=3.11 -y
conda activate ubama-p1

# Core Phase 1 libraries
pip install numpy scipy opencv-python scikit-image mahotas scikit-learn torch matplotlib pandas
```

---

## Phase 1 Milestones

- [ ] **Milestone 1: Datasets** — Prepare Mendeley 2D Geometric Shapes, MPEG-7 CE-Shape-1, and the custom synthetic perturbation dataset (`01_dataset_preparation.py`).
- [ ] **Milestone 2: M1–M3 Baselines** — Implement and verify Hu Moments (`02_hu_moments.py`), Zernike Moments (`03_zernike_moments.py`), and MCUNet (`04_mcunet.py`).
- [ ] **Milestone 3: UBAMA Math & Implementation** — Derive interval bounds in `docs/UBAMA_MATH.md`, verify with fuzz tests, and implement `05_ubama_segmentation.py` through `10_ubama_complete.py`.
- [ ] **Milestone 4: Benchmarks & Ablation Study** — Run identical-condition cross-method comparisons (`11_performance_comparison.py`) and progressive ablation experiments (`12_ablation_study.py`).
