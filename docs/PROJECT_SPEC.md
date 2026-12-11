# Project Specification — Phase 1 (Python Validation)

Single source of truth for all future sessions working on the **UBAMA** capstone research project.

---

## 1. Objective

Develop and validate **UBAMA (Uncertainty-Bounded Adaptive Moment Analysis)**, a novel uncertainty-aware geometric shape recognition algorithm, and compare it against three established baselines under identical experimental conditions.

---

## 2. Algorithms Compared

| ID | Method | Family / Description |
| :--- | :--- | :--- |
| `M1` | **Hu Moment Invariants** | Classical geometric moments |
| `M2` | **Zernike Moments** | Orthogonal polynomials |
| `M3` | **MCUNet** | Lightweight deep learning in PyTorch |
| `M4` | **UBAMA** | Proposed bounded-moment + adaptive refinement framework |

---

## 3. Datasets (3 Total)

1. **Mendeley 2D Geometric Shapes**
   - 9 shape categories with varied color, size, position, and rotation.
2. **MPEG-7 CE-Shape-1**
   - 1,400 silhouette images across 70 shape categories.
3. **Custom Python Synthetic Dataset**
   - Programmatically generated dataset covering controlled variations in:
     - Shape
     - Color
     - Size
     - Rotation
     - Illumination
     - Noise
     - Partial occlusion
     - Motion blur
     - Image resolution

---

## 4. Python Environment & Libraries

Phase 1 runs in **Anaconda / Python** with the following core libraries:

- `numpy`
- `scipy`
- `opencv-python`
- `scikit-image`
- `mahotas`
- `scikit-learn`
- `torch`
- `matplotlib`
- `pandas`

---

## 5. Planned 12-Script Pipeline (`phase1_python/src/`)

1. `01_dataset_preparation.py`
2. `02_hu_moments.py`
3. `03_zernike_moments.py`
4. `04_mcunet.py`
5. `05_ubama_segmentation.py`
6. `06_ubama_bounded_moments.py`
7. `07_ubama_invariant_features.py`
8. `08_ubama_adaptive_refinement.py`
9. `09_ubama_classifier.py`
10. `10_ubama_complete.py`
11. `11_performance_comparison.py`
12. `12_ablation_study.py`

---

## 6. Evaluation Metrics

All methods (`M1`–`M4`) are evaluated under identical splits and perturbations across:

- **Classification Performance:** Accuracy, Precision, Recall, F1-score
- **Efficiency & Footprint:** Average processing time (ms/image), computational complexity (Big-O / op count), memory consumption (KB/MB)
- **Uncertainty Handling:** Classification rejection rate
- **Scalability:** Performance and runtime vs. image resolution
- **Robustness Curves (with confidence intervals):**
  - Rotation
  - Noise
  - Illumination
  - Partial occlusion
  - Motion blur

---

## 7. Ablation Study

Progressive evaluation isolating each UBAMA contribution:

1. Conventional baseline
2. Pixel uncertainty bounds (`[B-, B+]`)
3. Bounded invariant descriptors
4. Adaptive local refinement
5. Full optimized pipeline

---

## 8. Phase 2 Context (Out of Scope for Now)

> **Scope Boundary:** Hardware implementation is strictly deferred to Phase 2. Do not create STM32, Raspberry Pi, or PLC code folders during Phase 1.

After Python validation succeeds, the algorithms will be ported to bare-metal C on an **STM32H723ZGT6** (550 MHz Cortex-M7, 564 KB SRAM, OV7670 DCMI/DMA) and integrated with a **Siemens S7 PLC** pneumatic sorting testbench (with optional Raspberry Pi 4B comparison).

**Important:** Desktop Python timings must **never** be treated as embedded timings.
