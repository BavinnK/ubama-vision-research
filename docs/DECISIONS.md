# Engineering Decision Log

Record significant architectural, mathematical, and experimental choices as numbered Architecture Decision Records (ADRs) so downstream sessions preserve exact interfaces, invariants, and rationale.

| ADR | Date | Decision | Status |
| :--- | :--- | :--- | :---: |
| [ADR-0001](#adr-0001-canonical-progressive-ablation-naming) | 2026-12-23 | Lock canonical 4-variant progressive ablation ladder (`UBAMA-V0`, `UBAMA-V1`, `UBAMA-V2`, `UBAMA-Full`) | Accepted |
| [ADR-0002](#adr-0002-smooth-zero-safe-logarithmic-feature-transform) | 2026-12-23 | Adopt smooth zero-safe log transform $\operatorname{sign}(h)\log_{10}(1 + |h|/\epsilon)$ over discontinuous $-\operatorname{sign}(h)\log_{10}|h|$ | Accepted |
| [ADR-0003](#adr-0003-hardware-target-and-timing-domain-scope-lock) | 2026-12-23 | Lock Phase 2 target to bare-metal C on STM32H723ZGT6 + Siemens/Delta S7 PLC and isolate Phase 1 timings (`is_embedded_timing=False`) | Accepted |
| [ADR-0004](#adr-0004-mandatory-non-none-selective-rejection-sentinel-policy) | 2026-12-23 | Require explicit non-`None` `reject_label` sentinel (`-1` or `"REJECT"`) across all selective classifiers | Accepted |
| [ADR-0005](#adr-0005-deterministic-refinement-budget-and-coupled-incremental-moment-architecture) | 2026-12-23 | Lock coupled fractional-programming centroid bounds, fixed-reference $O(1)$ incremental central moments, and capped deterministic budgets | Accepted |

---

## ADR-0001: Canonical Progressive Ablation Naming

- **Date:** 2026-12-23
- **Status:** Accepted
- **Applies To:** `docs/UBAMA_MATH.md`, `phase1_python/src/10_ubama_complete.py`, `phase1_python/src/12_ablation_study.py` (Issue `#14`)

### Context
Preliminary proposal notes and Section 7 of `docs/PROJECT_SPEC.md` listed pixel uncertainty bounds and bounded invariant descriptors as two separate conceptual bullets (5 bullets total), whereas Issue `#14` (`[P1-14]`) specifies a 4-stage progressive ablation ladder (`Baseline -> V1 -> V2 -> Full`). Because an interval pixel representation $[B^-, B^+]$ cannot produce a class decision without propagating intervals through bounded moments and invariant descriptors, pixel bounds and bounded descriptors form a single indivisible mathematical stage at `K_max = 0`.

### Decision
Lock the exact 4-variant progressive ablation identifiers and configurations for all Phase 1 experiments, tables, and plots:

1. **`UBAMA-V0` (*Conventional Baseline*):** Hard-threshold segmentation ($B^- = B^+ \in \{0, 1\}$, $U = \emptyset$), point geometric moments and smooth-log Hu features, forced nearest-prototype classification (no uncertainty bounds, `K_max = 0` adaptive refinement, no early exit).
2. **`UBAMA-V1` (*+ Uncertainty Bounds*):** Bounded pixel representation $[B^-, B^+]$ propagated analytically through exact raw moments, coupled centroid bounds, fixed-reference central moments $I_{\text{ref}}(\mu_{pq})$, scale-normalized moments, and bounded rotation-invariant descriptors, evaluated at `K_max = 0` (no adaptive refinement) with certified interval separation and safe rejection (`REJECT`).
3. **`UBAMA-V2` (*+ Adaptive Refinement*):** Adds cost-aware uncertainty-region selection ($\mathcal{S}(R) = \mathcal{I}(R)/C(R)$ with $\alpha_0 > 0$) and $O(1)$ per-pixel incremental moment updates executing the capped refinement budget **without** intermediate early-exit checks while non-terminal, evaluating the bound-separation certificate whenever the **termination predicate** holds (`t == K_max`, `refined_pixels >= N_max`, `U_t == empty`, or no active region satisfies $\mathcal{I}_t(R) > 0$)—not solely when `t == K_max`—followed by safe rejection if uncertified.
4. **`UBAMA-Full` (*+ Certifiable Early-Exit*):** Full UBAMA pipeline checking the early-exit certificate $D_c^+ < \min_{j \neq c} D_j^-$ at $t = 0$ and after every incremental refinement step $1 \le t \le K_{\max}$, terminating immediately upon certification and emitting `REJECT` when the termination predicate is reached without separation.

All progressive ablation variants share identical point prototypes $\{\mathbf{c}_j\}$ and standardization parameters $(m_k, \sigma_k)$ (with zero-variance floor $\sigma_k \leftarrow 1$) fitted on nominal `UBAMA-V0` training features, and `UBAMA-V1`, `UBAMA-V2`, and `UBAMA-Full` uniformly use $I_{\text{ref}}(\mu_{pq})$ so `UBAMA-Full(K_max=0)` matches `UBAMA-V1` identically.

### Consequences
- Eliminates naming ambiguity across `10_ubama_complete.py`, `11_performance_comparison.py`, and `12_ablation_study.py`.
- By Corollary 5.3 of `docs/UBAMA_MATH.md`, comparing `UBAMA-V2` against `UBAMA-Full` cleanly isolates the operation-count and latency reduction of certified early termination at identical classification accuracy and rejection rate.

---

## ADR-0002: Smooth Zero-Safe Logarithmic Feature Transform

- **Date:** 2026-12-23
- **Status:** Accepted
- **Applies To:** `docs/UBAMA_MATH.md` (Section 3.3), `phase1_python/src/07_ubama_invariant_features.py` (Issue `#9`), `phase1_python/src/09_ubama_classifier.py` (Issue `#11`)

### Context
Classical Hu moment post-processing applies $-\operatorname{sign}(h)\log_{10}|h|$ to compress dynamic range across $h_1 \dots h_7$. For interval-valued Hu invariants $[h_k^-, h_k^+]$, $-\operatorname{sign}(h)\log_{10}|h|$ fails mathematically: it diverges to $\mp\infty$ as $h \to 0^\pm$, jumps discontinuously when clamped near zero, and reverses ordering across zero, causing narrow zero-crossing intervals on symmetric shapes ($h_3, h_5, h_7 \approx 0$) to explode to artificial full-scale intervals.

### Decision
Lock the smooth, sign-preserving, zero-safe logarithmic transform

$$\psi_\epsilon(h) = \operatorname{sign}(h)\,\log_{10}\!\left(1 + \frac{|h|}{\epsilon}\right), \qquad \epsilon > 0 \quad (\text{canonical default } \epsilon = 10^{-12}),$$

for all UBAMA bounded invariant features $[\phi_k^-, \phi_k^+] = [\psi_\epsilon(h_k^-), \psi_\epsilon(h_k^+)]$.

### Consequences
- $\psi_\epsilon \in C^1(\mathbb{R})$ is odd, satisfies $\psi_\epsilon(0) = 0$, and is strictly increasing everywhere ($\psi_\epsilon'(h) = \frac{1}{(\epsilon + |h|)\ln 10} > 0$), making endpoint interval evaluation exact for positive, negative, and zero-crossing intervals alike.
- Preserves logarithmic dynamic-range compression for $|h| \gg \epsilon$ while remaining linear and bounded near $h = 0$ (evaluated numerically via $\operatorname{sign}(h)\,\operatorname{log1p}(|h|/\epsilon) / \ln 10$ to avoid cancellation for $|h| \ll 10^{-16}\epsilon$).

---

## ADR-0003: Hardware Target and Timing Domain Scope Lock

- **Date:** 2026-12-23
- **Status:** Accepted
- **Applies To:** All Phase 1 evaluation scripts (`phase1_python/src/`), `phase1_python/src/metrics.py`, and Phase 2 porting architecture

### Context
Early project notes mentioned an optional Raspberry Pi 4B comparison alongside the microcontroller sorting bench. Mixing Linux single-board computer benchmarks or desktop Python timings with bare-metal microcontroller targets blurs worst-case execution-time (WCET) and SRAM constraints.

### Decision
1. **Phase 2 Hardware Target Lock:** Phase 2 targets **bare-metal C on an STM32H723ZGT6** (550 MHz ARM Cortex-M7, 564 KB SRAM, OV7670 DCMI/DMA) integrated with a **Siemens/Delta S7 PLC** pneumatic sorting testbench only. The Raspberry Pi 4B / embedded Linux comparison target is formally dropped.
2. **Phase 1 Timing Isolation:** All Phase 1 Python runtime and `tracemalloc` measurements must carry `TimingMetadata(timing_domain="desktop_python_non_embedded", is_embedded_timing=False)` (and `is_embedded_memory=False`) via `metrics.py` and are treated strictly as desktop simulation measurements. Embedded computational efficiency in Phase 1 is compared via deterministic `OpCounter` arithmetic/comparison counts and static memory-buffer analysis.

### Consequences
- Prevents misleading extrapolation of CPython interpreter overhead to Cortex-M7 bare-metal C execution.
- Keeps UBAMA data structures strictly compatible with 564 KB static SRAM and FPU `VFMA` execution on STM32H723ZGT6.

---

## ADR-0004: Mandatory Non-`None` Selective-Rejection Sentinel Policy

- **Date:** 2026-12-23
- **Status:** Accepted
- **Applies To:** `phase1_python/src/09_ubama_classifier.py` (Issue `#11`), `phase1_python/src/10_ubama_complete.py` (Issue `#12`), `phase1_python/src/11_performance_comparison.py` (Issue `#13`), `phase1_python/src/12_ablation_study.py` (Issue `#14`)

### Context
In `phase1_python/src/metrics.py`, `compute_classification_metrics(..., reject_label=None)` checks `is_rejected = reject_label is not None and p == reject_label`. Leaving `reject_label=None` silently disables selective-rejection accounting, treating rejected outputs as ordinary class labels and reporting `rejection_rate = 0.0` and `accepted_accuracy == accuracy`.

### Decision
All UBAMA classifiers and selective-classification evaluation runners must define and pass an explicit **non-`None` `reject_label` sentinel** that cannot collide with valid ground-truth labels:
- Canonically `reject_label = -1` when evaluating on integer class IDs ($y \in \mathbb{Z}_{\ge 0}$, matching `DatasetSample.label`), or
- `reject_label = "REJECT"` when evaluating on string class names (`DatasetSample.class_name`).

Using `None` as a predicted rejection value or passing `reject_label=None` for any rejection-capable model is prohibited.

### Consequences
- Guarantees `ClassificationReport` and `RobustnessCurveReport` in `metrics.py` always compute accurate `rejected_samples`, `rejection_rate`, `coverage`, and `accepted_accuracy` alongside overall `accuracy` and `macro_f1`.

---

## ADR-0005: Deterministic Refinement Budget and Coupled Incremental Moment Architecture

- **Date:** 2026-12-23
- **Status:** Accepted
- **Applies To:** `docs/UBAMA_MATH.md` (Sections 2.3–2.5, 4.1–4.3), Issues `#8`, `#10`, `#12`

### Context
Naive interval division for centroids ($[M_{10}^-/M_{00}^+, M_{10}^+/M_{00}^-]$) and unshifted raw-moment expansion for central moments ($M_{pq} - \dots$) suffer severe interval dependency blow-up ($>10\times$ on centroids and $O(x_c^3 |U|)$ on third-order central moments), while full-frame pixelwise central-moment recomputation on every refinement step costs $O(HW)$ per iteration and breaks incremental efficiency.

### Decision
1. **Coupled Fractional-Programming Centroids:** Compute exact centroid intervals $[\bar{x}^-, \bar{x}^+]$ and $[\bar{y}^-, \bar{y}^+]$ from 1D column and row uncertainty capacities $W_x, H_y$ via prefix/suffix scans in $O(W + H)$ time ($O(1)$ marginal update per pixel).
2. **Fixed-Reference Incremental Central Basis & Finite-Precision Clamping:** Anchor shifted coordinates $(\tilde{x}, \tilde{y}) = (x - x_{\text{ref}}, y - y_{\text{ref}})$ and reference area $A_{\text{ref}}$ once per frame at the first non-degenerate step ($M_{00}^- > \epsilon_{00}$), maintaining $\widetilde{\mathbf{M}}_{pq}$ ($p + q \in \{2, 3\}$) incrementally in $O(1)$ per pixel ($87$ FLOPs + $5$ comparisons for full raw + shifted state, or $52$ FLOPs / $34$ Cortex-M7 FPU arithmetic instructions when higher-order unshifted moments are omitted), clamping updated marginals and interval upper bounds against floating-point crossover, and applying $O(1)$ running monotonic intersection clamping across steps on $[\bar{x}^\pm, \bar{y}^\pm]$, $[\phi_k^\pm]$, and $[D_j^\pm]$.
3. **Hard Budget & Tie-Break Determinism:** Enforce strict caps on region iterations ($K_{\max}$) and refined pixels ($N_{\max}$, truncating multi-pixel tile refinements in deterministic row-major order when remaining budget is smaller than $|R_{t^*} \cap U_t|$), clamp every local refinement inside the prior $[B_t^-, B_t^+]$ interval, avoid dynamic heap allocation in the refinement loop, and break equal-priority region ties deterministically by minimum row-major pixel index $(y \cdot W + x)$.

### Consequences
- Achieves translation-invariant central-moment bounds, $>90\%$ tighter centroid intervals than naive division, strict inclusion-isotonic interval contraction across steps, and deterministic bounded WCET ready for Phase 2 bare-metal C porting.
