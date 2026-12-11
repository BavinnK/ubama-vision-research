# UBAMA Mathematical Formulations

> **Status:** Template only. Every interval bound and termination rule must be derived here and verified via numerical fuzz tests before implementation.

---

## 1. Pixel Membership Bounds (`B-`, `B+`)

*TODO: Define pixel uncertainty model, lower membership bound $B^-(x, y)$, and upper membership bound $B^+(x, y)$.*

---

## 2. Bounded Raw & Central Moments

*TODO: Derive exact interval bounds $[\underline{m}_{pq}, \overline{m}_{pq}]$ for raw moments and $[\underline{\mu}_{pq}, \overline{\mu}_{pq}]$ for central moments (without naive min/max substitution).*

---

## 3. Bounded Rotation-Invariant Descriptors

*TODO: Derive interval bounds on scale-normalized central moments and rotation-invariant descriptors.*

---

## 4. Adaptive Region Selection & Cost Criterion

*TODO: Define uncertainty region selection criteria, refinement operators, and deterministic iteration budget / cost function.*

---

## 5. Bound-Based Classification & Termination Rule

*TODO: Formalize interval-based class separation, rejection criteria, and early-termination conditions.*
