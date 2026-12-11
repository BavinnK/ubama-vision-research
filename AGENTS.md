# AGENTS.md — Operating Rules for Human Teammates & AI Agents

Follow these rules strictly across every session and commit in this repository.

## 1. Required Context Before Starting
- Always read `docs/PROJECT_SPEC.md` and `docs/UBAMA_MATH.md` before starting any task.

## 2. Git & Branching Discipline
- **Never commit or push directly to `main`.**
- Create one feature branch per task (e.g., `py/01-datasets`, `math/ubama-bounds`, `py/02-hu-moments`).
- Use prefixed commit messages:
  - `docs:` documentation updates
  - `math:` mathematical derivations and proofs in `docs/UBAMA_MATH.md`
  - `py:` Python pipeline or library code
  - `exp:` experiment runners, benchmarks, and ablation scripts
  - `test:` unit and numerical verification tests
- **Atomic commits only:** Never make one monolithic commit. Split work into small, logical commits grouped by concern (e.g., config/ignores, rules/docs, specs, implementation, tests) with clear prefixed messages.

## 3. Single-Task Scope
- Work on **only one script or math step at a time**.
- Never implement multiple pipeline scripts in one turn unless explicitly requested.

## 4. Data & Artifact Hygiene
- **Never commit** raw datasets, image folders, or trained weights (`*.pth`, `*.pt`, `*.onnx`).

## 5. Mathematical Rigor for UBAMA
- **Never substitute naive min/max values into standard Hu or central moment equations** for UBAMA.
- Every interval bound must first be rigorously derived in `docs/UBAMA_MATH.md` and verified with numerical fuzz tests (random pixel masks inside `[B-, B+]`) before moving on to the next step.

## 6. Porting Readiness (Phase 2 Awareness)
- Keep core algorithm logic modular, deterministic (capped adaptive iteration budget), and easy to port to bare-metal C later.
- Do not mix desktop Python timings with embedded STM32 timing estimates.
