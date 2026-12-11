# AGENTS.md — Operating Rules for Human Teammates & AI Agents

Follow these rules strictly across every session, branch, and commit in this repository.

## 1. Required Context Before Starting
- Always read `docs/PROJECT_SPEC.md` and `docs/UBAMA_MATH.md` before starting any task.

## 2. Git, Issue Lifecycle & Branching Discipline
- **Never commit or push directly to `main`.** All changes merge into `main` via Pull Request only.
- **Standard Issue Lifecycle:**
  1. `git checkout main && git pull origin main`
  2. `python .github/scripts/issue.py check <n>`
  3. `python .github/scripts/issue.py start <n>` (enforces a 1-issue WIP limit per contributor)
  4. Edit **only** files inside the issue's **Owned Paths**
  5. Make multiple small, atomic commits (no monolithic single-commit PRs, no `Co-Authored-By:` trailers, no `ai-assisted` labels)
  6. Run `ruff check .` and `pytest` locally
  7. Open a Pull Request targeting `main` starting with `Closes #<n>`
- Use standard Conventional Commit prefixes:
  - `feat:` new algorithm module, feature, or pipeline stage
  - `fix:` bug fix or numerical bound correction
  - `math:` mathematical derivations and proofs in `docs/UBAMA_MATH.md`
  - `exp:` experiment runners, benchmarks, and ablation scripts
  - `test:` unit and numerical verification / fuzz tests
  - `docs:` documentation and specification updates
  - `chore:` repository tooling, CI, templates, and configuration
- **Multiple small, atomic commits only:** Never make one monolithic commit per branch or PR. Split every task into multiple small, single-concern commits grouped logically (for example: separate commits for `math:` derivations in `docs/UBAMA_MATH.md`, `feat:` core module implementation, `test:` unit and numerical fuzz tests, and `docs:` updates).

## 3. Single-Task Scope
- Work on **only one issue, script, or math step at a time**.
- Never implement multiple pipeline scripts in one turn unless explicitly requested.

## 4. Data & Local File Hygiene
- **Never commit** raw datasets, image folders, trained weights (`*.pth`, `*.pt`, `*.onnx`), or local notes (`docs/local/`).

## 5. Mathematical Rigor for UBAMA
- **Never substitute naive min/max values into standard Hu or central moment equations** for UBAMA.
- Every interval bound must first be rigorously derived in `docs/UBAMA_MATH.md` and verified with numerical fuzz tests (random pixel masks inside `[B-, B+]`) before moving on to the next step.

## 6. Porting Readiness (Phase 2 Awareness)
- Keep core algorithm logic modular, deterministic (capped adaptive iteration budget), and easy to port to bare-metal C later.
- Phase 2 targets bare-metal C on an **STM32H723ZGT6** integrated with a **Siemens/Delta S7 PLC** pneumatic sorting testbench only.
- Do not mix desktop Python timings with embedded STM32 timing estimates.
