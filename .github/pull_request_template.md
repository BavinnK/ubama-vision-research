Closes #<issue-number>

## Summary
-

## Verification Checklist
- [ ] Linked issue is assigned to the PR author
- [ ] Changes stay strictly inside the issue's **Owned Paths**
- [ ] Multiple small, atomic Conventional Commits (no monolithic commit, no AI attribution trailers)
- [ ] `ruff check .` and `pytest` pass locally
- [ ] For UBAMA math/core tasks: derivation updated in `docs/UBAMA_MATH.md` and numerical fuzz tests pass
- [ ] No raw datasets, image folders, or model weights (`*.pth`, `*.pt`, `*.onnx`) committed
- [ ] Desktop Python timings are not reported as embedded STM32 timings
