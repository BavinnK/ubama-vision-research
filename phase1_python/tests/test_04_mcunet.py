"""Unit tests for the M3 MCUNet training and evaluation baseline."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
MCUNET_PATH = Path(__file__).resolve().parents[1] / "src" / "04_mcunet.py"


def _load_mcunet_module() -> Any:
    spec = importlib.util.spec_from_file_location("ubama_mcunet", MCUNET_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


mcunet = _load_mcunet_module()


class _FakeArray:
    """Minimal array-like wrapper exposing .tolist() without third-party imports."""

    def __init__(self, data: list[Any]) -> None:
        self._data = data

    def tolist(self) -> list[Any]:
        return list(self._data)


def _compact_config(**overrides: Any) -> Any:
    defaults: dict[str, Any] = {
        "in_channels": 3,
        "num_classes": 3,
        "input_resolution": (32, 32),
        "width_mult": 1.0,
        "stem_channels": 8,
        "block_specs": (
            mcunet.MBConvSpec(out_channels=8, stride=1, expand_ratio=1, kernel_size=3),
            mcunet.MBConvSpec(out_channels=12, stride=2, expand_ratio=2, kernel_size=3),
        ),
        "epochs": 2,
        "batch_size": 4,
        "seed": 42,
    }
    defaults.update(overrides)
    return mcunet.MCUNetConfig(**defaults)


def test_mcunet_forward_pass_determinism_and_input_variants() -> None:
    cfg = _compact_config(num_classes=4)
    model_a = mcunet.StdlibMCUNet(cfg)
    model_b = mcunet.StdlibMCUNet(cfg)

    gray_24 = [[(x + y) % 256 for x in range(24)] for y in range(24)]
    chw = mcunet._image_to_chw_float(_FakeArray(gray_24), cfg.input_resolution, cfg.in_channels)
    assert len(chw) == 3
    assert len(chw[0]) == 32
    assert len(chw[0][0]) == 32

    logits_a = model_a.forward_logits(chw)
    logits_b = model_b.forward_logits(chw)
    assert len(logits_a) == 4
    assert logits_a == pytest.approx(logits_b, rel=1e-12, abs=1e-12)

    probs = model_a.predict_proba(chw)
    assert sum(probs) == pytest.approx(1.0, abs=1e-9)
    assert all(0.0 <= p <= 1.0 for p in probs)


def test_mcunet_parameter_and_mac_accounting() -> None:
    cfg_small = _compact_config(width_mult=0.5)
    cfg_large = _compact_config(width_mult=1.0)
    comp_small = mcunet.estimate_mcunet_complexity(cfg_small)
    comp_large = mcunet.estimate_mcunet_complexity(cfg_large)

    assert comp_small.total_params > 0
    assert comp_small.total_macs > 0
    assert comp_small.total_flops == 2 * comp_small.total_macs
    assert comp_small.fp32_weight_bytes == 4 * comp_small.total_params
    assert comp_small.int8_weight_bytes == comp_small.total_params
    assert comp_large.total_params > comp_small.total_params
    assert comp_large.total_macs > comp_small.total_macs

    stdlib_model = mcunet.StdlibMCUNet(cfg_large)
    assert stdlib_model.count_parameters() == comp_large.total_params
    assert stdlib_model.count_macs() == comp_large.total_macs

    if mcunet.TORCH_AVAILABLE:
        torch_model = mcunet.TorchMCUNet(cfg_large)
        assert torch_model.count_parameters() == comp_large.total_params
        assert torch_model.count_macs() == comp_large.total_macs

    # Default full MCUNet-Tiny config fits comfortably within STM32H723 budget
    default_comp = mcunet.estimate_mcunet_complexity(mcunet.MCUNetConfig())
    assert default_comp.total_params > 0
    assert default_comp.int8_weight_bytes < 564 * 1024


def test_mcunet_no_committed_weight_files_and_config_validation() -> None:
    blocked_exts = {".pth", ".pt", ".onnx"}
    found_weights = [
        p
        for p in (REPO_ROOT / "phase1_python").rglob("*")
        if p.is_file() and p.suffix.lower() in blocked_exts
    ]
    assert found_weights == [], f"Unexpected model weight files found: {found_weights}"

    with pytest.raises(ValueError, match="backend"):
        mcunet.MCUNetConfig(backend="unknown")
    with pytest.raises(ValueError, match="epochs"):
        mcunet.MCUNetConfig(epochs=0)
    with pytest.raises(ValueError, match="width_mult"):
        mcunet.MCUNetConfig(width_mult=0.0)
    with pytest.raises(ValueError, match="reject_confidence_threshold"):
        mcunet.MCUNetConfig(reject_confidence_threshold=1.5)

    unfitted = mcunet.MCUNetClassifier(_compact_config())
    with pytest.raises(RuntimeError, match="must be fitted"):
        unfitted.predict_one([[0.0] * 16 for _ in range(16)])
