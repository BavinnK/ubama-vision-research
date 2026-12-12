"""Unit tests for the shared Phase 1 evaluation and confidence-interval harness."""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path
from typing import Any

import pytest

METRICS_PATH = Path(__file__).resolve().parents[1] / "src" / "metrics.py"


def _load_metrics_module() -> Any:
    spec = importlib.util.spec_from_file_location("ubama_metrics", METRICS_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


metrics = _load_metrics_module()


class _FakeArray:
    """Minimal array-like wrapper exposing .tolist() without third-party imports."""

    def __init__(self, data: list[Any]) -> None:
        self._data = data

    def tolist(self) -> list[Any]:
        return list(self._data)


def test_classification_metrics_multiclass_and_array_like() -> None:
    y_true = _FakeArray(["circle", "circle", "square", "triangle", "triangle", "triangle"])
    y_pred = _FakeArray(["circle", "square", "square", "triangle", "triangle", "circle"])

    report = metrics.compute_classification_metrics(
        y_true,
        y_pred,
        labels=["circle", "square", "triangle"],
    )

    assert report.total_samples == 6
    assert report.accepted_samples == 6
    assert report.rejected_samples == 0
    assert report.rejection_rate == pytest.approx(0.0)
    assert report.coverage == pytest.approx(1.0)
    assert report.accuracy == pytest.approx(4 / 6)
    assert report.accepted_accuracy == pytest.approx(report.accuracy)

    # circle: tp=1, fp=1, fn=1 -> p=0.5, r=0.5, f1=0.5
    # square: tp=1, fp=1, fn=0 -> p=0.5, r=1.0, f1=2/3
    # triangle: tp=2, fp=0, fn=1 -> p=1.0, r=2/3, f1=0.8
    assert report.per_class["circle"].precision == pytest.approx(0.5)
    assert report.per_class["circle"].recall == pytest.approx(0.5)
    assert report.per_class["circle"].f1 == pytest.approx(0.5)
    assert report.per_class["square"].f1 == pytest.approx(2.0 / 3.0)
    assert report.per_class["triangle"].f1 == pytest.approx(0.8)

    assert report.macro_precision == pytest.approx((0.5 + 0.5 + 1.0) / 3.0)
    assert report.macro_recall == pytest.approx((0.5 + 1.0 + 2.0 / 3.0) / 3.0)
    assert report.macro_f1 == pytest.approx((0.5 + 2.0 / 3.0 + 0.8) / 3.0)
    assert report.micro_precision == pytest.approx(4 / 6)
    assert report.micro_recall == pytest.approx(4 / 6)
    assert report.micro_f1 == pytest.approx(4 / 6)
    assert report.confusion_matrix["triangle"]["circle"] == 1


def test_classification_metrics_partial_and_full_rejection() -> None:
    y_true = [0, 0, 1, 1, 2, 2]
    y_pred = [0, -1, 1, 0, -1, 2]

    report = metrics.compute_classification_metrics(
        y_true,
        y_pred,
        labels=[0, 1, 2],
        reject_label=-1,
    )

    assert report.total_samples == 6
    assert report.rejected_samples == 2
    assert report.accepted_samples == 4
    assert report.rejection_rate == pytest.approx(2 / 6)
    assert report.coverage == pytest.approx(4 / 6)
    # 3 correct out of 6 overall; 3 correct out of 4 accepted
    assert report.accuracy == pytest.approx(3 / 6)
    assert report.accepted_accuracy == pytest.approx(3 / 4)
    assert report.per_class[0].rejected == 1
    assert report.per_class[2].rejected == 1
    assert report.confusion_matrix[0][-1] == 1
    assert report.confusion_matrix[2][-1] == 1

    # 100% rejection must not divide by zero
    full_rej = metrics.compute_classification_metrics(
        [0, 1],
        [-1, -1],
        labels=[0, 1],
        reject_label=-1,
    )
    assert full_rej.rejection_rate == pytest.approx(1.0)
    assert full_rej.coverage == pytest.approx(0.0)
    assert full_rej.accuracy == pytest.approx(0.0)
    assert full_rej.accepted_accuracy == pytest.approx(0.0)
    assert full_rej.macro_f1 == pytest.approx(0.0)


def test_classification_validation_errors() -> None:
    with pytest.raises(ValueError, match="not be empty"):
        metrics.compute_classification_metrics([], [])
    with pytest.raises(ValueError, match="length mismatch"):
        metrics.compute_classification_metrics([0, 1], [0])
    with pytest.raises(ValueError, match="reject_label"):
        metrics.compute_classification_metrics([0, -1], [0, 1], reject_label=-1)


def test_normal_and_wilson_confidence_intervals() -> None:
    # Analytical check on [10, 12, 14, 16] -> mean=13, std=sqrt(20/3), se=sqrt(20/12)=sqrt(5/3)
    ci = metrics.normal_confidence_interval([10.0, 12.0, 14.0, 16.0], confidence=0.95)
    expected_se = math.sqrt(5.0 / 3.0)
    assert ci.estimate == pytest.approx(13.0)
    assert ci.std_error == pytest.approx(expected_se)
    assert ci.lower == pytest.approx(13.0 - 1.959963984540054 * expected_se, rel=1e-6)
    assert ci.upper == pytest.approx(13.0 + 1.959963984540054 * expected_se, rel=1e-6)

    single = metrics.normal_confidence_interval([4.2])
    assert single.lower == single.upper == pytest.approx(4.2)
    assert single.std_error == 0.0

    w_zero = metrics.wilson_confidence_interval(0, 20)
    w_one = metrics.wilson_confidence_interval(20, 20)
    w_mid = metrics.wilson_confidence_interval(15, 20)
    assert 0.0 <= w_zero.lower <= w_zero.estimate <= w_zero.upper <= 1.0
    assert 0.0 <= w_one.lower <= w_one.estimate <= w_one.upper <= 1.0
    assert 0.0 <= w_mid.lower < w_mid.estimate < w_mid.upper <= 1.0

    with pytest.raises(ValueError):
        metrics.normal_confidence_interval([], confidence=0.95)
    with pytest.raises(ValueError):
        metrics.normal_confidence_interval([1.0, 2.0], confidence=1.0)
    with pytest.raises(ValueError):
        metrics.wilson_confidence_interval(5, 4)


def test_bootstrap_ci_reproducibility_and_paired_metric_ci() -> None:
    vals = [0.8, 0.85, 0.9, 0.75, 0.95, 0.88]
    ci_a = metrics.bootstrap_confidence_interval(vals, confidence=0.95, n_resamples=300, seed=123)
    ci_b = metrics.bootstrap_confidence_interval(vals, confidence=0.95, n_resamples=300, seed=123)
    assert ci_a == ci_b
    assert ci_a.lower <= ci_a.estimate <= ci_a.upper

    y_true = [0, 0, 1, 1, 2, 2, 0, 1, 2, 0]
    y_pred = [0, 0, 1, -1, 2, 0, 0, 1, -1, 0]

    def acc_fn(yt: list[int], yp: list[int]) -> float:
        return metrics.compute_classification_metrics(
            yt, yp, labels=[0, 1, 2], reject_label=-1
        ).accuracy

    paired_a = metrics.bootstrap_metric_ci(
        y_true, y_pred, acc_fn, confidence=0.95, n_resamples=300, seed=7
    )
    paired_b = metrics.bootstrap_metric_ci(
        y_true, y_pred, acc_fn, confidence=0.95, n_resamples=300, seed=7
    )
    assert paired_a == paired_b
    assert 0.0 <= paired_a.lower <= paired_a.estimate <= paired_a.upper <= 1.0
