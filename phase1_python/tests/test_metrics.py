"""Unit tests for the shared Phase 1 evaluation and confidence-interval harness."""

from __future__ import annotations

import importlib.util
import json
import math
import random
import sys
import tracemalloc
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


def test_timing_metadata_enforces_non_embedded_guard() -> None:
    meta = metrics.build_desktop_timing_metadata()
    assert meta.is_embedded_timing is False
    assert meta.timing_domain == "desktop_python_non_embedded"
    assert "not representative" in meta.disclaimer.lower()
    assert "stm32" in meta.disclaimer.lower()

    with pytest.raises(ValueError, match="is_embedded_timing"):
        metrics.TimingMetadata(is_embedded_timing=True)
    with pytest.raises(ValueError, match="timing_domain"):
        metrics.TimingMetadata(timing_domain="stm32_embedded")


def test_measure_latency_warmup_repeats_and_ci_modes() -> None:
    calls: list[int] = []

    def predict(x: int) -> int:
        calls.append(x)
        return x * 2

    samples = [1, 2, 3, 4]
    outputs_norm, lat_norm = metrics.measure_latency(
        predict,
        samples,
        warmup=2,
        repeats=3,
        ci_method="normal",
    )
    assert outputs_norm == [2, 4, 6, 8]
    assert len(calls) == 2 + 4 * 3
    assert lat_norm.n_images == 4
    assert lat_norm.warmup_runs == 2
    assert lat_norm.repeats == 3
    assert lat_norm.mean_ms_per_image >= 0.0
    assert lat_norm.p95_ms_per_image >= lat_norm.min_ms_per_image
    assert lat_norm.ci_ms_per_image.method == "normal"
    assert lat_norm.timing_metadata.is_embedded_timing is False

    outputs_boot, lat_boot = metrics.measure_latency(
        predict,
        samples,
        warmup=0,
        repeats=2,
        ci_method="bootstrap",
        n_resamples=100,
        seed=11,
    )
    assert outputs_boot == [2, 4, 6, 8]
    assert lat_boot.ci_ms_per_image.method == "bootstrap_percentile"


def test_op_counter_and_measure_ops() -> None:
    def infer(sample: int, counter: Any) -> int:
        counter.add_flops(10)
        counter.add_int_ops(4)
        counter.add_comparisons(2)
        counter.add_memory_reads(3)
        counter.add_memory_writes(1)
        counter.add_custom("lut_lookup", 5)
        return sample + 1

    outputs, report = metrics.measure_ops(
        infer,
        [10, 20, 30],
        big_o="O(N)",
        notes="linear pixel pass",
    )
    assert outputs == [11, 21, 31]
    assert report.n_images == 3
    assert report.flops == 30
    assert report.int_ops == 12
    assert report.comparisons == 6
    assert report.memory_reads == 9
    assert report.memory_writes == 3
    assert report.custom_ops == {"lut_lookup": 15}
    assert report.total_ops == 75
    assert report.ops_per_image == pytest.approx(25.0)
    assert report.big_o == "O(N)"

    with metrics.OpCounter(big_o="O(1)", n_images=2) as ctx:
        ctx.add_flops(8)
        assert ctx.ops_per_image == pytest.approx(4.0)
        with pytest.raises(ValueError):
            ctx.add_flops(-1)


def test_measure_memory_units_and_tracemalloc_preservation() -> None:
    assert tracemalloc.is_tracing() is False

    def alloc_fn() -> int:
        buf = bytearray(64 * 1024)
        return len(buf)

    res, mem = metrics.measure_memory(alloc_fn, static_bytes=1024)
    assert res == 64 * 1024
    assert tracemalloc.is_tracing() is False
    assert mem.static_bytes == 1024
    assert mem.peak_bytes >= 64 * 1024
    assert mem.total_peak_bytes == mem.peak_bytes + 1024
    assert mem.total_peak_kb == pytest.approx(mem.total_peak_bytes / 1024.0)
    assert mem.total_peak_mb == pytest.approx(mem.total_peak_bytes / (1024.0 * 1024.0))
    assert mem.is_embedded_memory is False
    assert mem.timing_metadata.is_embedded_timing is False

    # When tracemalloc is already active, measure_memory must leave it active
    tracemalloc.start()
    try:
        _, mem_nested = metrics.measure_memory(alloc_fn, static_bytes=512)
        assert tracemalloc.is_tracing() is True
        assert mem_nested.static_bytes == 512
    finally:
        tracemalloc.stop()


def test_resolution_scalability_sorting_and_exponents() -> None:
    # Unsorted resolutions with exact linear scaling in pixel count: exponent ~ 1.0
    pts = [
        metrics.ResolutionPoint(
            height=128,
            width=128,
            pixel_count=128 * 128,
            accuracy=0.95,
            macro_f1=0.94,
            rejection_rate=0.02,
            mean_ms_per_image=4.0,
            ops_per_image=16384.0,
            total_peak_mb=2.0,
        ),
        metrics.ResolutionPoint(
            height=64,
            width=64,
            pixel_count=64 * 64,
            accuracy=0.90,
            macro_f1=0.89,
            rejection_rate=0.05,
            mean_ms_per_image=1.0,
            ops_per_image=4096.0,
            total_peak_mb=0.5,
        ),
        metrics.ResolutionPoint(
            height=256,
            width=256,
            pixel_count=256 * 256,
            accuracy=0.97,
            macro_f1=0.96,
            rejection_rate=0.01,
            mean_ms_per_image=16.0,
            ops_per_image=65536.0,
            total_peak_mb=8.0,
        ),
    ]
    scalability = metrics.evaluate_resolution_scalability(pts)
    assert [p.height for p in scalability.points] == [64, 128, 256]
    assert scalability.latency_scaling_exponent == pytest.approx(1.0, abs=1e-6)
    assert scalability.ops_scaling_exponent == pytest.approx(1.0, abs=1e-6)
    assert scalability.timing_metadata.is_embedded_timing is False

    def eval_res(h: int, w: int) -> tuple[Any, Any, Any, Any, Any]:
        y_t = [0, 1, 0, 1]
        y_p = [0, 1, 0, 1]
        _, lat_rep = metrics.measure_latency(lambda x: x, y_t, warmup=0, repeats=1)
        _, op_rep = metrics.measure_ops(
            lambda x, c: (c.add_flops(h * w), x)[1],
            y_t,
            big_o="O(HW)",
        )
        _, mem_rep = metrics.measure_memory(lambda: [0] * 16)
        return y_t, y_p, lat_rep, op_rep, mem_rep

    bench_scalability = metrics.benchmark_resolution_scalability([(32, 32), (64, 64)], eval_res)
    assert len(bench_scalability.points) == 2
    assert bench_scalability.ops_scaling_exponent == pytest.approx(1.0, abs=1e-6)


def test_robustness_curves_all_perturbations_and_multitrial() -> None:
    assert set(metrics.ROBUSTNESS_PERTURBATIONS) == {
        "rotation",
        "noise",
        "illumination",
        "partial_occlusion",
        "motion_blur",
    }

    for pert in metrics.ROBUSTNESS_PERTURBATIONS:
        curve = metrics.evaluate_robustness_curve(
            perturbation=pert,
            level_predictions={
                0.0: ([0, 1, 0, 1, 0, 1], [0, 1, 0, 1, 0, 1]),
                0.5: ([0, 1, 0, 1, 0, 1], [0, 1, 0, -1, 0, 1]),
                1.0: ([0, 1, 0, 1, 0, 1], [0, 0, 0, -1, 1, 1]),
            },
            labels=[0, 1],
            reject_label=-1,
            n_resamples=100,
            seed=5,
        )
        assert curve.perturbation == pert
        assert [p.level for p in curve.points] == [0.0, 0.5, 1.0]
        assert curve.points[0].accuracy.estimate == pytest.approx(1.0)
        assert curve.points[1].rejection_rate.estimate == pytest.approx(1 / 6)
        assert curve.max_accuracy_drop == pytest.approx(0.5)
        assert curve.auc_accuracy is not None
        assert 0.0 <= curve.auc_accuracy <= 1.0

    # Multi-trial normal CI mode (including 2-trial edge case)
    multi = metrics.evaluate_robustness_curve(
        perturbation="noise",
        level_predictions={
            0.0: [([0, 1, 0, 1], [0, 1, 0, 1]), ([0, 1, 0, 1], [0, 1, 0, 1])],
            0.2: [([0, 1, 0, 1], [0, 1, 0, 0]), ([0, 1, 0, 1], [0, 0, 0, 1])],
        },
        labels=[0, 1],
        ci_method="normal",
    )
    assert multi.points[0].n_trials == 2
    assert multi.points[1].accuracy.method == "normal"
    assert multi.points[1].accuracy.estimate == pytest.approx(0.75)


def test_build_evaluation_report_and_json_roundtrip() -> None:
    y_true = [0, 1, 0, 1, 0, 1]
    samples = [0, 1, 0, 1, 0, 1]
    _, lat = metrics.measure_latency(lambda x: x, samples, warmup=1, repeats=1)
    _, comp = metrics.measure_ops(
        lambda x, c: (c.add_flops(12), x)[1],
        samples,
        big_o="O(1)",
    )
    _, mem = metrics.measure_memory(lambda: [0] * 1024, static_bytes=256)
    rob = metrics.evaluate_robustness_curve(
        "rotation",
        {0: (y_true, y_true), 90: (y_true, [0, 1, 0, -1, 0, 1])},
        labels=[0, 1],
        reject_label=-1,
        n_resamples=80,
    )

    report = metrics.build_evaluation_report(
        method_id="M4_UBAMA",
        dataset_name="synthetic",
        y_true=y_true,
        y_pred=[0, 1, 0, -1, 0, 1],
        labels=[0, 1],
        reject_label=-1,
        latency=lat,
        complexity=comp,
        memory=mem,
        robustness_curves={"rotation": rob},
        n_resamples=80,
        seed=42,
    )

    payload = report.to_dict()
    encoded = json.dumps(payload)
    decoded = json.loads(encoded)
    assert decoded["method_id"] == "M4_UBAMA"
    assert decoded["timing_metadata"]["is_embedded_timing"] is False
    assert decoded["classification"]["rejected_samples"] == 1
    assert "macro_f1" in decoded["classification_cis"]
    assert decoded["memory"]["is_embedded_memory"] is False
    assert "rotation" in decoded["robustness_curves"]


def test_measure_memory_peak_isolation_when_tracemalloc_active() -> None:
    assert tracemalloc.is_tracing() is False
    tracemalloc.start()
    try:
        prior = bytearray(2 * 1024 * 1024)
        del prior

        _, mem_noop = metrics.measure_memory(lambda: 42)
        assert tracemalloc.is_tracing() is True
        assert mem_noop.peak_bytes < 64 * 1024

        def alloc_128k() -> int:
            buf = bytearray(128 * 1024)
            return len(buf)

        res, mem_alloc = metrics.measure_memory(alloc_128k)
        assert res == 128 * 1024
        assert tracemalloc.is_tracing() is True
        assert 128 * 1024 <= mem_alloc.peak_bytes < 512 * 1024
    finally:
        tracemalloc.stop()


def test_measure_latency_ci_sample_size_independent_of_repeats() -> None:
    samples = [1, 2, 3, 4]
    _, lat_norm = metrics.measure_latency(
        lambda x: x + 1,
        samples,
        warmup=1,
        repeats=5,
        ci_method="normal",
    )
    assert lat_norm.n_images == 4
    assert lat_norm.repeats == 5
    assert lat_norm.ci_ms_per_image.n_samples == 4

    _, lat_boot = metrics.measure_latency(
        lambda x: x + 1,
        samples,
        warmup=0,
        repeats=5,
        ci_method="bootstrap",
        n_resamples=80,
        seed=7,
    )
    assert lat_boot.ci_ms_per_image.n_samples == 4


def test_robustness_curve_normal_ci_single_and_multitrial_bounds() -> None:
    # Single-trial ci_method="normal" must use Wilson for proportions & clamped normal for F1
    single = metrics.evaluate_robustness_curve(
        perturbation="noise",
        level_predictions={
            0.0: ([0, 1, 0, 1, 0, 1], [0, 1, 0, 1, 0, 1]),
            0.5: ([0, 1, 0, 1, 0, 1], [0, 0, 0, -1, 1, 1]),
            1.0: ([0, 1, 0, 1], [-1, -1, -1, -1]),
        },
        labels=[0, 1],
        reject_label=-1,
        ci_method="normal",
        n_resamples=80,
        seed=11,
    )
    for pt in single.points:
        assert pt.accuracy.method == "wilson"
        assert pt.accepted_accuracy.method == "wilson"
        assert pt.rejection_rate.method == "wilson"
        assert pt.macro_f1.method == "normal"
        for ci in (pt.accuracy, pt.accepted_accuracy, pt.macro_f1, pt.rejection_rate):
            assert 0.0 <= ci.lower <= ci.estimate <= ci.upper <= 1.0

    # Multi-trial ci_method="normal" clamps to [0, 1] and uses finite-sample Student's t
    multi_small = metrics.evaluate_robustness_curve(
        perturbation="noise",
        level_predictions={0.0: [([0, 1], [0, 1]), ([0, 1], [0, 0])]},
        labels=[0, 1],
        ci_method="normal",
    )
    ci_small = multi_small.points[0].accuracy
    assert ci_small.method == "normal"
    assert 0.0 <= ci_small.lower <= ci_small.estimate <= ci_small.upper <= 1.0

    # 5-trial exact Student's t check (df=4, t_{4, 0.975} ~ 2.776445 > z=1.96)
    trial_accs = [0.80, 0.84, 0.82, 0.86, 0.83]
    bounded_ci = metrics._bounded_t_confidence_interval(trial_accs, confidence=0.95)
    z_ci = metrics.normal_confidence_interval(trial_accs, confidence=0.95)
    assert bounded_ci.upper - bounded_ci.lower > z_ci.upper - z_ci.lower
    assert bounded_ci.upper - bounded_ci.estimate == pytest.approx(
        2.7764451051977987 * bounded_ci.std_error, rel=1e-6
    )
    assert 0.0 <= bounded_ci.lower <= bounded_ci.estimate <= bounded_ci.upper <= 1.0


def test_selective_metrics_class_complete_rejection_and_conditioned_bootstrap() -> None:
    # Class 2 is 100% rejected; all accepted samples (classes 0 & 1) are 100% accurate
    rep = metrics.compute_classification_metrics(
        y_true=[0, 0, 1, 1, 2, 2],
        y_pred=[0, 0, 1, 1, -1, -1],
        labels=[0, 1, 2],
        reject_label=-1,
    )
    assert rep.accepted_accuracy == pytest.approx(1.0)
    assert rep.accepted_macro_precision == pytest.approx(1.0)
    assert rep.accepted_macro_recall == pytest.approx(1.0)
    assert rep.accepted_macro_f1 == pytest.approx(1.0)
    assert rep.macro_f1 == pytest.approx(2.0 / 3.0)

    # High rejection (75%) with 100% accurate accepted sample: conditioned bootstrap stays 1.0
    rob = metrics.evaluate_robustness_curve(
        perturbation="occlusion",
        level_predictions={
            0.5: ([0, 0, 1, 1], [0, -1, -1, -1]),
            1.0: ([0, 0, 1, 1], [-1, -1, -1, -1]),
        },
        labels=[0, 1],
        reject_label=-1,
        ci_method="bootstrap",
        n_resamples=300,
        seed=42,
    )
    high_rej = rob.points[0].accepted_accuracy
    assert high_rej.estimate == pytest.approx(1.0)
    assert high_rej.lower == pytest.approx(1.0)
    assert high_rej.upper == pytest.approx(1.0)

    full_rej = rob.points[1].accepted_accuracy
    assert full_rej.estimate == pytest.approx(0.0)
    assert full_rej.lower == pytest.approx(0.0)
    assert full_rej.upper == pytest.approx(0.0)


def test_non_finite_guards_duplicate_levels_batches_and_global_rng() -> None:
    # Non-finite values in _log_log_slope return None (never NaN)
    for bad_val in (float("nan"), float("inf"), float("-inf")):
        pts = [
            metrics.ResolutionPoint(64, 64, 4096, 0.9, 0.9, 0.0, bad_val, ops_per_image=bad_val),
            metrics.ResolutionPoint(128, 128, 16384, 0.9, 0.9, 0.0, 2.0, ops_per_image=400.0),
        ]
        scal = metrics.evaluate_resolution_scalability(pts)
        assert scal.latency_scaling_exponent is None
        assert scal.ops_scaling_exponent is None

    # Non-finite numeric severity levels rejected
    assert metrics._is_numeric_level(float("nan")) is False
    assert metrics._is_numeric_level(float("inf")) is False
    with pytest.raises(ValueError, match="finite"):
        metrics.evaluate_robustness_curve(
            "noise", {float("nan"): ([0, 1], [0, 1]), 1.0: ([0, 1], [0, 0])}
        )

    # Extreme confidence near 1.0 raises ValueError instead of StatisticsError
    with pytest.raises(ValueError, match="confidence"):
        metrics.normal_confidence_interval([1.0, 2.0], confidence=1.0 - 1e-16)

    # Duplicate severity levels rejected (including int 0 vs float 0.0)
    with pytest.raises(ValueError, match="Duplicate perturbation level"):
        metrics.evaluate_robustness_curve(
            "noise",
            [(0, [0, 1], [0, 1]), (0.0, [0, 1], [0, 0])],
            labels=[0, 1],
            n_resamples=20,
        )

    # 3D/4D image batch array-likes unpack to per-image slices rather than nested lists
    class _Fake3DBatch:
        ndim = 3

        def __init__(self, n: int) -> None:
            self._items = [_FakeArray([i, i + 1]) for i in range(n)]

        def __iter__(self) -> Any:
            return iter(self._items)

        def tolist(self) -> list[Any]:
            raise AssertionError("3D batch should not be converted via .tolist()")

    batch_outs, _ = metrics.measure_latency(
        lambda img: isinstance(img, _FakeArray), _Fake3DBatch(3), warmup=1, repeats=1
    )
    assert batch_outs == [True, True, True]

    try:
        import numpy as np
    except ImportError:
        np = None
    if np is not None:
        arr_batch = np.zeros((3, 8, 8), dtype=np.uint8)
        shapes, _ = metrics.measure_latency(
            lambda img: tuple(img.shape), arr_batch, warmup=1, repeats=1
        )
        assert shapes == [(8, 8), (8, 8), (8, 8)]

    # Global random state must not be mutated by bootstrap CIs
    random.seed(24680)
    state_before = random.getstate()
    _ = metrics.bootstrap_confidence_interval([0.5, 0.7, 0.9], n_resamples=50, seed=99)
    _ = metrics.bootstrap_metric_ci(
        [0, 1, 0, 1], [0, 1, 1, 1], lambda yt, yp: 0.5, n_resamples=50, seed=99
    )
    _ = metrics.evaluate_robustness_curve(
        "noise",
        {0.0: ([0, 1, 0, 1], [0, 1, 0, 1]), 0.2: ([0, 1, 0, 1], [0, -1, 0, 1])},
        labels=[0, 1],
        reject_label=-1,
        n_resamples=50,
        seed=99,
    )
    assert random.getstate() == state_before
