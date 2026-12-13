"""Shared evaluation harness and confidence-interval utilities for Phase 1.

All latency and memory measurements produced by this module reflect desktop
Python execution only and MUST NOT be reported as Phase 2 STM32H723ZGT6
embedded timings.
"""

from __future__ import annotations

import math
import platform
import random
import statistics
import time
import tracemalloc
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

DESKTOP_TIMING_DOMAIN = "desktop_python_non_embedded"
DESKTOP_TIMING_DISCLAIMER = (
    "Desktop Python timing/memory only; NOT representative of Phase 2 "
    "STM32H723ZGT6 bare-metal C performance."
)
ROBUSTNESS_PERTURBATIONS: tuple[str, ...] = (
    "rotation",
    "noise",
    "illumination",
    "partial_occlusion",
    "motion_blur",
)


def _to_sequence(values: Iterable[Any]) -> list[Any]:
    """Convert sequences, iterables, or array-likes (.tolist()) into a Python list.

    3D/4D image-batch arrays (e.g., ``(N, H, W)`` or ``(N, H, W, 3)``) are unpacked
    along axis 0 into per-image slices rather than nested Python pixel lists.
    """
    if hasattr(values, "tolist"):
        ndim = getattr(values, "ndim", None)
        if isinstance(ndim, int) and ndim >= 3:
            return list(values)
        converted = values.tolist()
        if isinstance(converted, list):
            return converted
        raise ValueError("Expected a 1D array-like sequence, got a scalar.")
    if isinstance(values, (str, bytes)):
        raise TypeError("Expected a sequence of values, not str or bytes.")
    return list(values)


def _validate_confidence(confidence: float) -> float:
    """Validate confidence level in (0, 1) with a representable two-sided quantile."""
    conf = float(confidence)
    if not math.isfinite(conf) or not (0.0 < conf < 1.0):
        raise ValueError(f"confidence must be strictly between 0 and 1, got {confidence!r}.")
    if 0.5 + conf / 2.0 >= 1.0:
        raise ValueError(
            f"confidence {confidence!r} is too close to 1.0 for float64 quantile evaluation."
        )
    return conf


def _percentile(sorted_values: Sequence[float], q: float) -> float:
    """Compute linear-interpolated percentile at quantile q in [0, 1]."""
    if not sorted_values:
        raise ValueError("Cannot compute percentile of an empty sequence.")
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    pos = q * (len(sorted_values) - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return float(sorted_values[lo])
    frac = pos - lo
    return float(sorted_values[lo] + frac * (sorted_values[hi] - sorted_values[lo]))


@dataclass(frozen=True)
class TimingMetadata:
    """Metadata tagging Phase 1 measurements as non-embedded desktop Python."""

    timing_domain: str = DESKTOP_TIMING_DOMAIN
    is_embedded_timing: bool = False
    disclaimer: str = DESKTOP_TIMING_DISCLAIMER
    python_version: str = field(default_factory=platform.python_version)
    platform_name: str = field(default_factory=platform.platform)
    clock_source: str = "time.perf_counter_ns"

    def __post_init__(self) -> None:
        if self.is_embedded_timing:
            raise ValueError(
                "Phase 1 harness cannot mark measurements as embedded timing "
                "(is_embedded_timing must remain False)."
            )
        if self.timing_domain != DESKTOP_TIMING_DOMAIN:
            raise ValueError(
                f"timing_domain must be {DESKTOP_TIMING_DOMAIN!r}, got {self.timing_domain!r}."
            )

    def to_dict(self) -> dict[str, Any]:
        """Serialize metadata to a JSON-compatible dictionary."""
        return {
            "timing_domain": self.timing_domain,
            "is_embedded_timing": self.is_embedded_timing,
            "disclaimer": self.disclaimer,
            "python_version": self.python_version,
            "platform_name": self.platform_name,
            "clock_source": self.clock_source,
        }


def build_desktop_timing_metadata(
    clock_source: str = "time.perf_counter_ns",
) -> TimingMetadata:
    """Create standard non-embedded desktop Python timing metadata."""
    return TimingMetadata(clock_source=clock_source)


@dataclass(frozen=True)
class ConfidenceInterval:
    """Summary estimate with confidence bounds."""

    estimate: float
    lower: float
    upper: float
    confidence: float
    method: str
    n_samples: int
    std_error: float
    n_resamples: int | None = None
    seed: int | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize confidence interval to a JSON-compatible dictionary."""
        return {
            "estimate": self.estimate,
            "lower": self.lower,
            "upper": self.upper,
            "confidence": self.confidence,
            "method": self.method,
            "n_samples": self.n_samples,
            "std_error": self.std_error,
            "n_resamples": self.n_resamples,
            "seed": self.seed,
        }


def normal_confidence_interval(
    values: Iterable[float],
    confidence: float = 0.95,
) -> ConfidenceInterval:
    """Compute a normal-approximation confidence interval for the sample mean."""
    conf = _validate_confidence(confidence)
    seq = [float(v) for v in _to_sequence(values)]
    if not seq:
        raise ValueError("values must not be empty.")
    if any(not math.isfinite(v) for v in seq):
        raise ValueError("values must contain only finite numbers.")

    n = len(seq)
    mean_val = statistics.fmean(seq)
    if n == 1:
        return ConfidenceInterval(
            estimate=mean_val,
            lower=mean_val,
            upper=mean_val,
            confidence=conf,
            method="normal",
            n_samples=1,
            std_error=0.0,
        )

    std_val = statistics.stdev(seq)
    std_err = std_val / math.sqrt(n)
    z = statistics.NormalDist().inv_cdf(0.5 + conf / 2.0)
    margin = z * std_err
    return ConfidenceInterval(
        estimate=mean_val,
        lower=mean_val - margin,
        upper=mean_val + margin,
        confidence=conf,
        method="normal",
        n_samples=n,
        std_error=std_err,
    )


def _betacf(a: float, b: float, x: float) -> float:
    """Evaluate continued fraction for the regularized incomplete beta function."""
    max_iter = 200
    eps = 3.0e-12
    fpmin = 1.0e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _reg_inc_beta(a: float, b: float, x: float) -> float:
    """Compute regularized incomplete beta function I_x(a, b) in pure stdlib."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log(1.0 - x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def _student_t_cdf(t_val: float, df: int) -> float:
    """Compute Student's t cumulative distribution function for t_val >= 0."""
    x = df / (df + t_val * t_val)
    return 1.0 - 0.5 * _reg_inc_beta(df / 2.0, 0.5, x)


def _student_t_critical(df: int, confidence: float) -> float:
    """Compute two-sided Student's t critical value t_{df, 0.5 + confidence/2}."""
    p = 0.5 + confidence / 2.0
    if df == 1:
        return math.tan(math.pi * (p - 0.5))
    if df == 2:
        q = 2.0 * p - 1.0
        return q / math.sqrt(2.0 * p * (1.0 - p))
    lo = statistics.NormalDist().inv_cdf(p)
    hi = max(lo * 2.0, 2.0)
    for _ in range(100):
        if _student_t_cdf(hi, df) >= p:
            break
        hi *= 2.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if _student_t_cdf(mid, df) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _bounded_t_confidence_interval(
    values: Iterable[float],
    confidence: float = 0.95,
    lower_bound: float = 0.0,
    upper_bound: float = 1.0,
    method: str = "normal",
) -> ConfidenceInterval:
    """Compute a finite-sample Student's t CI clamped to [lower_bound, upper_bound]."""
    conf = _validate_confidence(confidence)
    seq = [float(v) for v in _to_sequence(values)]
    if not seq:
        raise ValueError("values must not be empty.")
    if any(not math.isfinite(v) for v in seq):
        raise ValueError("values must contain only finite numbers.")

    n = len(seq)
    mean_val = statistics.fmean(seq)
    if n == 1:
        clamped = min(upper_bound, max(lower_bound, mean_val))
        return ConfidenceInterval(
            estimate=mean_val,
            lower=clamped,
            upper=clamped,
            confidence=conf,
            method=method,
            n_samples=1,
            std_error=0.0,
        )

    std_val = statistics.stdev(seq)
    std_err = std_val / math.sqrt(n)
    t_crit = _student_t_critical(n - 1, conf)
    margin = t_crit * std_err
    return ConfidenceInterval(
        estimate=mean_val,
        lower=max(lower_bound, min(mean_val, mean_val - margin)),
        upper=min(upper_bound, max(mean_val, mean_val + margin)),
        confidence=conf,
        method=method,
        n_samples=n,
        std_error=std_err,
    )


def wilson_confidence_interval(
    successes: int,
    total: int,
    confidence: float = 0.95,
) -> ConfidenceInterval:
    """Compute a Wilson score confidence interval for a binomial proportion."""
    conf = _validate_confidence(confidence)
    if total <= 0:
        raise ValueError(f"total must be positive, got {total}.")
    if successes < 0 or successes > total:
        raise ValueError(f"successes must be in [0, {total}], got {successes}.")

    p_hat = successes / total
    z = statistics.NormalDist().inv_cdf(0.5 + conf / 2.0)
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p_hat + z2 / (2.0 * total)) / denom
    half_width = (z * math.sqrt((p_hat * (1.0 - p_hat) + z2 / (4.0 * total)) / total)) / denom
    lower = 0.0 if successes == 0 else max(0.0, min(p_hat, center - half_width))
    upper = 1.0 if successes == total else min(1.0, max(p_hat, center + half_width))
    std_err = math.sqrt(p_hat * (1.0 - p_hat) / total)
    return ConfidenceInterval(
        estimate=p_hat,
        lower=lower,
        upper=upper,
        confidence=conf,
        method="wilson",
        n_samples=total,
        std_error=std_err,
    )


def bootstrap_confidence_interval(
    values: Iterable[float],
    statistic: Callable[[Sequence[float]], float] | None = None,
    confidence: float = 0.95,
    n_resamples: int = 1000,
    seed: int = 42,
) -> ConfidenceInterval:
    """Compute a deterministic percentile bootstrap confidence interval."""
    conf = _validate_confidence(confidence)
    if n_resamples < 1:
        raise ValueError(f"n_resamples must be >= 1, got {n_resamples}.")
    seq = [float(v) for v in _to_sequence(values)]
    if not seq:
        raise ValueError("values must not be empty.")
    if any(not math.isfinite(v) for v in seq):
        raise ValueError("values must contain only finite numbers.")

    stat_fn = statistic if statistic is not None else statistics.fmean
    estimate = float(stat_fn(seq))
    n = len(seq)
    rng = random.Random(seed)
    boot_stats = [float(stat_fn(rng.choices(seq, k=n))) for _ in range(n_resamples)]
    boot_stats.sort()

    alpha = 1.0 - conf
    lower = _percentile(boot_stats, alpha / 2.0)
    upper = _percentile(boot_stats, 1.0 - alpha / 2.0)
    std_err = statistics.stdev(boot_stats) if len(boot_stats) > 1 else 0.0
    return ConfidenceInterval(
        estimate=estimate,
        lower=lower,
        upper=upper,
        confidence=conf,
        method="bootstrap_percentile",
        n_samples=n,
        std_error=std_err,
        n_resamples=n_resamples,
        seed=seed,
    )


def bootstrap_metric_ci(
    y_true: Iterable[Any],
    y_pred: Iterable[Any],
    metric_fn: Callable[[Sequence[Any], Sequence[Any]], float],
    confidence: float = 0.95,
    n_resamples: int = 1000,
    seed: int = 42,
) -> ConfidenceInterval:
    """Compute a paired bootstrap CI by resampling (y_true, y_pred) pairs."""
    conf = _validate_confidence(confidence)
    if n_resamples < 1:
        raise ValueError(f"n_resamples must be >= 1, got {n_resamples}.")

    true_seq = _to_sequence(y_true)
    pred_seq = _to_sequence(y_pred)
    if not true_seq:
        raise ValueError("y_true and y_pred must not be empty.")
    if len(true_seq) != len(pred_seq):
        raise ValueError(
            f"y_true and y_pred length mismatch: {len(true_seq)} != {len(pred_seq)}."
        )

    estimate = float(metric_fn(true_seq, pred_seq))
    n = len(true_seq)
    indices = list(range(n))
    rng = random.Random(seed)
    boot_stats: list[float] = []
    for _ in range(n_resamples):
        sampled_idx = rng.choices(indices, k=n)
        s_true = [true_seq[i] for i in sampled_idx]
        s_pred = [pred_seq[i] for i in sampled_idx]
        boot_stats.append(float(metric_fn(s_true, s_pred)))

    boot_stats.sort()
    alpha = 1.0 - conf
    lower = _percentile(boot_stats, alpha / 2.0)
    upper = _percentile(boot_stats, 1.0 - alpha / 2.0)
    std_err = statistics.stdev(boot_stats) if len(boot_stats) > 1 else 0.0
    return ConfidenceInterval(
        estimate=estimate,
        lower=lower,
        upper=upper,
        confidence=conf,
        method="bootstrap_percentile_paired",
        n_samples=n,
        std_error=std_err,
        n_resamples=n_resamples,
        seed=seed,
    )


@dataclass(frozen=True)
class ClassMetrics:
    """Per-class precision, recall, F1, and rejection counts."""

    label: Any
    support: int
    tp: int
    fp: int
    fn: int
    rejected: int
    precision: float
    recall: float
    f1: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize per-class metrics to a JSON-compatible dictionary."""
        return {
            "label": self.label,
            "support": self.support,
            "tp": self.tp,
            "fp": self.fp,
            "fn": self.fn,
            "rejected": self.rejected,
            "precision": self.precision,
            "recall": self.recall,
            "f1": self.f1,
        }


@dataclass(frozen=True)
class ClassificationReport:
    """Classification metrics including rejection-aware and selective scores."""

    total_samples: int
    accepted_samples: int
    rejected_samples: int
    rejection_rate: float
    coverage: float
    accuracy: float
    macro_precision: float
    macro_recall: float
    macro_f1: float
    weighted_precision: float
    weighted_recall: float
    weighted_f1: float
    micro_precision: float
    micro_recall: float
    micro_f1: float
    accepted_accuracy: float
    accepted_macro_precision: float
    accepted_macro_recall: float
    accepted_macro_f1: float
    per_class: dict[Any, ClassMetrics]
    confusion_matrix: dict[Any, dict[Any, int]]
    reject_label: Any

    def to_dict(self) -> dict[str, Any]:
        """Serialize classification report with stringified label keys."""
        return {
            "total_samples": self.total_samples,
            "accepted_samples": self.accepted_samples,
            "rejected_samples": self.rejected_samples,
            "rejection_rate": self.rejection_rate,
            "coverage": self.coverage,
            "accuracy": self.accuracy,
            "macro_precision": self.macro_precision,
            "macro_recall": self.macro_recall,
            "macro_f1": self.macro_f1,
            "weighted_precision": self.weighted_precision,
            "weighted_recall": self.weighted_recall,
            "weighted_f1": self.weighted_f1,
            "micro_precision": self.micro_precision,
            "micro_recall": self.micro_recall,
            "micro_f1": self.micro_f1,
            "accepted_accuracy": self.accepted_accuracy,
            "accepted_macro_precision": self.accepted_macro_precision,
            "accepted_macro_recall": self.accepted_macro_recall,
            "accepted_macro_f1": self.accepted_macro_f1,
            "per_class": {str(k): v.to_dict() for k, v in self.per_class.items()},
            "confusion_matrix": {
                str(t): {str(p): count for p, count in row.items()}
                for t, row in self.confusion_matrix.items()
            },
            "reject_label": self.reject_label,
        }


def _safe_div(num: float, den: float, zero_division: float) -> float:
    return num / den if den > 0 else float(zero_division)


def _aggregate_class_scores(
    true_seq: Sequence[Any],
    pred_seq: Sequence[Any],
    label_list: Sequence[Any],
    reject_label: Any,
    zero_division: float,
) -> tuple[
    dict[Any, ClassMetrics],
    float,
    float,
    float,
    float,
    float,
    float,
    float,
    float,
    float,
    float,
]:
    """Compute per-class and aggregate precision/recall/F1 on a sample sequence."""
    per_class: dict[Any, ClassMetrics] = {}
    total_tp = 0
    total_fp = 0
    total_fn = 0

    for label in label_list:
        support = 0
        tp = 0
        fp = 0
        fn = 0
        rejected = 0
        for t, p in zip(true_seq, pred_seq, strict=True):
            is_rejected = reject_label is not None and p == reject_label
            if t == label:
                support += 1
                if is_rejected:
                    rejected += 1
                    fn += 1
                elif p == label:
                    tp += 1
                else:
                    fn += 1
            elif not is_rejected and p == label:
                fp += 1

        precision = _safe_div(tp, tp + fp, zero_division)
        recall = _safe_div(tp, tp + fn, zero_division)
        f1 = (
            (2.0 * precision * recall / (precision + recall))
            if (precision + recall) > 0.0
            else float(zero_division)
        )
        per_class[label] = ClassMetrics(
            label=label,
            support=support,
            tp=tp,
            fp=fp,
            fn=fn,
            rejected=rejected,
            precision=precision,
            recall=recall,
            f1=f1,
        )
        total_tp += tp
        total_fp += fp
        total_fn += fn

    n_classes = len(label_list)
    macro_precision = (
        sum(m.precision for m in per_class.values()) / n_classes
        if n_classes > 0
        else float(zero_division)
    )
    macro_recall = (
        sum(m.recall for m in per_class.values()) / n_classes
        if n_classes > 0
        else float(zero_division)
    )
    macro_f1 = (
        sum(m.f1 for m in per_class.values()) / n_classes
        if n_classes > 0
        else float(zero_division)
    )

    total_support = sum(m.support for m in per_class.values())
    weighted_precision = _safe_div(
        sum(m.precision * m.support for m in per_class.values()),
        total_support,
        zero_division,
    )
    weighted_recall = _safe_div(
        sum(m.recall * m.support for m in per_class.values()),
        total_support,
        zero_division,
    )
    weighted_f1 = _safe_div(
        sum(m.f1 * m.support for m in per_class.values()),
        total_support,
        zero_division,
    )

    micro_precision = _safe_div(total_tp, total_tp + total_fp, zero_division)
    micro_recall = _safe_div(total_tp, total_tp + total_fn, zero_division)
    micro_f1 = (
        (2.0 * micro_precision * micro_recall / (micro_precision + micro_recall))
        if (micro_precision + micro_recall) > 0.0
        else float(zero_division)
    )

    correct = sum(
        1
        for t, p in zip(true_seq, pred_seq, strict=True)
        if t == p and (reject_label is None or p != reject_label)
    )
    accuracy = _safe_div(correct, len(true_seq), zero_division)

    return (
        per_class,
        accuracy,
        macro_precision,
        macro_recall,
        macro_f1,
        weighted_precision,
        weighted_recall,
        weighted_f1,
        micro_precision,
        micro_recall,
        micro_f1,
    )


def compute_classification_metrics(
    y_true: Iterable[Any],
    y_pred: Iterable[Any],
    labels: Iterable[Any] | None = None,
    reject_label: Any = None,
    zero_division: float = 0.0,
) -> ClassificationReport:
    """Compute overall and selective classification metrics with rejection handling."""
    true_seq = _to_sequence(y_true)
    pred_seq = _to_sequence(y_pred)
    if not true_seq:
        raise ValueError("y_true and y_pred must not be empty.")
    if len(true_seq) != len(pred_seq):
        raise ValueError(
            f"y_true and y_pred length mismatch: {len(true_seq)} != {len(pred_seq)}."
        )
    if reject_label is not None and any(t == reject_label for t in true_seq):
        raise ValueError(f"reject_label {reject_label!r} must not appear in y_true.")

    if labels is None:
        ordered: list[Any] = list(dict.fromkeys(true_seq))
        for p in pred_seq:
            if reject_label is not None and p == reject_label:
                continue
            if p not in ordered:
                ordered.append(p)
        label_list = ordered
    else:
        label_list = list(dict.fromkeys(_to_sequence(labels)))
        if not label_list:
            raise ValueError("labels must not be empty when explicitly provided.")
        if reject_label is not None and reject_label in label_list:
            raise ValueError(f"reject_label {reject_label!r} must not be included in labels.")

    total_samples = len(true_seq)
    rejected_indices = [
        i for i, p in enumerate(pred_seq) if reject_label is not None and p == reject_label
    ]
    rejected_samples = len(rejected_indices)
    accepted_samples = total_samples - rejected_samples
    rejection_rate = rejected_samples / total_samples
    coverage = accepted_samples / total_samples

    (
        per_class,
        accuracy,
        macro_precision,
        macro_recall,
        macro_f1,
        weighted_precision,
        weighted_recall,
        weighted_f1,
        micro_precision,
        micro_recall,
        micro_f1,
    ) = _aggregate_class_scores(true_seq, pred_seq, label_list, reject_label, zero_division)

    if accepted_samples == 0:
        acc_accuracy = float(zero_division)
        acc_macro_p = float(zero_division)
        acc_macro_r = float(zero_division)
        acc_macro_f1 = float(zero_division)
    else:
        acc_true = [
            t for t, p in zip(true_seq, pred_seq, strict=True)
            if reject_label is None or p != reject_label
        ]
        acc_pred = [p for p in pred_seq if reject_label is None or p != reject_label]
        acc_present = set(acc_true) | set(acc_pred)
        acc_labels = [lbl for lbl in label_list if lbl in acc_present]
        (
            _,
            acc_accuracy,
            acc_macro_p,
            acc_macro_r,
            acc_macro_f1,
            _,
            _,
            _,
            _,
            _,
            _,
        ) = _aggregate_class_scores(acc_true, acc_pred, acc_labels, reject_label, zero_division)

    pred_columns = list(label_list)
    if reject_label is not None:
        pred_columns.append(reject_label)
    confusion_matrix: dict[Any, dict[Any, int]] = {
        t_lbl: {p_lbl: 0 for p_lbl in pred_columns} for t_lbl in label_list
    }
    for t, p in zip(true_seq, pred_seq, strict=True):
        if t in confusion_matrix and p in confusion_matrix[t]:
            confusion_matrix[t][p] += 1

    return ClassificationReport(
        total_samples=total_samples,
        accepted_samples=accepted_samples,
        rejected_samples=rejected_samples,
        rejection_rate=rejection_rate,
        coverage=coverage,
        accuracy=accuracy,
        macro_precision=macro_precision,
        macro_recall=macro_recall,
        macro_f1=macro_f1,
        weighted_precision=weighted_precision,
        weighted_recall=weighted_recall,
        weighted_f1=weighted_f1,
        micro_precision=micro_precision,
        micro_recall=micro_recall,
        micro_f1=micro_f1,
        accepted_accuracy=acc_accuracy,
        accepted_macro_precision=acc_macro_p,
        accepted_macro_recall=acc_macro_r,
        accepted_macro_f1=acc_macro_f1,
        per_class=per_class,
        confusion_matrix=confusion_matrix,
        reject_label=reject_label,
    )


@dataclass(frozen=True)
class LatencyReport:
    """Desktop Python latency summary in ms/image with confidence interval."""

    mean_ms_per_image: float
    median_ms_per_image: float
    std_ms_per_image: float
    min_ms_per_image: float
    max_ms_per_image: float
    p95_ms_per_image: float
    total_ms: float
    n_images: int
    warmup_runs: int
    repeats: int
    ci_ms_per_image: ConfidenceInterval
    timing_metadata: TimingMetadata

    def to_dict(self) -> dict[str, Any]:
        """Serialize latency report to a JSON-compatible dictionary."""
        return {
            "mean_ms_per_image": self.mean_ms_per_image,
            "median_ms_per_image": self.median_ms_per_image,
            "std_ms_per_image": self.std_ms_per_image,
            "min_ms_per_image": self.min_ms_per_image,
            "max_ms_per_image": self.max_ms_per_image,
            "p95_ms_per_image": self.p95_ms_per_image,
            "total_ms": self.total_ms,
            "n_images": self.n_images,
            "warmup_runs": self.warmup_runs,
            "repeats": self.repeats,
            "ci_ms_per_image": self.ci_ms_per_image.to_dict(),
            "timing_metadata": self.timing_metadata.to_dict(),
        }


def measure_latency(
    fn: Callable[[Any], Any],
    samples: Iterable[Any],
    warmup: int = 1,
    repeats: int = 1,
    confidence: float = 0.95,
    ci_method: str = "normal",
    n_resamples: int = 1000,
    seed: int = 42,
) -> tuple[list[Any], LatencyReport]:
    """Benchmark per-sample desktop Python latency in ms/image.

    Args:
        fn: Callable accepting a single sample and returning a prediction.
        samples: Non-empty iterable of samples.
        warmup: Number of unmeasured warmup invocations before timing.
        repeats: Number of full passes over ``samples`` to time.
        confidence: Confidence level in ``(0, 1)``.
        ci_method: ``"normal"`` or ``"bootstrap"``.
        n_resamples: Bootstrap resamples when ``ci_method == "bootstrap"``.
        seed: Random seed for bootstrap CI.
    """
    sample_seq = _to_sequence(samples)
    if not sample_seq:
        raise ValueError("samples must not be empty.")
    if warmup < 0:
        raise ValueError(f"warmup must be >= 0, got {warmup}.")
    if repeats < 1:
        raise ValueError(f"repeats must be >= 1, got {repeats}.")
    if ci_method not in {"normal", "bootstrap"}:
        raise ValueError(f"Unsupported ci_method {ci_method!r}; use 'normal' or 'bootstrap'.")

    n_images = len(sample_seq)
    for i in range(warmup):
        fn(sample_seq[i % n_images])

    outputs: list[Any] = []
    per_image_runs: list[list[float]] = [[] for _ in range(n_images)]
    total_ms = 0.0
    for rep in range(repeats):
        for img_idx, sample in enumerate(sample_seq):
            start_ns = time.perf_counter_ns()
            result = fn(sample)
            elapsed_ns = time.perf_counter_ns() - start_ns
            elapsed_ms = elapsed_ns / 1_000_000.0
            per_image_runs[img_idx].append(elapsed_ms)
            total_ms += elapsed_ms
            if rep == 0:
                outputs.append(result)

    per_image_ms = [statistics.fmean(runs) for runs in per_image_runs]
    sorted_ms = sorted(per_image_ms)
    mean_ms = statistics.fmean(per_image_ms)
    median_ms = statistics.median(per_image_ms)
    std_ms = statistics.stdev(per_image_ms) if len(per_image_ms) > 1 else 0.0
    if ci_method == "normal":
        ci = normal_confidence_interval(per_image_ms, confidence=confidence)
    else:
        ci = bootstrap_confidence_interval(
            per_image_ms,
            confidence=confidence,
            n_resamples=n_resamples,
            seed=seed,
        )

    report = LatencyReport(
        mean_ms_per_image=mean_ms,
        median_ms_per_image=median_ms,
        std_ms_per_image=std_ms,
        min_ms_per_image=sorted_ms[0],
        max_ms_per_image=sorted_ms[-1],
        p95_ms_per_image=_percentile(sorted_ms, 0.95),
        total_ms=total_ms,
        n_images=n_images,
        warmup_runs=warmup,
        repeats=repeats,
        ci_ms_per_image=ci,
        timing_metadata=build_desktop_timing_metadata("time.perf_counter_ns"),
    )
    return outputs, report


@dataclass(frozen=True)
class ComplexityReport:
    """Operation counts and Big-O complexity annotation."""

    flops: int
    int_ops: int
    comparisons: int
    memory_reads: int
    memory_writes: int
    custom_ops: dict[str, int]
    total_ops: int
    n_images: int
    ops_per_image: float
    big_o: str
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Serialize complexity report to a JSON-compatible dictionary."""
        return {
            "flops": self.flops,
            "int_ops": self.int_ops,
            "comparisons": self.comparisons,
            "memory_reads": self.memory_reads,
            "memory_writes": self.memory_writes,
            "custom_ops": dict(self.custom_ops),
            "total_ops": self.total_ops,
            "n_images": self.n_images,
            "ops_per_image": self.ops_per_image,
            "big_o": self.big_o,
            "notes": self.notes,
        }


class OpCounter:
    """Deterministic operation-count hook and context manager for M1-M4."""

    def __init__(
        self,
        big_o: str = "unspecified",
        n_images: int = 0,
        notes: str = "",
    ) -> None:
        if n_images < 0:
            raise ValueError(f"n_images must be >= 0, got {n_images}.")
        self.big_o = big_o
        self.n_images = n_images
        self.notes = notes
        self.flops = 0
        self.int_ops = 0
        self.comparisons = 0
        self.memory_reads = 0
        self.memory_writes = 0
        self.custom_ops: dict[str, int] = {}

    def __enter__(self) -> OpCounter:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        return None

    @staticmethod
    def _validate_non_negative(count: int, name: str) -> int:
        if count < 0:
            raise ValueError(f"{name} must be >= 0, got {count}.")
        return int(count)

    def add_flops(self, count: int = 1) -> None:
        """Increment floating-point operation count."""
        self.flops += self._validate_non_negative(count, "flops")

    def add_int_ops(self, count: int = 1) -> None:
        """Increment integer arithmetic operation count."""
        self.int_ops += self._validate_non_negative(count, "int_ops")

    def add_comparisons(self, count: int = 1) -> None:
        """Increment branch/comparison count."""
        self.comparisons += self._validate_non_negative(count, "comparisons")

    def add_memory_reads(self, count: int = 1) -> None:
        """Increment memory read count."""
        self.memory_reads += self._validate_non_negative(count, "memory_reads")

    def add_memory_writes(self, count: int = 1) -> None:
        """Increment memory write count."""
        self.memory_writes += self._validate_non_negative(count, "memory_writes")

    def add_custom(self, name: str, count: int = 1) -> None:
        """Increment a named custom operation counter."""
        if not name:
            raise ValueError("Custom op name must not be empty.")
        valid = self._validate_non_negative(count, name)
        self.custom_ops[name] = self.custom_ops.get(name, 0) + valid

    def record_image(self, count: int = 1) -> None:
        """Increment number of processed images."""
        self.n_images += self._validate_non_negative(count, "n_images")

    @property
    def total_ops(self) -> int:
        """Total operations accumulated across all categories."""
        return (
            self.flops
            + self.int_ops
            + self.comparisons
            + self.memory_reads
            + self.memory_writes
            + sum(self.custom_ops.values())
        )

    @property
    def ops_per_image(self) -> float:
        """Mean operations per image (0.0 if n_images == 0)."""
        return self.total_ops / self.n_images if self.n_images > 0 else 0.0

    def to_report(self) -> ComplexityReport:
        """Create an immutable ComplexityReport snapshot."""
        return ComplexityReport(
            flops=self.flops,
            int_ops=self.int_ops,
            comparisons=self.comparisons,
            memory_reads=self.memory_reads,
            memory_writes=self.memory_writes,
            custom_ops=dict(self.custom_ops),
            total_ops=self.total_ops,
            n_images=self.n_images,
            ops_per_image=self.ops_per_image,
            big_o=self.big_o,
            notes=self.notes,
        )


def measure_ops(
    fn: Callable[[Any, OpCounter], Any],
    samples: Iterable[Any],
    big_o: str = "unspecified",
    notes: str = "",
) -> tuple[list[Any], ComplexityReport]:
    """Run ``fn(sample, counter)`` across samples and return outputs + ComplexityReport."""
    sample_seq = _to_sequence(samples)
    if not sample_seq:
        raise ValueError("samples must not be empty.")
    counter = OpCounter(big_o=big_o, n_images=len(sample_seq), notes=notes)
    outputs = [fn(sample, counter) for sample in sample_seq]
    return outputs, counter.to_report()


@dataclass(frozen=True)
class MemoryReport:
    """Desktop Python memory footprint in bytes, KB, and MB."""

    current_bytes: int
    peak_bytes: int
    static_bytes: int
    total_peak_bytes: int
    current_kb: float
    peak_kb: float
    static_kb: float
    total_peak_kb: float
    current_mb: float
    peak_mb: float
    static_mb: float
    total_peak_mb: float
    is_embedded_memory: bool
    timing_metadata: TimingMetadata

    def to_dict(self) -> dict[str, Any]:
        """Serialize memory report to a JSON-compatible dictionary."""
        return {
            "current_bytes": self.current_bytes,
            "peak_bytes": self.peak_bytes,
            "static_bytes": self.static_bytes,
            "total_peak_bytes": self.total_peak_bytes,
            "current_kb": self.current_kb,
            "peak_kb": self.peak_kb,
            "static_kb": self.static_kb,
            "total_peak_kb": self.total_peak_kb,
            "current_mb": self.current_mb,
            "peak_mb": self.peak_mb,
            "static_mb": self.static_mb,
            "total_peak_mb": self.total_peak_mb,
            "is_embedded_memory": self.is_embedded_memory,
            "timing_metadata": self.timing_metadata.to_dict(),
        }


def measure_memory(
    fn: Callable[[], Any],
    static_bytes: int = 0,
) -> tuple[Any, MemoryReport]:
    """Measure Python heap allocations via tracemalloc plus optional static footprint."""
    if static_bytes < 0:
        raise ValueError(f"static_bytes must be >= 0, got {static_bytes}.")

    was_tracing = tracemalloc.is_tracing()
    before_cur = 0
    if was_tracing:
        tracemalloc.reset_peak()
        before_cur, _ = tracemalloc.get_traced_memory()
    else:
        tracemalloc.start()

    try:
        result = fn()
        after_cur, after_peak = tracemalloc.get_traced_memory()
    finally:
        if not was_tracing:
            tracemalloc.stop()

    current_bytes = max(0, after_cur - before_cur) if was_tracing else after_cur
    peak_bytes = max(current_bytes, after_peak - before_cur) if was_tracing else after_peak
    total_peak_bytes = peak_bytes + static_bytes

    kb = 1024.0
    mb = 1024.0 * 1024.0
    report = MemoryReport(
        current_bytes=current_bytes,
        peak_bytes=peak_bytes,
        static_bytes=static_bytes,
        total_peak_bytes=total_peak_bytes,
        current_kb=current_bytes / kb,
        peak_kb=peak_bytes / kb,
        static_kb=static_bytes / kb,
        total_peak_kb=total_peak_bytes / kb,
        current_mb=current_bytes / mb,
        peak_mb=peak_bytes / mb,
        static_mb=static_bytes / mb,
        total_peak_mb=total_peak_bytes / mb,
        is_embedded_memory=False,
        timing_metadata=build_desktop_timing_metadata("tracemalloc"),
    )
    return result, report


@dataclass(frozen=True)
class ResolutionPoint:
    """Performance and resource measurements at a single image resolution."""

    height: int
    width: int
    pixel_count: int
    accuracy: float
    macro_f1: float
    rejection_rate: float
    mean_ms_per_image: float
    ops_per_image: float | None = None
    total_peak_mb: float | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize resolution point to a JSON-compatible dictionary."""
        return {
            "height": self.height,
            "width": self.width,
            "pixel_count": self.pixel_count,
            "accuracy": self.accuracy,
            "macro_f1": self.macro_f1,
            "rejection_rate": self.rejection_rate,
            "mean_ms_per_image": self.mean_ms_per_image,
            "ops_per_image": self.ops_per_image,
            "total_peak_mb": self.total_peak_mb,
        }


@dataclass(frozen=True)
class ResolutionScalabilityReport:
    """Scalability profile across image resolutions with empirical log-log exponents."""

    points: tuple[ResolutionPoint, ...]
    latency_scaling_exponent: float | None
    ops_scaling_exponent: float | None
    timing_metadata: TimingMetadata

    def to_dict(self) -> dict[str, Any]:
        """Serialize scalability report to a JSON-compatible dictionary."""
        return {
            "points": [p.to_dict() for p in self.points],
            "latency_scaling_exponent": self.latency_scaling_exponent,
            "ops_scaling_exponent": self.ops_scaling_exponent,
            "timing_metadata": self.timing_metadata.to_dict(),
        }


def _log_log_slope(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    """Compute OLS slope of log(y) against log(x) if well-defined."""
    if len(xs) < 2 or len(xs) != len(ys):
        return None
    if any(not math.isfinite(x) or x <= 0.0 for x in xs) or any(
        not math.isfinite(y) or y <= 0.0 for y in ys
    ):
        return None
    log_x = [math.log(x) for x in xs]
    log_y = [math.log(y) for y in ys]
    mean_x = statistics.fmean(log_x)
    mean_y = statistics.fmean(log_y)
    denom = sum((x - mean_x) ** 2 for x in log_x)
    if denom <= 0.0:
        return None
    numer = sum((x - mean_x) * (y - mean_y) for x, y in zip(log_x, log_y, strict=True))
    return numer / denom


def evaluate_resolution_scalability(
    resolution_results: Iterable[ResolutionPoint],
    timing_metadata: TimingMetadata | None = None,
) -> ResolutionScalabilityReport:
    """Aggregate ResolutionPoint metrics and compute empirical scaling exponents."""
    pts = sorted(
        list(resolution_results),
        key=lambda p: (p.pixel_count, p.height, p.width),
    )
    if not pts:
        raise ValueError("resolution_results must not be empty.")
    for p in pts:
        if p.height <= 0 or p.width <= 0 or p.pixel_count <= 0:
            raise ValueError(
                f"Resolution dimensions must be positive, got {p.height}x{p.width}."
            )

    pixels = [float(p.pixel_count) for p in pts]
    latencies = [float(p.mean_ms_per_image) for p in pts]
    latency_exp = _log_log_slope(pixels, latencies)

    ops_exp: float | None = None
    if all(p.ops_per_image is not None for p in pts):
        ops_vals = [float(p.ops_per_image) for p in pts if p.ops_per_image is not None]
        ops_exp = _log_log_slope(pixels, ops_vals)

    meta = timing_metadata if timing_metadata is not None else build_desktop_timing_metadata()
    return ResolutionScalabilityReport(
        points=tuple(pts),
        latency_scaling_exponent=latency_exp,
        ops_scaling_exponent=ops_exp,
        timing_metadata=meta,
    )


def benchmark_resolution_scalability(
    resolutions: Iterable[tuple[int, int]],
    evaluate_fn: Callable[
        [int, int],
        tuple[
            Iterable[Any],
            Iterable[Any],
            LatencyReport,
            ComplexityReport | None,
            MemoryReport | None,
        ],
    ],
    labels: Iterable[Any] | None = None,
    reject_label: Any = None,
) -> ResolutionScalabilityReport:
    """Evaluate a callable across multiple (height, width) resolutions."""
    res_list = list(resolutions)
    if not res_list:
        raise ValueError("resolutions must not be empty.")

    points: list[ResolutionPoint] = []
    last_timing_meta: TimingMetadata | None = None
    for height, width in res_list:
        y_true, y_pred, latency_rep, complexity_rep, memory_rep = evaluate_fn(height, width)
        cls_rep = compute_classification_metrics(
            y_true,
            y_pred,
            labels=labels,
            reject_label=reject_label,
        )
        points.append(
            ResolutionPoint(
                height=height,
                width=width,
                pixel_count=height * width,
                accuracy=cls_rep.accuracy,
                macro_f1=cls_rep.macro_f1,
                rejection_rate=cls_rep.rejection_rate,
                mean_ms_per_image=latency_rep.mean_ms_per_image,
                ops_per_image=complexity_rep.ops_per_image if complexity_rep else None,
                total_peak_mb=memory_rep.total_peak_mb if memory_rep else None,
            )
        )
        last_timing_meta = latency_rep.timing_metadata

    return evaluate_resolution_scalability(points, timing_metadata=last_timing_meta)


@dataclass(frozen=True)
class RobustnessPoint:
    """Single severity level on a robustness curve with confidence intervals."""

    level: float | int | str
    accuracy: ConfidenceInterval
    accepted_accuracy: ConfidenceInterval
    macro_f1: ConfidenceInterval
    rejection_rate: ConfidenceInterval
    n_samples: int
    n_trials: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize robustness point to a JSON-compatible dictionary."""
        return {
            "level": self.level,
            "accuracy": self.accuracy.to_dict(),
            "accepted_accuracy": self.accepted_accuracy.to_dict(),
            "macro_f1": self.macro_f1.to_dict(),
            "rejection_rate": self.rejection_rate.to_dict(),
            "n_samples": self.n_samples,
            "n_trials": self.n_trials,
        }


@dataclass(frozen=True)
class RobustnessCurveReport:
    """Robustness curve summary across perturbation severity levels."""

    perturbation: str
    points: tuple[RobustnessPoint, ...]
    baseline_level: float | int | str
    mean_accuracy: float
    max_accuracy_drop: float
    auc_accuracy: float | None

    def to_dict(self) -> dict[str, Any]:
        """Serialize robustness curve report to a JSON-compatible dictionary."""
        return {
            "perturbation": self.perturbation,
            "points": [p.to_dict() for p in self.points],
            "baseline_level": self.baseline_level,
            "mean_accuracy": self.mean_accuracy,
            "max_accuracy_drop": self.max_accuracy_drop,
            "auc_accuracy": self.auc_accuracy,
        }


def _is_numeric_level(level: Any) -> bool:
    return (
        isinstance(level, (int, float))
        and not isinstance(level, bool)
        and math.isfinite(float(level))
    )


def _is_seq_like(obj: Any) -> bool:
    return hasattr(obj, "tolist") or (
        isinstance(obj, Sequence) and not isinstance(obj, (str, bytes))
    )


def _is_prediction_pair(obj: Any) -> bool:
    return (
        isinstance(obj, Sequence)
        and not isinstance(obj, (str, bytes))
        and len(obj) == 2
        and _is_seq_like(obj[0])
        and _is_seq_like(obj[1])
    )


def _normalize_level_entries(
    level_predictions: (
        Mapping[Any, Any] | Iterable[tuple[Any, Any, Any]] | Iterable[tuple[Any, Sequence[Any]]]
    ),
) -> list[tuple[Any, list[tuple[Sequence[Any], Sequence[Any]]]]]:
    """Normalize single-split or multi-trial robustness inputs per severity level."""
    raw_items: list[tuple[Any, Any]] = []
    if isinstance(level_predictions, Mapping):
        raw_items = list(level_predictions.items())
    else:
        for entry in level_predictions:
            if len(entry) == 3:
                lvl, yt, yp = entry
                raw_items.append((lvl, (yt, yp)))
            elif len(entry) == 2:
                lvl, trials = entry
                raw_items.append((lvl, trials))
            else:
                raise ValueError(
                    "Each level_predictions entry must be (level, y_true, y_pred) "
                    "or (level, trials)."
                )

    if not raw_items:
        raise ValueError("level_predictions must not be empty.")

    normalized: list[tuple[Any, list[tuple[Sequence[Any], Sequence[Any]]]]] = []
    seen_levels: set[Any] = set()
    for lvl, payload in raw_items:
        if isinstance(lvl, float) and not math.isfinite(lvl):
            raise ValueError(f"Perturbation level must be finite, got {lvl!r}.")
        level_key: Any = float(lvl) if _is_numeric_level(lvl) else lvl
        if level_key in seen_levels:
            raise ValueError(f"Duplicate perturbation level {lvl!r} in level_predictions.")
        seen_levels.add(level_key)
        if _is_prediction_pair(payload) and not (
            _is_prediction_pair(payload[0]) and _is_prediction_pair(payload[1])
        ):
            yt_seq = _to_sequence(payload[0])
            yp_seq = _to_sequence(payload[1])
            normalized.append((lvl, [(yt_seq, yp_seq)]))
        else:
            trials = [(_to_sequence(yt), _to_sequence(yp)) for yt, yp in payload]
            if not trials:
                raise ValueError(f"Trials for perturbation level {lvl!r} must not be empty.")
            normalized.append((lvl, trials))

    if all(_is_numeric_level(lvl) for lvl, _ in normalized):
        normalized.sort(key=lambda item: float(item[0]))
    return normalized


def _bootstrap_selective_accuracy_ci(
    y_true: Sequence[Any],
    y_pred: Sequence[Any],
    labels: Sequence[Any] | None,
    reject_label: Any,
    confidence: float,
    n_resamples: int,
    seed: int,
    max_redraws_per_replicate: int = 64,
) -> ConfidenceInterval:
    """Compute paired bootstrap CI for accepted_accuracy conditioned on >=1 accepted sample."""
    conf = _validate_confidence(confidence)
    if n_resamples < 1:
        raise ValueError(f"n_resamples must be >= 1, got {n_resamples}.")

    base_rep = compute_classification_metrics(
        y_true, y_pred, labels=labels, reject_label=reject_label
    )
    estimate = base_rep.accepted_accuracy
    n = len(y_true)
    if base_rep.accepted_samples == 0:
        return ConfidenceInterval(
            estimate=estimate,
            lower=estimate,
            upper=estimate,
            confidence=conf,
            method="bootstrap_percentile_paired",
            n_samples=0,
            std_error=0.0,
            n_resamples=n_resamples,
            seed=seed,
        )

    indices = list(range(n))
    is_accepted = [reject_label is None or p != reject_label for p in y_pred]
    rng = random.Random(seed)
    boot_stats: list[float] = []
    for _ in range(n_resamples):
        chosen: list[int] | None = None
        for _attempt in range(max_redraws_per_replicate):
            candidate = rng.choices(indices, k=n)
            if any(is_accepted[i] for i in candidate):
                chosen = candidate
                break
        if chosen is None:
            continue
        acc_correct = 0
        acc_total = 0
        for i in chosen:
            if is_accepted[i]:
                acc_total += 1
                if y_true[i] == y_pred[i]:
                    acc_correct += 1
        boot_stats.append(acc_correct / acc_total)

    if not boot_stats:
        boot_stats = [estimate]
    boot_stats.sort()
    alpha = 1.0 - conf
    lower = _percentile(boot_stats, alpha / 2.0)
    upper = _percentile(boot_stats, 1.0 - alpha / 2.0)
    std_err = statistics.stdev(boot_stats) if len(boot_stats) > 1 else 0.0
    return ConfidenceInterval(
        estimate=estimate,
        lower=lower,
        upper=upper,
        confidence=conf,
        method="bootstrap_percentile_paired",
        n_samples=base_rep.accepted_samples,
        std_error=std_err,
        n_resamples=len(boot_stats),
        seed=seed,
    )


def evaluate_robustness_curve(
    perturbation: str,
    level_predictions: (
        Mapping[Any, Any] | Iterable[tuple[Any, Any, Any]] | Iterable[tuple[Any, Sequence[Any]]]
    ),
    labels: Iterable[Any] | None = None,
    reject_label: Any = None,
    confidence: float = 0.95,
    ci_method: str = "bootstrap",
    n_resamples: int = 1000,
    seed: int = 42,
) -> RobustnessCurveReport:
    """Compute robustness curve metrics and confidence intervals across severity levels."""
    if not perturbation or not isinstance(perturbation, str):
        raise ValueError("perturbation must be a non-empty string.")
    if ci_method not in {"bootstrap", "normal"}:
        raise ValueError(f"Unsupported ci_method {ci_method!r}; use 'bootstrap' or 'normal'.")

    conf = _validate_confidence(confidence)
    normalized = _normalize_level_entries(level_predictions)
    points: list[RobustnessPoint] = []
    label_seq = list(dict.fromkeys(_to_sequence(labels))) if labels is not None else None

    for idx, (level, trials) in enumerate(normalized):
        if len(trials) == 1:
            y_true, y_pred = trials[0]
            level_seed = seed + idx

            def _macro_f1(yt: Sequence[Any], yp: Sequence[Any]) -> float:
                return compute_classification_metrics(
                    yt, yp, labels=label_seq, reject_label=reject_label
                ).macro_f1

            if ci_method == "normal":
                rep = compute_classification_metrics(
                    y_true, y_pred, labels=label_seq, reject_label=reject_label
                )
                n_correct = sum(
                    1
                    for t, p in zip(y_true, y_pred, strict=True)
                    if t == p and (reject_label is None or p != reject_label)
                )
                acc_ci = wilson_confidence_interval(
                    n_correct, rep.total_samples, confidence=conf
                )
                rej_ci = wilson_confidence_interval(
                    rep.rejected_samples, rep.total_samples, confidence=conf
                )
                if rep.accepted_samples > 0:
                    acc_sel_ci = wilson_confidence_interval(
                        n_correct, rep.accepted_samples, confidence=conf
                    )
                else:
                    acc_sel_ci = ConfidenceInterval(
                        estimate=rep.accepted_accuracy,
                        lower=rep.accepted_accuracy,
                        upper=rep.accepted_accuracy,
                        confidence=conf,
                        method="wilson",
                        n_samples=0,
                        std_error=0.0,
                    )
                boot_f1 = bootstrap_metric_ci(
                    y_true,
                    y_pred,
                    _macro_f1,
                    confidence=conf,
                    n_resamples=n_resamples,
                    seed=level_seed,
                )
                z = statistics.NormalDist().inv_cdf(0.5 + conf / 2.0)
                margin_f1 = z * boot_f1.std_error
                f1_ci = ConfidenceInterval(
                    estimate=boot_f1.estimate,
                    lower=max(0.0, boot_f1.estimate - margin_f1),
                    upper=min(1.0, boot_f1.estimate + margin_f1),
                    confidence=conf,
                    method="normal",
                    n_samples=rep.total_samples,
                    std_error=boot_f1.std_error,
                    n_resamples=n_resamples,
                    seed=level_seed,
                )
            else:
                def _acc(yt: Sequence[Any], yp: Sequence[Any]) -> float:
                    return compute_classification_metrics(
                        yt, yp, labels=label_seq, reject_label=reject_label
                    ).accuracy

                def _rej(yt: Sequence[Any], yp: Sequence[Any]) -> float:
                    return compute_classification_metrics(
                        yt, yp, labels=label_seq, reject_label=reject_label
                    ).rejection_rate

                acc_ci = bootstrap_metric_ci(
                    y_true,
                    y_pred,
                    _acc,
                    confidence=conf,
                    n_resamples=n_resamples,
                    seed=level_seed,
                )
                acc_sel_ci = _bootstrap_selective_accuracy_ci(
                    y_true,
                    y_pred,
                    labels=label_seq,
                    reject_label=reject_label,
                    confidence=conf,
                    n_resamples=n_resamples,
                    seed=level_seed,
                )
                f1_ci = bootstrap_metric_ci(
                    y_true,
                    y_pred,
                    _macro_f1,
                    confidence=conf,
                    n_resamples=n_resamples,
                    seed=level_seed,
                )
                rej_ci = bootstrap_metric_ci(
                    y_true,
                    y_pred,
                    _rej,
                    confidence=conf,
                    n_resamples=n_resamples,
                    seed=level_seed,
                )
            n_samples = len(y_true)
        else:
            reports = [
                compute_classification_metrics(
                    yt, yp, labels=label_seq, reject_label=reject_label
                )
                for yt, yp in trials
            ]
            accs = [r.accuracy for r in reports]
            sel_accs = [r.accepted_accuracy for r in reports]
            f1s = [r.macro_f1 for r in reports]
            rejs = [r.rejection_rate for r in reports]
            if ci_method == "normal":
                acc_ci = _bounded_t_confidence_interval(accs, confidence=conf)
                acc_sel_ci = _bounded_t_confidence_interval(sel_accs, confidence=conf)
                f1_ci = _bounded_t_confidence_interval(f1s, confidence=conf)
                rej_ci = _bounded_t_confidence_interval(rejs, confidence=conf)
            else:
                level_seed = seed + idx
                acc_ci = bootstrap_confidence_interval(
                    accs, confidence=conf, n_resamples=n_resamples, seed=level_seed
                )
                acc_sel_ci = bootstrap_confidence_interval(
                    sel_accs, confidence=conf, n_resamples=n_resamples, seed=level_seed
                )
                f1_ci = bootstrap_confidence_interval(
                    f1s, confidence=conf, n_resamples=n_resamples, seed=level_seed
                )
                rej_ci = bootstrap_confidence_interval(
                    rejs, confidence=conf, n_resamples=n_resamples, seed=level_seed
                )
            n_samples = sum(r.total_samples for r in reports)

        points.append(
            RobustnessPoint(
                level=level,
                accuracy=acc_ci,
                accepted_accuracy=acc_sel_ci,
                macro_f1=f1_ci,
                rejection_rate=rej_ci,
                n_samples=n_samples,
                n_trials=len(trials),
            )
        )

    baseline_level = points[0].level
    baseline_acc = points[0].accuracy.estimate
    mean_acc = statistics.fmean(p.accuracy.estimate for p in points)
    max_drop = max(0.0, baseline_acc - min(p.accuracy.estimate for p in points))

    auc_accuracy: float | None = None
    if len(points) >= 2 and all(_is_numeric_level(p.level) for p in points):
        xs = [float(p.level) for p in points]
        ys = [p.accuracy.estimate for p in points]
        span = xs[-1] - xs[0]
        if span > 0.0:
            area = sum(
                0.5 * (ys[i] + ys[i + 1]) * (xs[i + 1] - xs[i]) for i in range(len(xs) - 1)
            )
            auc_accuracy = area / span

    return RobustnessCurveReport(
        perturbation=perturbation,
        points=tuple(points),
        baseline_level=baseline_level,
        mean_accuracy=mean_acc,
        max_accuracy_drop=max_drop,
        auc_accuracy=auc_accuracy,
    )


@dataclass(frozen=True)
class EvaluationReport:
    """Unified Phase 1 evaluation report across all 13 metrics and CIs."""

    method_id: str
    dataset_name: str
    classification: ClassificationReport
    classification_cis: dict[str, ConfidenceInterval]
    latency: LatencyReport | None
    complexity: ComplexityReport | None
    memory: MemoryReport | None
    resolution_scalability: ResolutionScalabilityReport | None
    robustness_curves: dict[str, RobustnessCurveReport]
    timing_metadata: TimingMetadata

    def to_dict(self) -> dict[str, Any]:
        """Serialize the complete evaluation report to JSON-compatible primitives."""
        return {
            "method_id": self.method_id,
            "dataset_name": self.dataset_name,
            "classification": self.classification.to_dict(),
            "classification_cis": {k: v.to_dict() for k, v in self.classification_cis.items()},
            "latency": self.latency.to_dict() if self.latency is not None else None,
            "complexity": self.complexity.to_dict() if self.complexity is not None else None,
            "memory": self.memory.to_dict() if self.memory is not None else None,
            "resolution_scalability": (
                self.resolution_scalability.to_dict()
                if self.resolution_scalability is not None
                else None
            ),
            "robustness_curves": {k: v.to_dict() for k, v in self.robustness_curves.items()},
            "timing_metadata": self.timing_metadata.to_dict(),
        }


def build_evaluation_report(
    method_id: str,
    dataset_name: str,
    y_true: Iterable[Any],
    y_pred: Iterable[Any],
    labels: Iterable[Any] | None = None,
    reject_label: Any = None,
    latency: LatencyReport | None = None,
    complexity: ComplexityReport | None = None,
    memory: MemoryReport | None = None,
    resolution_scalability: ResolutionScalabilityReport | None = None,
    robustness_curves: Mapping[str, RobustnessCurveReport] | None = None,
    confidence: float = 0.95,
    n_resamples: int = 1000,
    seed: int = 42,
) -> EvaluationReport:
    """Build a complete EvaluationReport with paired CIs on core metrics."""
    if not method_id:
        raise ValueError("method_id must not be empty.")
    if not dataset_name:
        raise ValueError("dataset_name must not be empty.")

    true_seq = _to_sequence(y_true)
    pred_seq = _to_sequence(y_pred)
    label_seq = list(dict.fromkeys(_to_sequence(labels))) if labels is not None else None

    classification = compute_classification_metrics(
        true_seq,
        pred_seq,
        labels=label_seq,
        reject_label=reject_label,
    )
    classification_cis = {
        "accuracy": bootstrap_metric_ci(
            true_seq,
            pred_seq,
            lambda yt, yp: compute_classification_metrics(
                yt, yp, labels=label_seq, reject_label=reject_label
            ).accuracy,
            confidence=confidence,
            n_resamples=n_resamples,
            seed=seed,
        ),
        "macro_precision": bootstrap_metric_ci(
            true_seq,
            pred_seq,
            lambda yt, yp: compute_classification_metrics(
                yt, yp, labels=label_seq, reject_label=reject_label
            ).macro_precision,
            confidence=confidence,
            n_resamples=n_resamples,
            seed=seed,
        ),
        "macro_recall": bootstrap_metric_ci(
            true_seq,
            pred_seq,
            lambda yt, yp: compute_classification_metrics(
                yt, yp, labels=label_seq, reject_label=reject_label
            ).macro_recall,
            confidence=confidence,
            n_resamples=n_resamples,
            seed=seed,
        ),
        "macro_f1": bootstrap_metric_ci(
            true_seq,
            pred_seq,
            lambda yt, yp: compute_classification_metrics(
                yt, yp, labels=label_seq, reject_label=reject_label
            ).macro_f1,
            confidence=confidence,
            n_resamples=n_resamples,
            seed=seed,
        ),
        "rejection_rate": bootstrap_metric_ci(
            true_seq,
            pred_seq,
            lambda yt, yp: compute_classification_metrics(
                yt, yp, labels=label_seq, reject_label=reject_label
            ).rejection_rate,
            confidence=confidence,
            n_resamples=n_resamples,
            seed=seed,
        ),
    }

    timing_meta = (
        latency.timing_metadata
        if latency is not None
        else build_desktop_timing_metadata()
    )
    return EvaluationReport(
        method_id=method_id,
        dataset_name=dataset_name,
        classification=classification,
        classification_cis=classification_cis,
        latency=latency,
        complexity=complexity,
        memory=memory,
        resolution_scalability=resolution_scalability,
        robustness_curves=dict(robustness_curves) if robustness_curves is not None else {},
        timing_metadata=timing_meta,
    )
