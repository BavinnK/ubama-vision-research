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
from collections.abc import Callable, Iterable, Sequence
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
    """Convert sequences, iterables, or array-likes (.tolist()) into a Python list."""
    if hasattr(values, "tolist"):
        converted = values.tolist()
        if isinstance(converted, list):
            return converted
        raise ValueError("Expected a 1D array-like sequence, got a scalar.")
    if isinstance(values, (str, bytes)):
        raise TypeError("Expected a sequence of values, not str or bytes.")
    return list(values)


def _validate_confidence(confidence: float) -> float:
    """Validate confidence level in (0, 1)."""
    conf = float(confidence)
    if not (0.0 < conf < 1.0) or math.isnan(conf):
        raise ValueError(f"confidence must be strictly between 0 and 1, got {confidence!r}.")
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
    lower = max(0.0, center - half_width)
    upper = min(1.0, center + half_width)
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
        ) = _aggregate_class_scores(acc_true, acc_pred, label_list, reject_label, zero_division)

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
