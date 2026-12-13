"""M1 Baseline: Classical Hu Moment Invariants (Phase 1 Python Validation).

Implements scale-, translation-, and rotation-invariant Hu moments (1962)
using Python 3.11+ standard library only so CI and baseline evaluation run
with zero heavyweight dependencies while accepting nested lists, NumPy arrays,
or PyTorch tensors via ``.tolist()``.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import statistics
import sys
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any


def _to_2d_float_grid(image: Any) -> list[list[float]]:
    """Convert a 2D grayscale, 3D (H, W, C), or DatasetSample image into a 2D float grid."""
    if hasattr(image, "image") and hasattr(image, "label"):
        image = image.image
    raw = image.tolist() if hasattr(image, "tolist") else image
    if not isinstance(raw, (list, tuple)) or not raw:
        raise ValueError("image must be a non-empty 2D (or HxWxC) sequence.")

    first_row = raw[0]
    if not isinstance(first_row, (list, tuple)) or not first_row:
        raise ValueError("image rows must be non-empty sequences.")

    width = len(first_row)
    is_multichannel = isinstance(first_row[0], (list, tuple))
    grid: list[list[float]] = []

    for row in raw:
        if not isinstance(row, (list, tuple)) or len(row) != width:
            raise ValueError("image must be rectangular with consistent row lengths.")
        if is_multichannel:
            gray_row: list[float] = []
            for pixel in row:
                if not isinstance(pixel, (list, tuple)) or not pixel:
                    raise ValueError("multichannel pixels must be non-empty channel sequences.")
                channels = min(3, len(pixel))
                gray_val = sum(float(pixel[c]) for c in range(channels)) / channels
                gray_row.append(gray_val)
            grid.append(gray_row)
        else:
            grid.append([float(val) for val in row])

    return grid


@dataclass(frozen=True)
class HuMomentsResult:
    """Computed raw, central, scale-normalized, and Hu moment invariants."""

    m00: float
    centroid: tuple[float, float]
    central_moments: dict[str, float]
    normalized_moments: dict[str, float]
    raw_hu: tuple[float, ...]
    log_hu: tuple[float, ...]
    is_empty: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize result to a JSON-compatible dictionary."""
        return {
            "m00": self.m00,
            "centroid": list(self.centroid),
            "central_moments": dict(self.central_moments),
            "normalized_moments": dict(self.normalized_moments),
            "raw_hu": list(self.raw_hu),
            "log_hu": list(self.log_hu),
            "is_empty": self.is_empty,
        }


def _otsu_threshold(grid: list[list[float]], log_eps: float) -> float | None:
    """Compute global Otsu threshold over a 2D float grid, or None if constant."""
    min_val = math.inf
    max_val = -math.inf
    for row in grid:
        for val in row:
            if val < min_val:
                min_val = val
            if val > max_val:
                max_val = val

    span = max_val - min_val
    if span <= log_eps:
        return None

    bins = 256
    scale = (bins - 1) / span
    hist = [0] * bins
    total_count = 0
    for row in grid:
        for val in row:
            idx = int((val - min_val) * scale)
            if idx < 0:
                idx = 0
            elif idx >= bins:
                idx = bins - 1
            hist[idx] += 1
            total_count += 1

    total_sum = sum(i * c for i, c in enumerate(hist))
    w_bg = 0
    sum_bg = 0.0
    max_var = -1.0
    best_bins: list[int] = []

    for t in range(bins - 1):
        w_bg += hist[t]
        if w_bg == 0:
            continue
        w_fg = total_count - w_bg
        if w_fg == 0:
            break
        sum_bg += t * hist[t]
        mu_bg = sum_bg / w_bg
        mu_fg = (total_sum - sum_bg) / w_fg
        var_between = float(w_bg) * float(w_fg) * (mu_bg - mu_fg) ** 2
        if var_between > max_var + 1e-12:
            max_var = var_between
            best_bins = [t]
        elif abs(var_between - max_var) <= 1e-12:
            best_bins.append(t)

    if not best_bins:
        return None
    avg_bin = sum(best_bins) / len(best_bins)
    return min_val + (avg_bin + 0.5) / scale


def compute_hu_moments(
    image: Any,
    threshold: float | str | None = None,
    use_log_transform: bool = True,
    log_eps: float = 1e-30,
    abs_phi7: bool = False,
    op_counter: Any = None,
    auto_polarity: bool = True,
) -> HuMomentsResult:
    """Compute the 7 classical Hu moment invariants for a 2D/3D image.

    Args:
        image: 2D grayscale, 3D (H, W, C), or ``DatasetSample`` image.
        threshold: Optional binarization mode: numeric threshold (``1.0`` if
            ``>= threshold``), ``"otsu"`` for automatic global Otsu thresholding,
            or ``None`` for non-negative raw intensity weighting.
        use_log_transform: Retained for API parity with ``extract_hu_features``; both
            ``raw_hu`` and ``log_hu`` are populated on ``HuMomentsResult``.
        log_eps: Numerical floor below which ``m00`` or ``|phi_i|`` is treated as zero.
        abs_phi7: If ``True``, take ``abs(phi7)`` before log-transforming for reflection
            invariance.
        op_counter: Optional ``metrics.OpCounter`` instance to record ``O(H*W)`` operations.
        auto_polarity: When ``threshold == "otsu"``, invert foreground mask if the image
            corners are brighter than the Otsu threshold (dark object on light background).
    """
    del use_log_transform
    if log_eps <= 0.0:
        raise ValueError(f"log_eps must be positive, got {log_eps}.")
    if isinstance(threshold, str) and threshold != "otsu":
        raise ValueError(f"Unsupported string threshold {threshold!r}; expected 'otsu'.")

    grid = _to_2d_float_grid(image)
    height = len(grid)
    width = len(grid[0])

    zero_central = {
        "mu20": 0.0,
        "mu11": 0.0,
        "mu02": 0.0,
        "mu30": 0.0,
        "mu21": 0.0,
        "mu12": 0.0,
        "mu03": 0.0,
    }
    zero_norm = {
        "eta20": 0.0,
        "eta11": 0.0,
        "eta02": 0.0,
        "eta30": 0.0,
        "eta21": 0.0,
        "eta12": 0.0,
        "eta03": 0.0,
    }

    otsu_t: float | None = None
    invert_fg = False
    if threshold == "otsu":
        otsu_t = _otsu_threshold(grid, log_eps)
        if op_counter is not None:
            n_pixels = height * width
            op_counter.add_memory_reads(n_pixels)
            op_counter.add_comparisons(2 * n_pixels + 256)
            op_counter.add_flops(2 * n_pixels + 1536)
        if otsu_t is None:
            zeros = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
            return HuMomentsResult(
                m00=0.0,
                centroid=(0.0, 0.0),
                central_moments=zero_central,
                normalized_moments=zero_norm,
                raw_hu=zeros,
                log_hu=zeros,
                is_empty=True,
            )
        corner_mean = (grid[0][0] + grid[0][-1] + grid[-1][0] + grid[-1][-1]) / 4.0
        invert_fg = auto_polarity and (corner_mean > otsu_t)

    masses: list[list[float]] = []
    m00 = 0.0
    m10 = 0.0
    m01 = 0.0

    for y, row in enumerate(grid):
        mass_row: list[float] = []
        for x, raw_val in enumerate(row):
            if threshold == "otsu":
                assert otsu_t is not None
                is_fg = raw_val <= otsu_t if invert_fg else raw_val > otsu_t
                val = 1.0 if is_fg else 0.0
            elif threshold is not None:
                val = 1.0 if raw_val >= float(threshold) else 0.0
            else:
                val = raw_val if raw_val > 0.0 else 0.0
            mass_row.append(val)
            m00 += val
            m10 += x * val
            m01 += y * val
        masses.append(mass_row)

    if op_counter is not None:
        n_pixels = height * width
        op_counter.add_memory_reads(n_pixels)
        op_counter.add_comparisons(n_pixels + 1)
        op_counter.add_flops(5 * n_pixels)

    if m00 <= log_eps:
        zeros = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        return HuMomentsResult(
            m00=0.0,
            centroid=(0.0, 0.0),
            central_moments=zero_central,
            normalized_moments=zero_norm,
            raw_hu=zeros,
            log_hu=zeros,
            is_empty=True,
        )

    x_bar = m10 / m00
    y_bar = m01 / m00

    mu20 = 0.0
    mu11 = 0.0
    mu02 = 0.0
    mu30 = 0.0
    mu21 = 0.0
    mu12 = 0.0
    mu03 = 0.0

    for y, mass_row in enumerate(masses):
        dy = y - y_bar
        dy2 = dy * dy
        for x, val in enumerate(mass_row):
            if val == 0.0:
                continue
            dx = x - x_bar
            dx2 = dx * dx
            mu20 += dx2 * val
            mu11 += dx * dy * val
            mu02 += dy2 * val
            mu30 += dx2 * dx * val
            mu21 += dx2 * dy * val
            mu12 += dx * dy2 * val
            mu03 += dy2 * dy * val

    norm2 = m00 * m00
    norm3 = norm2 * math.sqrt(m00)

    eta20 = mu20 / norm2
    eta11 = mu11 / norm2
    eta02 = mu02 / norm2
    eta30 = mu30 / norm3
    eta21 = mu21 / norm3
    eta12 = mu12 / norm3
    eta03 = mu03 / norm3

    a = eta30 - 3.0 * eta12
    b = 3.0 * eta21 - eta03
    c = eta30 + eta12
    d = eta21 + eta03
    c2 = c * c
    d2 = d * d

    phi1 = eta20 + eta02
    phi2 = (eta20 - eta02) ** 2 + 4.0 * (eta11 * eta11)
    phi3 = a * a + b * b
    phi4 = c2 + d2
    phi5 = a * c * (c2 - 3.0 * d2) + b * d * (3.0 * c2 - d2)
    phi6 = (eta20 - eta02) * (c2 - d2) + 4.0 * eta11 * c * d
    phi7 = b * c * (c2 - 3.0 * d2) - a * d * (3.0 * c2 - d2)

    raw_hu = (phi1, phi2, phi3, phi4, phi5, phi6, phi7)
    log_vals: list[float] = []
    for idx, phi in enumerate(raw_hu):
        target = abs(phi) if (idx == 6 and abs_phi7) else phi
        if abs(target) <= log_eps:
            log_vals.append(0.0)
        else:
            log_vals.append(-math.copysign(1.0, target) * math.log10(abs(target)))

    if op_counter is not None:
        n_pixels = height * width
        op_counter.add_memory_reads(n_pixels)
        op_counter.add_comparisons(n_pixels + 7)
        # 21 flops per non-zero pixel upper-bounded uniformly, plus ~65 constant-time invariant ops
        op_counter.add_flops(21 * n_pixels + 65)

    return HuMomentsResult(
        m00=m00,
        centroid=(x_bar, y_bar),
        central_moments={
            "mu20": mu20,
            "mu11": mu11,
            "mu02": mu02,
            "mu30": mu30,
            "mu21": mu21,
            "mu12": mu12,
            "mu03": mu03,
        },
        normalized_moments={
            "eta20": eta20,
            "eta11": eta11,
            "eta02": eta02,
            "eta30": eta30,
            "eta21": eta21,
            "eta12": eta12,
            "eta03": eta03,
        },
        raw_hu=raw_hu,
        log_hu=tuple(log_vals),
        is_empty=False,
    )


def extract_hu_features(
    image: Any,
    *,
    threshold: float | str | None = None,
    use_log_transform: bool = True,
    log_eps: float = 1e-30,
    abs_phi7: bool = False,
    op_counter: Any = None,
    auto_polarity: bool = True,
) -> tuple[float, ...]:
    """Extract the 7D Hu moment feature vector from an image."""
    result = compute_hu_moments(
        image,
        threshold=threshold,
        use_log_transform=use_log_transform,
        log_eps=log_eps,
        abs_phi7=abs_phi7,
        op_counter=op_counter,
        auto_polarity=auto_polarity,
    )
    return result.log_hu if use_log_transform else result.raw_hu


def _load_metrics_module() -> Any:
    """Load sibling phase1_python/src/metrics.py without requiring package setup."""
    module_name = "ubama_metrics"
    if module_name in sys.modules:
        return sys.modules[module_name]
    metrics_path = Path(__file__).resolve().with_name("metrics.py")
    spec = importlib.util.spec_from_file_location(module_name, metrics_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load shared metrics harness from {metrics_path}.")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


@dataclass(frozen=True)
class HuClassifierConfig:
    """Configuration for the M1 Hu Moments baseline classifier."""

    classifier_type: str = "knn"
    k_neighbors: int = 3
    threshold: float | str | None = "otsu"
    auto_polarity: bool = True
    use_log_transform: bool = True
    abs_phi7: bool = False
    standardize: bool = True
    reject_distance_threshold: float | None = None
    reject_label: Any = None

    def __post_init__(self) -> None:
        if self.classifier_type not in {"knn", "nearest_centroid"}:
            raise ValueError(
                "classifier_type must be 'knn' or 'nearest_centroid', "
                f"got {self.classifier_type!r}."
            )
        if self.k_neighbors < 1:
            raise ValueError(f"k_neighbors must be >= 1, got {self.k_neighbors}.")
        if isinstance(self.threshold, str) and self.threshold != "otsu":
            raise ValueError(
                f"Unsupported string threshold {self.threshold!r}; expected 'otsu'."
            )
        if self.reject_distance_threshold is not None and self.reject_distance_threshold < 0.0:
            raise ValueError(
                "reject_distance_threshold must be >= 0, "
                f"got {self.reject_distance_threshold}."
            )


class HuMomentsClassifier:
    """Deterministic k-NN or nearest-centroid classifier over 7D Hu features."""

    def __init__(self, config: HuClassifierConfig | None = None) -> None:
        self.config = config if config is not None else HuClassifierConfig()
        self._is_fitted = False
        self._feature_means: tuple[float, ...] = (0.0,) * 7
        self._feature_stds: tuple[float, ...] = (1.0,) * 7
        self._classes: tuple[Any, ...] = ()
        self._train_features: list[tuple[float, ...]] = []
        self._train_labels: list[Any] = []
        self._centroids: dict[Any, tuple[float, ...]] = {}

    def _standardize_vector(
        self,
        vec: tuple[float, ...],
        op_counter: Any = None,
    ) -> tuple[float, ...]:
        if not self.config.standardize:
            return vec
        scaled = tuple(
            (v - m) / s
            for v, m, s in zip(vec, self._feature_means, self._feature_stds, strict=True)
        )
        if op_counter is not None:
            op_counter.add_flops(14)
        return scaled

    @staticmethod
    def _sq_euclidean(
        a: tuple[float, ...],
        b: tuple[float, ...],
        op_counter: Any = None,
    ) -> float:
        dist_sq = 0.0
        for x, y in zip(a, b, strict=True):
            diff = x - y
            dist_sq += diff * diff
        if op_counter is not None:
            op_counter.add_flops(21)
        return dist_sq

    def fit(
        self,
        images: Iterable[Any],
        labels: Iterable[Any],
    ) -> HuMomentsClassifier:
        """Fit standardization statistics and prototypes/centroids from training splits."""
        image_list = list(images)
        label_list = (
            labels.tolist() if hasattr(labels, "tolist") else list(labels)
        )
        if not image_list:
            raise ValueError("Training images must not be empty.")
        if len(image_list) != len(label_list):
            raise ValueError(
                f"Training images/labels length mismatch: {len(image_list)} != {len(label_list)}."
            )
        if self.config.reject_label is not None and any(
            lbl == self.config.reject_label for lbl in label_list
        ):
            raise ValueError("Training labels must not contain reject_label.")

        raw_feats = [
            extract_hu_features(
                img,
                threshold=self.config.threshold,
                use_log_transform=self.config.use_log_transform,
                abs_phi7=self.config.abs_phi7,
                auto_polarity=self.config.auto_polarity,
            )
            for img in image_list
        ]

        if self.config.standardize:
            means: list[float] = []
            stds: list[float] = []
            for dim in range(7):
                col = [feat[dim] for feat in raw_feats]
                means.append(statistics.fmean(col))
                std_val = statistics.pstdev(col)
                stds.append(std_val if std_val > 1e-12 else 1.0)
            self._feature_means = tuple(means)
            self._feature_stds = tuple(stds)
        else:
            self._feature_means = (0.0,) * 7
            self._feature_stds = (1.0,) * 7

        scaled_feats = [self._standardize_vector(feat) for feat in raw_feats]
        self._train_features = scaled_feats
        self._train_labels = list(label_list)
        self._classes = tuple(dict.fromkeys(self._train_labels))

        centroids: dict[Any, tuple[float, ...]] = {}
        for cls in self._classes:
            cls_vecs = [
                feat
                for feat, lbl in zip(scaled_feats, self._train_labels, strict=True)
                if lbl == cls
            ]
            centroids[cls] = tuple(
                statistics.fmean(vec[dim] for vec in cls_vecs) for dim in range(7)
            )
        self._centroids = centroids
        self._is_fitted = True
        return self

    def predict_one(self, image: Any, op_counter: Any = None) -> Any:
        """Predict class label (or reject_label) for a single image."""
        if not self._is_fitted:
            raise RuntimeError("HuMomentsClassifier must be fitted before calling predict_one.")

        feat = extract_hu_features(
            image,
            threshold=self.config.threshold,
            use_log_transform=self.config.use_log_transform,
            abs_phi7=self.config.abs_phi7,
            op_counter=op_counter,
            auto_polarity=self.config.auto_polarity,
        )
        vec = self._standardize_vector(feat, op_counter=op_counter)

        if self.config.classifier_type == "nearest_centroid":
            best_label = self._classes[0]
            best_dist_sq = math.inf
            for cls in self._classes:
                dist_sq = self._sq_euclidean(vec, self._centroids[cls], op_counter=op_counter)
                if op_counter is not None:
                    op_counter.add_comparisons(1)
                if dist_sq < best_dist_sq:
                    best_dist_sq = dist_sq
                    best_label = cls
            nearest_dist = math.sqrt(best_dist_sq)
        else:
            dists = [
                (self._sq_euclidean(vec, proto, op_counter=op_counter), idx, lbl)
                for idx, (proto, lbl) in enumerate(
                    zip(self._train_features, self._train_labels, strict=True)
                )
            ]
            dists.sort(key=lambda item: (item[0], item[1]))
            k = min(self.config.k_neighbors, len(dists))
            top_k = dists[:k]
            nearest_dist = math.sqrt(top_k[0][0])

            vote_counts: dict[Any, int] = {}
            dist_sums: dict[Any, float] = {}
            for d_sq, _, lbl in top_k:
                vote_counts[lbl] = vote_counts.get(lbl, 0) + 1
                dist_sums[lbl] = dist_sums.get(lbl, 0.0) + d_sq
            if op_counter is not None:
                op_counter.add_comparisons(len(dists))

            best_label = min(
                vote_counts,
                key=lambda lbl: (-vote_counts[lbl], dist_sums[lbl], self._classes.index(lbl)),
            )

        if self.config.reject_distance_threshold is not None:
            if op_counter is not None:
                op_counter.add_comparisons(1)
            if nearest_dist > self.config.reject_distance_threshold:
                return self.config.reject_label
        return best_label

    def predict(self, images: Iterable[Any], op_counter: Any = None) -> list[Any]:
        """Predict class labels for an iterable of images."""
        return [self.predict_one(img, op_counter=op_counter) for img in images]

    def estimate_static_bytes(self) -> int:
        """Estimate static float64 model footprint in bytes for MemoryReport."""
        if not self._is_fitted:
            return 0
        n_vecs = (
            len(self._centroids)
            if self.config.classifier_type == "nearest_centroid"
            else len(self._train_features)
        )
        # 7 float64s per stored prototype/centroid + mean & std vectors (14 float64s)
        return (n_vecs * 7 + 14) * 8


def _unpack_samples_or_pair(payload: Any) -> tuple[list[Any], list[Any]]:
    """Unpack either a ``(images, labels)`` pair or a sequence of ``DatasetSample``."""
    if (
        isinstance(payload, Sequence)
        and not isinstance(payload, (str, bytes))
        and len(payload) == 2
        and not (hasattr(payload[0], "image") and hasattr(payload[0], "label"))
    ):
        imgs, lbls = payload[0], payload[1]
        img_list = list(imgs)
        lbl_list = lbls.tolist() if hasattr(lbls, "tolist") else list(lbls)
        return img_list, lbl_list

    samples = list(payload)
    if samples and all(hasattr(s, "image") and hasattr(s, "label") for s in samples):
        return [s.image for s in samples], [s.label for s in samples]
    raise ValueError(
        "Expected (images, labels) pair or non-empty sequence of DatasetSample objects."
    )


def evaluate_hu_baseline(
    model: HuMomentsClassifier,
    test_images: Sequence[Any],
    test_labels: Iterable[Any],
    *,
    dataset_name: str = "synthetic",
    labels: Iterable[Any] | None = None,
    resolution_splits: Mapping[tuple[int, int], Any] | None = None,
    robustness_splits: Mapping[str, Mapping[Any, Any]] | None = None,
    warmup: int = 1,
    repeats: int = 1,
    confidence: float = 0.95,
    n_resamples: int = 1000,
    seed: int = 42,
) -> Any:
    """Evaluate a fitted HuMomentsClassifier using the shared 13-metric harness."""
    metrics_mod = _load_metrics_module()
    test_img_list = list(test_images)
    test_lbl_list = (
        test_labels.tolist() if hasattr(test_labels, "tolist") else list(test_labels)
    )
    if not test_img_list:
        raise ValueError("test_images must not be empty.")
    if len(test_img_list) != len(test_lbl_list):
        raise ValueError(
            "test_images/test_labels length mismatch: "
            f"{len(test_img_list)} != {len(test_lbl_list)}."
        )

    y_pred, latency_rep = metrics_mod.measure_latency(
        model.predict_one,
        test_img_list,
        warmup=warmup,
        repeats=repeats,
        confidence=confidence,
        seed=seed,
    )
    _, complexity_rep = metrics_mod.measure_ops(
        lambda img, counter: model.predict_one(img, op_counter=counter),
        test_img_list,
        big_o="O(H*W)",
        notes="M1 Hu Moments: 2-pass pixel moment sums + 7 invariants",
    )
    _, memory_rep = metrics_mod.measure_memory(
        lambda: model.predict(test_img_list),
        static_bytes=model.estimate_static_bytes(),
    )

    res_scalability = None
    if resolution_splits:
        res_points: list[Any] = []
        for (height, width), res_payload in resolution_splits.items():
            res_img_list, res_lbl_list = _unpack_samples_or_pair(res_payload)
            res_pred, res_lat = metrics_mod.measure_latency(
                model.predict_one,
                res_img_list,
                warmup=0,
                repeats=1,
                confidence=confidence,
                seed=seed,
            )
            _, res_ops = metrics_mod.measure_ops(
                lambda img, counter: model.predict_one(img, op_counter=counter),
                res_img_list,
                big_o="O(H*W)",
            )
            _, res_mem = metrics_mod.measure_memory(
                lambda imgs=res_img_list: model.predict(imgs),
                static_bytes=model.estimate_static_bytes(),
            )
            cls_rep = metrics_mod.compute_classification_metrics(
                res_lbl_list,
                res_pred,
                labels=labels,
                reject_label=model.config.reject_label,
            )
            res_points.append(
                metrics_mod.ResolutionPoint(
                    height=height,
                    width=width,
                    pixel_count=height * width,
                    accuracy=cls_rep.accuracy,
                    macro_f1=cls_rep.macro_f1,
                    rejection_rate=cls_rep.rejection_rate,
                    mean_ms_per_image=res_lat.mean_ms_per_image,
                    ops_per_image=res_ops.ops_per_image,
                    total_peak_mb=res_mem.total_peak_mb,
                )
            )
        res_scalability = metrics_mod.evaluate_resolution_scalability(
            res_points,
            timing_metadata=latency_rep.timing_metadata,
        )

    rob_curves: dict[str, Any] = {}
    if robustness_splits:
        for pert, level_map in robustness_splits.items():
            level_preds: dict[Any, tuple[list[Any], list[Any]]] = {}
            for lvl, lvl_payload in level_map.items():
                lvl_img_list, lvl_lbl_list = _unpack_samples_or_pair(lvl_payload)
                lvl_pred = model.predict(lvl_img_list)
                level_preds[lvl] = (lvl_lbl_list, lvl_pred)
            rob_curves[pert] = metrics_mod.evaluate_robustness_curve(
                pert,
                level_preds,
                labels=labels,
                reject_label=model.config.reject_label,
                confidence=confidence,
                n_resamples=n_resamples,
                seed=seed,
            )

    return metrics_mod.build_evaluation_report(
        method_id="M1_HU",
        dataset_name=dataset_name,
        y_true=test_lbl_list,
        y_pred=y_pred,
        labels=labels,
        reject_label=model.config.reject_label,
        latency=latency_rep,
        complexity=complexity_rep,
        memory=memory_rep,
        resolution_scalability=res_scalability,
        robustness_curves=rob_curves,
        confidence=confidence,
        n_resamples=n_resamples,
        seed=seed,
    )


def _get_bundle_field(bundle: Any, name: str, default: Any = None) -> Any:
    if isinstance(bundle, Mapping):
        return bundle.get(name, default)
    return getattr(bundle, name, default)


def evaluate_dataset_split(
    split_bundle: Any,
    config: HuClassifierConfig | None = None,
    *,
    resolution_splits: Mapping[tuple[int, int], Any] | None = None,
    robustness_splits: Mapping[str, Mapping[Any, Any]] | None = None,
    warmup: int = 1,
    repeats: int = 1,
    confidence: float = 0.95,
    n_resamples: int = 1000,
    seed: int = 42,
) -> tuple[HuMomentsClassifier, Any]:
    """Fit and evaluate M1 Hu Moments on a ``DatasetSplit`` or split bundle."""
    if hasattr(split_bundle, "get_images_and_labels"):
        train_images, train_labels = split_bundle.get_images_and_labels("train")
        test_images, test_labels = split_bundle.get_images_and_labels("test")
        dataset_name = getattr(split_bundle, "dataset_name", "synthetic")
        labels = getattr(split_bundle, "labels", None)
    else:
        train_images = _get_bundle_field(split_bundle, "train_images")
        train_labels = _get_bundle_field(split_bundle, "train_labels")
        test_images = _get_bundle_field(split_bundle, "test_images")
        test_labels = _get_bundle_field(split_bundle, "test_labels")
        dataset_name = _get_bundle_field(split_bundle, "dataset_name", "synthetic")
        labels = _get_bundle_field(split_bundle, "labels")
        if (
            train_images is None
            or train_labels is None
            or test_images is None
            or test_labels is None
        ):
            raise ValueError(
                "split_bundle must provide train_images, train_labels, "
                "test_images, and test_labels."
            )

    res_splits = (
        resolution_splits
        if resolution_splits is not None
        else _get_bundle_field(split_bundle, "resolution_splits")
    )
    rob_splits = (
        robustness_splits
        if robustness_splits is not None
        else _get_bundle_field(split_bundle, "robustness_splits")
    )

    classifier = HuMomentsClassifier(config=config).fit(train_images, train_labels)
    report = evaluate_hu_baseline(
        classifier,
        test_images,
        test_labels,
        dataset_name=dataset_name,
        labels=labels,
        resolution_splits=res_splits,
        robustness_splits=rob_splits,
        warmup=warmup,
        repeats=repeats,
        confidence=confidence,
        n_resamples=n_resamples,
        seed=seed,
    )
    return classifier, report


def _load_dataset_prep_module() -> Any:
    """Load sibling phase1_python/src/01_dataset_preparation.py."""
    module_name = "ubama_dataset_preparation"
    if module_name in sys.modules:
        return sys.modules[module_name]
    ds_path = Path(__file__).resolve().with_name("01_dataset_preparation.py")
    spec = importlib.util.spec_from_file_location(module_name, ds_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load dataset preparation module from {ds_path}.")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def main(argv: Sequence[str] | None = None) -> int:
    """Run a quick M1 Hu Moments baseline benchmark on synthetic dataset splits."""
    parser = argparse.ArgumentParser(
        description="Evaluate M1 Hu Moment Invariants baseline on synthetic shapes."
    )
    parser.add_argument("--samples-per-class", type=int, default=10)
    parser.add_argument("--height", type=int, default=64)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--classifier",
        choices=("knn", "nearest_centroid"),
        default="knn",
    )
    parser.add_argument("--k-neighbors", type=int, default=3)
    args = parser.parse_args(argv)

    ds_mod = _load_dataset_prep_module()
    samples = ds_mod.generate_synthetic_dataset(
        samples_per_class=args.samples_per_class,
        resolution=(args.height, args.width),
        grayscale=False,
        seed=args.seed,
    )
    split = ds_mod.stratified_split(samples, seed=args.seed, dataset_name="synthetic")
    cfg = HuClassifierConfig(
        classifier_type=args.classifier,
        k_neighbors=args.k_neighbors,
    )
    _, report = evaluate_dataset_split(
        split,
        config=cfg,
        warmup=1,
        repeats=1,
        n_resamples=100,
        seed=args.seed,
    )
    summary = {
        "method_id": report.method_id,
        "dataset_name": report.dataset_name,
        "accuracy": report.classification.accuracy,
        "macro_f1": report.classification.macro_f1,
        "mean_ms_per_image": report.latency.mean_ms_per_image,
        "ops_per_image": report.complexity.ops_per_image,
        "is_embedded_timing": report.timing_metadata.is_embedded_timing,
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
