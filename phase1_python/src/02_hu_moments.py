"""M1 Baseline: Classical Hu Moment Invariants (Phase 1 Python Validation).

Implements scale-, translation-, and rotation-invariant Hu moments (1962)
using Python 3.11+ standard library only so CI and baseline evaluation run
with zero heavyweight dependencies while accepting nested lists, NumPy arrays,
or PyTorch tensors via ``.tolist()``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any


def _to_2d_float_grid(image: Any) -> list[list[float]]:
    """Convert a 2D grayscale or 3D (H, W, C) image into a 2D float grid."""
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


def compute_hu_moments(
    image: Any,
    threshold: float | None = None,
    use_log_transform: bool = True,
    log_eps: float = 1e-30,
    abs_phi7: bool = False,
    op_counter: Any = None,
) -> HuMomentsResult:
    """Compute the 7 classical Hu moment invariants for a 2D/3D image.

    Args:
        image: 2D grayscale or 3D (H, W, C) image as nested sequences or ``.tolist()`` array.
        threshold: Optional binarization threshold (``1.0`` if ``>= threshold`` else ``0.0``).
        use_log_transform: Retained for API parity with ``extract_hu_features``; both
            ``raw_hu`` and ``log_hu`` are populated on ``HuMomentsResult``.
        log_eps: Numerical floor below which ``m00`` or ``|phi_i|`` is treated as zero.
        abs_phi7: If ``True``, take ``abs(phi7)`` before log-transforming for reflection
            invariance.
        op_counter: Optional ``metrics.OpCounter`` instance to record ``O(H*W)`` operations.
    """
    del use_log_transform
    if log_eps <= 0.0:
        raise ValueError(f"log_eps must be positive, got {log_eps}.")

    grid = _to_2d_float_grid(image)
    height = len(grid)
    width = len(grid[0])

    masses: list[list[float]] = []
    m00 = 0.0
    m10 = 0.0
    m01 = 0.0

    for y, row in enumerate(grid):
        mass_row: list[float] = []
        for x, raw_val in enumerate(row):
            if threshold is not None:
                val = 1.0 if raw_val >= threshold else 0.0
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
    threshold: float | None = None,
    use_log_transform: bool = True,
    log_eps: float = 1e-30,
    abs_phi7: bool = False,
    op_counter: Any = None,
) -> tuple[float, ...]:
    """Extract the 7D Hu moment feature vector from an image."""
    result = compute_hu_moments(
        image,
        threshold=threshold,
        use_log_transform=use_log_transform,
        log_eps=log_eps,
        abs_phi7=abs_phi7,
        op_counter=op_counter,
    )
    return result.log_hu if use_log_transform else result.raw_hu
