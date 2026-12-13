"""M2 Baseline: Orthogonal Zernike Moments (LUT-ready, Phase 1 Python Validation).

Implements complex Zernike moments over the unit disk with both direct
analytical evaluation and precomputed Flash/RAM-ready lookup tables
(``RadialPolynomialLUT`` and ``ZernikeBasisLUT``) using Python 3.11+ standard
library only while accepting nested lists, 3D (H, W, C) images,
``DatasetSample``, and ``.tolist()`` NumPy/PyTorch arrays.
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


def _extract_mass_grid(
    grid: list[list[float]],
    threshold: float | str | None,
    auto_polarity: bool,
    log_eps: float,
    op_counter: Any = None,
) -> tuple[list[list[float]], bool]:
    """Convert raw 2D grid into non-negative foreground mass grid."""
    if isinstance(threshold, str) and threshold != "otsu":
        raise ValueError(f"Unsupported string threshold {threshold!r}; expected 'otsu'.")

    height = len(grid)
    width = len(grid[0])
    n_pixels = height * width

    otsu_t: float | None = None
    invert_fg = False
    if threshold == "otsu":
        otsu_t = _otsu_threshold(grid, log_eps)
        if op_counter is not None:
            op_counter.add_memory_reads(n_pixels)
            op_counter.add_comparisons(2 * n_pixels + 256)
            op_counter.add_flops(2 * n_pixels + 1536)
        if otsu_t is None:
            return [[0.0] * width for _ in range(height)], True
        corner_mean = (grid[0][0] + grid[0][-1] + grid[-1][0] + grid[-1][-1]) / 4.0
        invert_fg = auto_polarity and (corner_mean > otsu_t)

    masses: list[list[float]] = []
    for row in grid:
        mass_row: list[float] = []
        for raw_val in row:
            if threshold == "otsu":
                assert otsu_t is not None
                is_fg = raw_val <= otsu_t if invert_fg else raw_val > otsu_t
                mass_row.append(1.0 if is_fg else 0.0)
            elif threshold is not None:
                mass_row.append(1.0 if raw_val >= float(threshold) else 0.0)
            else:
                mass_row.append(raw_val if raw_val > 0.0 else 0.0)
        masses.append(mass_row)

    if op_counter is not None:
        op_counter.add_memory_reads(n_pixels)
        op_counter.add_comparisons(n_pixels)

    return masses, False


def zernike_orders(max_order: int) -> tuple[tuple[int, int], ...]:
    """Return all valid non-negative Zernike ``(n, m)`` orders up to ``max_order``."""
    if max_order < 0:
        raise ValueError(f"max_order must be >= 0, got {max_order}.")
    orders: list[tuple[int, int]] = []
    for n in range(max_order + 1):
        for m in range(n + 1):
            if (n - m) % 2 == 0:
                orders.append((n, m))
    return tuple(orders)


def _validate_order_pair(n: int, m: int) -> None:
    if n < 0 or m < 0 or m > n or (n - m) % 2 != 0:
        raise ValueError(
            f"Invalid Zernike order (n={n}, m={m}); require 0 <= m <= n and (n - m) even."
        )


def _radial_coefficients(n: int, m: int) -> tuple[tuple[int, int], ...]:
    """Return exact ``(power, integer_coeff)`` terms for radial polynomial R_{nm}(rho)."""
    _validate_order_pair(n, m)
    half_sum = (n + m) // 2
    half_diff = (n - m) // 2
    terms: list[tuple[int, int]] = []
    for s in range(half_diff + 1):
        sign = -1 if (s % 2 == 1) else 1
        num = math.factorial(n - s)
        den = math.factorial(s) * math.factorial(half_sum - s) * math.factorial(half_diff - s)
        coeff = sign * (num // den)
        power = n - 2 * s
        terms.append((power, coeff))
    return tuple(terms)


def radial_polynomial(n: int, m: int, rho: float) -> float:
    """Evaluate the orthogonal Zernike radial polynomial ``R_{nm}(rho)``."""
    terms = _radial_coefficients(n, m)
    r = float(rho)
    if r < -1e-12 or r > 1.0 + 1e-12:
        raise ValueError(f"rho must lie in [0, 1], got {rho}.")
    r = min(1.0, max(0.0, r))
    total = 0.0
    for power, coeff in terms:
        total += coeff * (r**power if power > 0 else 1.0)
    return total


class RadialPolynomialLUT:
    """Precomputed 1D radial polynomial lookup table ``R_{nm}(rho)`` with linear interp."""

    def __init__(
        self,
        max_order: int = 8,
        n_bins: int = 1024,
        dtype_bytes: int = 8,
    ) -> None:
        if max_order < 0:
            raise ValueError(f"max_order must be >= 0, got {max_order}.")
        if n_bins < 2:
            raise ValueError(f"n_bins must be >= 2, got {n_bins}.")
        if dtype_bytes not in (4, 8):
            raise ValueError(f"dtype_bytes must be 4 or 8, got {dtype_bytes}.")

        self.max_order = max_order
        self.n_bins = n_bins
        self.dtype_bytes = dtype_bytes
        self.orders = zernike_orders(max_order)
        self._terms = {order: _radial_coefficients(*order) for order in self.orders}

        tables: dict[tuple[int, int], tuple[float, ...]] = {}
        denom = float(n_bins - 1)
        for order, terms in self._terms.items():
            vals: list[float] = []
            for i in range(n_bins):
                r = i / denom
                val = 0.0
                for power, coeff in terms:
                    val += coeff * (r**power if power > 0 else 1.0)
                vals.append(val)
            tables[order] = tuple(vals)
        self.tables = tables

    @property
    def nbytes(self) -> int:
        """Estimated Flash/RAM footprint of precomputed radial LUT in bytes."""
        return len(self.orders) * self.n_bins * self.dtype_bytes

    def lookup(self, n: int, m: int, rho: float) -> float:
        """Evaluate ``R_{nm}(rho)`` using linear interpolation in the precomputed table."""
        table = self.tables.get((n, m))
        if table is None:
            raise KeyError(f"Order (n={n}, m={m}) not present in RadialPolynomialLUT.")
        r = min(1.0, max(0.0, float(rho)))
        pos = r * (self.n_bins - 1)
        lo = int(math.floor(pos))
        hi = min(self.n_bins - 1, lo + 1)
        frac = pos - lo
        return table[lo] + frac * (table[hi] - table[lo])


class ZernikeBasisLUT:
    """Precomputed 2D conjugated Zernike basis LUT for fixed ``(height, width)`` grids."""

    def __init__(
        self,
        height: int,
        width: int,
        max_order: int = 8,
        center: tuple[float, float] | None = None,
        radius: float | None = None,
        dtype_bytes: int = 8,
    ) -> None:
        if height <= 0 or width <= 0:
            raise ValueError(f"height and width must be positive, got {(height, width)}.")
        if max_order < 0:
            raise ValueError(f"max_order must be >= 0, got {max_order}.")
        if dtype_bytes not in (4, 8):
            raise ValueError(f"dtype_bytes must be 4 or 8, got {dtype_bytes}.")

        cx, cy = (
            ((width - 1) / 2.0, (height - 1) / 2.0)
            if center is None
            else (float(center[0]), float(center[1]))
        )
        eff_radius = min(height, width) / 2.0 if radius is None else float(radius)
        if eff_radius <= 0.0:
            raise ValueError(f"radius must be positive, got {eff_radius}.")

        self.height = height
        self.width = width
        self.max_order = max_order
        self.center = (cx, cy)
        self.radius = eff_radius
        self.dtype_bytes = dtype_bytes
        self.orders = zernike_orders(max_order)

        coords: list[tuple[int, int]] = []
        rhos: list[float] = []
        thetas: list[float] = []
        for y in range(height):
            ny = (y - cy) / eff_radius
            for x in range(width):
                nx = (x - cx) / eff_radius
                rho_sq = nx * nx + ny * ny
                if rho_sq <= 1.0:
                    coords.append((y, x))
                    rhos.append(math.sqrt(rho_sq))
                    thetas.append(math.atan2(ny, nx))

        self.disk_coords: tuple[tuple[int, int], ...] = tuple(coords)

        unique_n = sorted({n for n, _ in self.orders})
        self.scale_factors: dict[tuple[int, int], float] = {
            (n, m): (n + 1.0) / (math.pi * eff_radius * eff_radius)
            for n, m in self.orders
        }
        del unique_n

        basis_re: dict[tuple[int, int], tuple[float, ...]] = {}
        basis_im: dict[tuple[int, int], tuple[float, ...]] = {}
        for n, m in self.orders:
            terms = _radial_coefficients(n, m)
            re_list: list[float] = []
            im_list: list[float] = []
            for rho, theta in zip(rhos, thetas, strict=True):
                r_val = 0.0
                for power, coeff in terms:
                    r_val += coeff * (rho**power if power > 0 else 1.0)
                angle = m * theta
                re_list.append(r_val * math.cos(angle))
                im_list.append(-r_val * math.sin(angle))
            basis_re[(n, m)] = tuple(re_list)
            basis_im[(n, m)] = tuple(im_list)

        self.basis_re = basis_re
        self.basis_im = basis_im

    @property
    def nbytes(self) -> int:
        """Estimated Flash/RAM footprint of precomputed 2D basis LUT in bytes."""
        coord_bytes = len(self.disk_coords) * 8
        basis_bytes = len(self.orders) * len(self.disk_coords) * 2 * self.dtype_bytes
        return coord_bytes + basis_bytes


def _compute_pose_stats(
    masses: list[list[float]],
    log_eps: float,
) -> tuple[float, float, float, float, bool]:
    """Compute mass m00, centroid (x_bar, y_bar), and RMS radius from mass grid."""
    m00 = 0.0
    m10 = 0.0
    m01 = 0.0
    for y, row in enumerate(masses):
        for x, val in enumerate(row):
            if val == 0.0:
                continue
            m00 += val
            m10 += x * val
            m01 += y * val

    if m00 <= log_eps:
        return 0.0, 0.0, 0.0, 0.0, True

    x_bar = m10 / m00
    y_bar = m01 / m00
    inertia = 0.0
    for y, row in enumerate(masses):
        dy = y - y_bar
        dy2 = dy * dy
        for x, val in enumerate(row):
            if val == 0.0:
                continue
            dx = x - x_bar
            inertia += (dx * dx + dy2) * val

    r_rms = math.sqrt(inertia / m00)
    return m00, x_bar, y_bar, r_rms, False


def _resample_mass_grid_to_lut(
    masses: list[list[float]],
    x_bar: float,
    y_bar: float,
    r_obj: float,
    basis_lut: ZernikeBasisLUT,
) -> list[list[float]]:
    """Resample object around (x_bar, y_bar) with radius r_obj into basis_lut disk."""
    src_h = len(masses)
    src_w = len(masses[0])
    dst_h = basis_lut.height
    dst_w = basis_lut.width
    lut_cx, lut_cy = basis_lut.center
    lut_r = basis_lut.radius
    scale = r_obj / lut_r

    out = [[0.0] * dst_w for _ in range(dst_h)]
    for y, x in basis_lut.disk_coords:
        sx = x_bar + (x - lut_cx) * scale
        sy = y_bar + (y - lut_cy) * scale
        if sx < 0.0 or sx > src_w - 1.0 or sy < 0.0 or sy > src_h - 1.0:
            continue
        x0 = int(math.floor(sx))
        y0 = int(math.floor(sy))
        x1 = min(src_w - 1, x0 + 1)
        y1 = min(src_h - 1, y0 + 1)
        wx = sx - x0
        wy = sy - y0
        top = masses[y0][x0] * (1.0 - wx) + masses[y0][x1] * wx
        bot = masses[y1][x0] * (1.0 - wx) + masses[y1][x1] * wx
        out[y][x] = top * (1.0 - wy) + bot * wy
    return out


@dataclass(frozen=True)
class ZernikeMomentsResult:
    """Computed complex Zernike moments and rotation-invariant magnitudes."""

    max_order: int
    orders: tuple[tuple[int, int], ...]
    moments: dict[tuple[int, int], complex]
    magnitudes: tuple[float, ...]
    centroid: tuple[float, float]
    radius: float
    used_lut: str
    is_empty: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize result to a JSON-compatible dictionary."""
        return {
            "max_order": self.max_order,
            "orders": [list(order) for order in self.orders],
            "moments": {
                f"{n}_{m}": [val.real, val.imag]
                for (n, m), val in self.moments.items()
            },
            "magnitudes": list(self.magnitudes),
            "centroid": list(self.centroid),
            "radius": self.radius,
            "used_lut": self.used_lut,
            "is_empty": self.is_empty,
        }


def compute_zernike_moments(
    image: Any,
    max_order: int = 8,
    *,
    threshold: float | str | None = None,
    auto_polarity: bool = True,
    center: tuple[float, float] | None = None,
    radius: float | None = None,
    normalize_pose: bool = False,
    rms_scale_factor: float = 2.2,
    basis_lut: ZernikeBasisLUT | None = None,
    radial_lut: RadialPolynomialLUT | None = None,
    log_eps: float = 1e-30,
    op_counter: Any = None,
) -> ZernikeMomentsResult:
    """Compute orthogonal Zernike moments up to ``max_order`` on a 2D/3D image."""
    if max_order < 0:
        raise ValueError(f"max_order must be >= 0, got {max_order}.")
    if log_eps <= 0.0:
        raise ValueError(f"log_eps must be positive, got {log_eps}.")
    if rms_scale_factor <= 0.0:
        raise ValueError(f"rms_scale_factor must be positive, got {rms_scale_factor}.")
    if basis_lut is not None and radial_lut is not None:
        raise ValueError("Specify at most one of basis_lut or radial_lut, not both.")

    grid = _to_2d_float_grid(image)
    height = len(grid)
    width = len(grid[0])

    masses, is_const_empty = _extract_mass_grid(
        grid,
        threshold=threshold,
        auto_polarity=auto_polarity,
        log_eps=log_eps,
        op_counter=op_counter,
    )

    orders = zernike_orders(max_order)
    zero_moments = {order: 0j for order in orders}
    zero_mags = (0.0,) * len(orders)

    if is_const_empty:
        return ZernikeMomentsResult(
            max_order=max_order,
            orders=orders,
            moments=zero_moments,
            magnitudes=zero_mags,
            centroid=(0.0, 0.0),
            radius=0.0,
            used_lut=(
                "basis"
                if basis_lut is not None
                else ("radial" if radial_lut is not None else "none")
            ),
            is_empty=True,
        )

    if basis_lut is not None:
        if basis_lut.max_order != max_order:
            raise ValueError(
                f"basis_lut.max_order ({basis_lut.max_order}) != max_order ({max_order})."
            )
        if normalize_pose:
            _, x_bar, y_bar, r_rms, is_empty = _compute_pose_stats(masses, log_eps)
            if op_counter is not None:
                n_pixels = height * width
                op_counter.add_memory_reads(2 * n_pixels)
                op_counter.add_flops(9 * n_pixels)
            if is_empty:
                return ZernikeMomentsResult(
                    max_order=max_order,
                    orders=orders,
                    moments=zero_moments,
                    magnitudes=zero_mags,
                    centroid=(0.0, 0.0),
                    radius=0.0,
                    used_lut="basis",
                    is_empty=True,
                )
            eff_radius = max(rms_scale_factor * r_rms, 1.0)
            eff_center = (x_bar, y_bar)
            eval_masses = _resample_mass_grid_to_lut(masses, x_bar, y_bar, eff_radius, basis_lut)
            if op_counter is not None:
                op_counter.add_flops(10 * len(basis_lut.disk_coords))
        else:
            if (height, width) != (basis_lut.height, basis_lut.width):
                raise ValueError(
                    f"Image shape {(height, width)} does not match basis_lut "
                    f"{(basis_lut.height, basis_lut.width)} when normalize_pose=False."
                )
            eval_masses = masses
            eff_center = basis_lut.center
            eff_radius = basis_lut.radius

        disk_vals = [eval_masses[y][x] for y, x in basis_lut.disk_coords]
        n_disk = len(disk_vals)
        n_active = sum(1 for v in disk_vals if v != 0.0)
        moments: dict[tuple[int, int], complex] = {}
        mags: list[float] = []

        for order in orders:
            b_re = basis_lut.basis_re[order]
            b_im = basis_lut.basis_im[order]
            acc_re = 0.0
            acc_im = 0.0
            for idx in range(n_disk):
                val = disk_vals[idx]
                if val == 0.0:
                    continue
                acc_re += val * b_re[idx]
                acc_im += val * b_im[idx]
            scale = basis_lut.scale_factors[order]
            moment = complex(acc_re * scale, acc_im * scale)
            moments[order] = moment
            mags.append(abs(moment))

        if op_counter is not None:
            n_orders = len(orders)
            op_counter.add_memory_reads(n_disk + n_active * 2 * n_orders)
            op_counter.add_comparisons(n_disk)
            op_counter.add_flops(n_orders * (4 * n_active + 6))

        is_empty = sum(disk_vals) <= log_eps
        return ZernikeMomentsResult(
            max_order=max_order,
            orders=orders,
            moments=zero_moments if is_empty else moments,
            magnitudes=zero_mags if is_empty else tuple(mags),
            centroid=eff_center,
            radius=eff_radius,
            used_lut="basis",
            is_empty=is_empty,
        )

    if radial_lut is not None and radial_lut.max_order < max_order:
        raise ValueError(
            f"radial_lut.max_order ({radial_lut.max_order}) < max_order ({max_order})."
        )

    if normalize_pose:
        _, x_bar, y_bar, r_rms, is_empty = _compute_pose_stats(masses, log_eps)
        if op_counter is not None:
            n_pixels = height * width
            op_counter.add_memory_reads(2 * n_pixels)
            op_counter.add_flops(9 * n_pixels)
        if is_empty:
            return ZernikeMomentsResult(
                max_order=max_order,
                orders=orders,
                moments=zero_moments,
                magnitudes=zero_mags,
                centroid=(0.0, 0.0),
                radius=0.0,
                used_lut="radial" if radial_lut is not None else "none",
                is_empty=True,
            )
        cx, cy = x_bar, y_bar
        eff_radius = max(rms_scale_factor * r_rms, 1.0)
    else:
        cx, cy = (
            ((width - 1) / 2.0, (height - 1) / 2.0)
            if center is None
            else (float(center[0]), float(center[1]))
        )
        eff_radius = min(height, width) / 2.0 if radius is None else float(radius)
        if eff_radius <= 0.0:
            raise ValueError(f"radius must be positive, got {eff_radius}.")

    disk_samples: list[tuple[float, float, float]] = []
    disk_mass_sum = 0.0
    for y, row in enumerate(masses):
        ny = (y - cy) / eff_radius
        for x, val in enumerate(row):
            nx = (x - cx) / eff_radius
            rho_sq = nx * nx + ny * ny
            if rho_sq <= 1.0:
                disk_mass_sum += val
                if val != 0.0:
                    disk_samples.append((val, math.sqrt(rho_sq), math.atan2(ny, nx)))

    if disk_mass_sum <= log_eps:
        return ZernikeMomentsResult(
            max_order=max_order,
            orders=orders,
            moments=zero_moments,
            magnitudes=zero_mags,
            centroid=(cx, cy),
            radius=eff_radius,
            used_lut="radial" if radial_lut is not None else "none",
            is_empty=True,
        )

    order_terms = (
        {order: _radial_coefficients(*order) for order in orders}
        if radial_lut is None
        else {}
    )
    moments = {}
    mags = []
    area_denom = math.pi * eff_radius * eff_radius
    for n, m in orders:
        acc_re = 0.0
        acc_im = 0.0
        if radial_lut is not None:
            for val, rho, theta in disk_samples:
                r_val = radial_lut.lookup(n, m, rho)
                angle = m * theta
                acc_re += val * r_val * math.cos(angle)
                acc_im -= val * r_val * math.sin(angle)
        else:
            terms = order_terms[(n, m)]
            for val, rho, theta in disk_samples:
                r_val = 0.0
                for power, coeff in terms:
                    r_val += coeff * (rho**power if power > 0 else 1.0)
                angle = m * theta
                acc_re += val * r_val * math.cos(angle)
                acc_im -= val * r_val * math.sin(angle)
        scale = (n + 1.0) / area_denom
        moment = complex(acc_re * scale, acc_im * scale)
        moments[(n, m)] = moment
        mags.append(abs(moment))

    if op_counter is not None:
        n_active = len(disk_samples)
        n_orders = len(orders)
        op_counter.add_memory_reads(height * width + n_active * n_orders)
        op_counter.add_comparisons(height * width)
        # Direct mode computes polar coords + polynomial powers + trig per pixel/order;
        # radial_lut replaces polynomial evaluation with 1D linear table interpolation.
        if radial_lut is not None:
            op_counter.add_flops(6 * n_active + n_orders * (10 * n_active + 6))
        else:
            op_counter.add_flops(12 * n_active + n_orders * (24 * n_active + 6))

    return ZernikeMomentsResult(
        max_order=max_order,
        orders=orders,
        moments=moments,
        magnitudes=tuple(mags),
        centroid=(cx, cy),
        radius=eff_radius,
        used_lut="radial" if radial_lut is not None else "none",
        is_empty=False,
    )


def extract_zernike_features(
    image: Any,
    *,
    max_order: int = 8,
    threshold: float | str | None = None,
    auto_polarity: bool = True,
    center: tuple[float, float] | None = None,
    radius: float | None = None,
    normalize_pose: bool = False,
    rms_scale_factor: float = 2.2,
    basis_lut: ZernikeBasisLUT | None = None,
    radial_lut: RadialPolynomialLUT | None = None,
    log_eps: float = 1e-30,
    op_counter: Any = None,
) -> tuple[float, ...]:
    """Extract rotation-invariant Zernike moment magnitude features from an image."""
    result = compute_zernike_moments(
        image,
        max_order=max_order,
        threshold=threshold,
        auto_polarity=auto_polarity,
        center=center,
        radius=radius,
        normalize_pose=normalize_pose,
        rms_scale_factor=rms_scale_factor,
        basis_lut=basis_lut,
        radial_lut=radial_lut,
        log_eps=log_eps,
        op_counter=op_counter,
    )
    return result.magnitudes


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


@dataclass(frozen=True)
class ZernikeClassifierConfig:
    """Configuration for the M2 LUT-ready Zernike Moments baseline classifier."""

    max_order: int = 8
    lut_mode: str = "basis"
    lut_size: int = 64
    n_radial_bins: int = 1024
    normalize_pose: bool = True
    rms_scale_factor: float = 2.2
    classifier_type: str = "knn"
    k_neighbors: int = 3
    threshold: float | str | None = "otsu"
    auto_polarity: bool = True
    standardize: bool = True
    reject_distance_threshold: float | None = None
    reject_label: Any = None
    dtype_bytes: int = 8

    def __post_init__(self) -> None:
        if self.max_order < 0:
            raise ValueError(f"max_order must be >= 0, got {self.max_order}.")
        if self.lut_mode not in {"basis", "radial", "none"}:
            raise ValueError(
                f"lut_mode must be 'basis', 'radial', or 'none', got {self.lut_mode!r}."
            )
        if self.lut_size < 4:
            raise ValueError(f"lut_size must be >= 4, got {self.lut_size}.")
        if self.n_radial_bins < 2:
            raise ValueError(f"n_radial_bins must be >= 2, got {self.n_radial_bins}.")
        if self.rms_scale_factor <= 0.0:
            raise ValueError(f"rms_scale_factor must be > 0, got {self.rms_scale_factor}.")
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
        if self.dtype_bytes not in (4, 8):
            raise ValueError(f"dtype_bytes must be 4 or 8, got {self.dtype_bytes}.")


class ZernikeMomentsClassifier:
    """Deterministic k-NN or nearest-centroid classifier over Zernike magnitudes."""

    def __init__(self, config: ZernikeClassifierConfig | None = None) -> None:
        self.config = config if config is not None else ZernikeClassifierConfig()
        self.orders = zernike_orders(self.config.max_order)
        self.n_features = len(self.orders)
        self._is_fitted = False
        self._feature_means: tuple[float, ...] = (0.0,) * self.n_features
        self._feature_stds: tuple[float, ...] = (1.0,) * self.n_features
        self._classes: tuple[Any, ...] = ()
        self._train_features: list[tuple[float, ...]] = []
        self._train_labels: list[Any] = []
        self._centroids: dict[Any, tuple[float, ...]] = {}

        self._radial_lut: RadialPolynomialLUT | None = (
            RadialPolynomialLUT(
                max_order=self.config.max_order,
                n_bins=self.config.n_radial_bins,
                dtype_bytes=self.config.dtype_bytes,
            )
            if self.config.lut_mode == "radial"
            else None
        )
        self._canonical_basis_lut: ZernikeBasisLUT | None = (
            ZernikeBasisLUT(
                height=self.config.lut_size,
                width=self.config.lut_size,
                max_order=self.config.max_order,
                dtype_bytes=self.config.dtype_bytes,
            )
            if (self.config.lut_mode == "basis" and self.config.normalize_pose)
            else None
        )
        self._shape_basis_luts: dict[tuple[int, int], ZernikeBasisLUT] = {}

    def _get_basis_lut_for_image(self, image: Any) -> ZernikeBasisLUT | None:
        if self.config.lut_mode != "basis":
            return None
        if self._canonical_basis_lut is not None:
            return self._canonical_basis_lut
        grid = _to_2d_float_grid(image)
        shape = (len(grid), len(grid[0]))
        lut = self._shape_basis_luts.get(shape)
        if lut is None:
            lut = ZernikeBasisLUT(
                height=shape[0],
                width=shape[1],
                max_order=self.config.max_order,
                dtype_bytes=self.config.dtype_bytes,
            )
            self._shape_basis_luts[shape] = lut
        return lut

    def _extract_raw_features(
        self,
        image: Any,
        op_counter: Any = None,
    ) -> tuple[float, ...]:
        basis_lut = self._get_basis_lut_for_image(image)
        return extract_zernike_features(
            image,
            max_order=self.config.max_order,
            threshold=self.config.threshold,
            auto_polarity=self.config.auto_polarity,
            normalize_pose=self.config.normalize_pose,
            rms_scale_factor=self.config.rms_scale_factor,
            basis_lut=basis_lut,
            radial_lut=self._radial_lut,
            op_counter=op_counter,
        )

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
            op_counter.add_flops(2 * self.n_features)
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
            op_counter.add_flops(3 * len(a))
        return dist_sq

    def fit(
        self,
        images: Iterable[Any],
        labels: Iterable[Any],
    ) -> ZernikeMomentsClassifier:
        """Fit standardization statistics and prototypes/centroids from training splits."""
        image_list = list(images)
        label_list = labels.tolist() if hasattr(labels, "tolist") else list(labels)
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

        raw_feats = [self._extract_raw_features(img) for img in image_list]

        if self.config.standardize:
            means: list[float] = []
            stds: list[float] = []
            for dim in range(self.n_features):
                col = [feat[dim] for feat in raw_feats]
                means.append(statistics.fmean(col))
                std_val = statistics.pstdev(col)
                stds.append(std_val if std_val > 1e-12 else 1.0)
            self._feature_means = tuple(means)
            self._feature_stds = tuple(stds)
        else:
            self._feature_means = (0.0,) * self.n_features
            self._feature_stds = (1.0,) * self.n_features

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
                statistics.fmean(vec[dim] for vec in cls_vecs)
                for dim in range(self.n_features)
            )
        self._centroids = centroids
        self._is_fitted = True
        return self

    def predict_one(self, image: Any, op_counter: Any = None) -> Any:
        """Predict class label (or reject_label) for a single image."""
        if not self._is_fitted:
            raise RuntimeError(
                "ZernikeMomentsClassifier must be fitted before calling predict_one."
            )

        feat = self._extract_raw_features(image, op_counter=op_counter)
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

    def lut_nbytes(self) -> int:
        """Return precomputed LUT footprint in bytes."""
        total = 0
        if self._radial_lut is not None:
            total += self._radial_lut.nbytes
        if self._canonical_basis_lut is not None:
            total += self._canonical_basis_lut.nbytes
        total += sum(lut.nbytes for lut in self._shape_basis_luts.values())
        return total

    def estimate_static_bytes(self) -> int:
        """Estimate static float64 prototype/centroid + LUT footprint in bytes."""
        lut_bytes = self.lut_nbytes()
        if not self._is_fitted:
            return lut_bytes
        n_vecs = (
            len(self._centroids)
            if self.config.classifier_type == "nearest_centroid"
            else len(self._train_features)
        )
        model_bytes = (n_vecs * self.n_features + 2 * self.n_features) * 8
        return model_bytes + lut_bytes


def benchmark_lut_vs_direct(
    images: Sequence[Any],
    *,
    max_order: int = 8,
    threshold: float | str | None = "otsu",
    auto_polarity: bool = True,
    n_radial_bins: int = 1024,
    warmup: int = 1,
    repeats: int = 1,
    seed: int = 42,
) -> dict[str, Any]:
    """Benchmark direct, radial LUT, and basis LUT Zernike extraction on identical images."""
    img_list = list(images)
    if not img_list:
        raise ValueError("images must not be empty.")

    first_grid = _to_2d_float_grid(img_list[0])
    height, width = len(first_grid), len(first_grid[0])
    for img in img_list[1:]:
        g = _to_2d_float_grid(img)
        if (len(g), len(g[0])) != (height, width):
            raise ValueError("All images in benchmark_lut_vs_direct must share the same shape.")

    metrics_mod = _load_metrics_module()
    radial_lut = RadialPolynomialLUT(max_order=max_order, n_bins=n_radial_bins)
    basis_lut = ZernikeBasisLUT(height=height, width=width, max_order=max_order)

    def run_direct(img: Any, counter: Any = None) -> tuple[float, ...]:
        return extract_zernike_features(
            img,
            max_order=max_order,
            threshold=threshold,
            auto_polarity=auto_polarity,
            normalize_pose=False,
            op_counter=counter,
        )

    def run_radial(img: Any, counter: Any = None) -> tuple[float, ...]:
        return extract_zernike_features(
            img,
            max_order=max_order,
            threshold=threshold,
            auto_polarity=auto_polarity,
            normalize_pose=False,
            radial_lut=radial_lut,
            op_counter=counter,
        )

    def run_basis(img: Any, counter: Any = None) -> tuple[float, ...]:
        return extract_zernike_features(
            img,
            max_order=max_order,
            threshold=threshold,
            auto_polarity=auto_polarity,
            normalize_pose=False,
            basis_lut=basis_lut,
            op_counter=counter,
        )

    modes: list[tuple[str, Any, int]] = [
        ("direct", run_direct, 0),
        ("radial_lut", run_radial, radial_lut.nbytes),
        ("basis_lut", run_basis, basis_lut.nbytes),
    ]

    summary: dict[str, Any] = {}
    outputs_by_mode: dict[str, list[tuple[float, ...]]] = {}
    for name, fn, static_bytes in modes:
        feats, lat_rep = metrics_mod.measure_latency(
            fn,
            img_list,
            warmup=warmup,
            repeats=repeats,
            seed=seed,
        )
        _, ops_rep = metrics_mod.measure_ops(
            fn,
            img_list,
            big_o="O(M * H * W)",
            notes=f"Zernike extraction ({name})",
        )
        _, mem_rep = metrics_mod.measure_memory(
            lambda f=fn: [f(im) for im in img_list],
            static_bytes=static_bytes,
        )
        outputs_by_mode[name] = feats
        summary[name] = {
            "mean_ms_per_image": lat_rep.mean_ms_per_image,
            "ops_per_image": ops_rep.ops_per_image,
            "total_ops": ops_rep.total_ops,
            "lut_bytes": static_bytes,
            "total_peak_mb": mem_rep.total_peak_mb,
            "timing_metadata": lat_rep.timing_metadata.to_dict(),
        }

    max_diff_basis = max(
        abs(a - b)
        for vec_a, vec_b in zip(
            outputs_by_mode["direct"], outputs_by_mode["basis_lut"], strict=True
        )
        for a, b in zip(vec_a, vec_b, strict=True)
    )
    max_diff_radial = max(
        abs(a - b)
        for vec_a, vec_b in zip(
            outputs_by_mode["direct"], outputs_by_mode["radial_lut"], strict=True
        )
        for a, b in zip(vec_a, vec_b, strict=True)
    )
    summary["consistency"] = {
        "max_abs_diff_basis_vs_direct": max_diff_basis,
        "max_abs_diff_radial_vs_direct": max_diff_radial,
    }
    return summary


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


def evaluate_zernike_baseline(
    model: ZernikeMomentsClassifier,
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
    """Evaluate a fitted ZernikeMomentsClassifier using the shared 13-metric harness."""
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
        big_o="O(M * H * W)",
        notes=(
            f"M2 Zernike Moments (max_order={model.config.max_order}, "
            f"lut={model.config.lut_mode})"
        ),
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
                big_o="O(M * H * W)",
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
        method_id="M2_ZERNIKE",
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
    config: ZernikeClassifierConfig | None = None,
    *,
    resolution_splits: Mapping[tuple[int, int], Any] | None = None,
    robustness_splits: Mapping[str, Mapping[Any, Any]] | None = None,
    warmup: int = 1,
    repeats: int = 1,
    confidence: float = 0.95,
    n_resamples: int = 1000,
    seed: int = 42,
) -> tuple[ZernikeMomentsClassifier, Any]:
    """Fit and evaluate M2 Zernike Moments on a ``DatasetSplit`` or split bundle."""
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

    classifier = ZernikeMomentsClassifier(config=config).fit(train_images, train_labels)
    report = evaluate_zernike_baseline(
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


def main(argv: Sequence[str] | None = None) -> int:
    """Run a quick M2 Zernike Moments baseline benchmark on synthetic dataset splits."""
    parser = argparse.ArgumentParser(
        description="Evaluate M2 Zernike Moments (LUT-ready) baseline on synthetic shapes."
    )
    parser.add_argument("--samples-per-class", type=int, default=8)
    parser.add_argument("--height", type=int, default=64)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--max-order", type=int, default=8)
    parser.add_argument(
        "--lut-mode",
        choices=("basis", "radial", "none"),
        default="basis",
    )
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
    cfg = ZernikeClassifierConfig(
        max_order=args.max_order,
        lut_mode=args.lut_mode,
        classifier_type=args.classifier,
        k_neighbors=args.k_neighbors,
    )
    clf, report = evaluate_dataset_split(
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
        "lut_mode": cfg.lut_mode,
        "lut_nbytes": clf.lut_nbytes(),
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
