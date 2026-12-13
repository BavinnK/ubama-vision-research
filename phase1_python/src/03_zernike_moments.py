"""M2 Baseline: Orthogonal Zernike Moments (LUT-ready, Phase 1 Python Validation).

Implements complex Zernike moments over the unit disk with both direct
analytical evaluation and precomputed Flash/RAM-ready lookup tables
(``RadialPolynomialLUT`` and ``ZernikeBasisLUT``) using Python 3.11+ standard
library only while accepting nested lists, 3D (H, W, C) images,
``DatasetSample``, and ``.tolist()`` NumPy/PyTorch arrays.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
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
            op_counter.add_memory_reads(n_disk * (1 + 2 * n_orders))
            op_counter.add_flops(n_orders * (4 * n_disk + 6))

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
