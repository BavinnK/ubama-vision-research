"""Unit, adversarial fuzz, incremental, integration, and parity tests for UBAMA bounded moments."""

from __future__ import annotations

import importlib.util
import math
import random
import sys
from pathlib import Path
from typing import Any

import pytest

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
BM_MODULE_PATH = SRC_DIR / "06_ubama_bounded_moments.py"
SEG_MODULE_PATH = SRC_DIR / "05_ubama_segmentation.py"
DATASET_MODULE_PATH = SRC_DIR / "01_dataset_preparation.py"
METRICS_MODULE_PATH = SRC_DIR / "metrics.py"


def _load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


bm = _load_module("ubama_bounded_moments", BM_MODULE_PATH)
seg = _load_module("ubama_segmentation_for_bm", SEG_MODULE_PATH)
ds = _load_module("ubama_dataset_preparation_for_bm", DATASET_MODULE_PATH)
metrics = _load_module("ubama_metrics_for_bm", METRICS_MODULE_PATH)


# ---------------------------------------------------------------------------
# Independent Classical Point-Moment Oracle (Zero Shared Code With 06_ubama)
# ---------------------------------------------------------------------------


def _classical_point_moments(
    grid: list[list[float]],
) -> tuple[dict[tuple[int, int], float], tuple[float, float], dict[tuple[int, int], float]]:
    """Independent reference implementation of classical point geometric moments."""
    height = len(grid)
    width = len(grid[0])
    raw: dict[tuple[int, int], float] = {order: 0.0 for order in bm.RAW_MOMENT_ORDERS}
    for y in range(height):
        for x in range(width):
            v = grid[y][x]
            if v == 0.0:
                continue
            xf = float(x)
            yf = float(y)
            raw[(0, 0)] += v
            raw[(1, 0)] += xf * v
            raw[(0, 1)] += yf * v
            raw[(2, 0)] += (xf * xf) * v
            raw[(1, 1)] += (xf * yf) * v
            raw[(0, 2)] += (yf * yf) * v
            raw[(3, 0)] += (xf * xf * xf) * v
            raw[(2, 1)] += (xf * xf * yf) * v
            raw[(1, 2)] += (xf * yf * yf) * v
            raw[(0, 3)] += (yf * yf * yf) * v

    m00 = raw[(0, 0)]
    assert m00 > 0.0
    cx = raw[(1, 0)] / m00
    cy = raw[(0, 1)] / m00

    central: dict[tuple[int, int], float] = {order: 0.0 for order in bm.CENTRAL_MOMENT_ORDERS}
    for y in range(height):
        dy = float(y) - cy
        dy2 = dy * dy
        dy3 = dy2 * dy
        for x in range(width):
            v = grid[y][x]
            if v == 0.0:
                continue
            dx = float(x) - cx
            dx2 = dx * dx
            dx3 = dx2 * dx
            central[(2, 0)] += dx2 * v
            central[(0, 2)] += dy2 * v
            central[(1, 1)] += (dx * dy) * v
            central[(3, 0)] += dx3 * v
            central[(0, 3)] += dy3 * v
            central[(2, 1)] += (dx2 * dy) * v
            central[(1, 2)] += (dx * dy2) * v

    return raw, (cx, cy), central


def _sample_realizations(
    b_minus: list[list[float]],
    b_plus: list[list[float]],
    *,
    n_samples: int,
    seed: int,
) -> list[list[list[float]]]:
    """Generate deterministic mixed continuous, binary-vertex, and extremal realizations."""
    rng = random.Random(seed)
    height = len(b_minus)
    width = len(b_minus[0])
    uncertain = [
        (x, y)
        for y in range(height)
        for x in range(width)
        if b_minus[y][x] < b_plus[y][x]
    ]

    realizations: list[list[list[float]]] = []
    # 1. Always include extreme lower/upper realizations B^- and B^+.
    realizations.append([row[:] for row in b_minus])
    realizations.append([row[:] for row in b_plus])

    # 2. Include Theorem 2.2 prefix/suffix split realizations along x and y.
    if uncertain:
        split_xs = sorted({x for x, _ in uncertain})
        split_ys = sorted({y for _, y in uncertain})
        mid_x = split_xs[len(split_xs) // 2]
        mid_y = split_ys[len(split_ys) // 2]
        realizations.append(
            [
                [b_plus[y][x] if x < mid_x else b_minus[y][x] for x in range(width)]
                for y in range(height)
            ]
        )
        realizations.append(
            [
                [b_plus[y][x] if x >= mid_x else b_minus[y][x] for x in range(width)]
                for y in range(height)
            ]
        )
        realizations.append(
            [
                [b_plus[y][x] if y < mid_y else b_minus[y][x] for x in range(width)]
                for y in range(height)
            ]
        )
        realizations.append(
            [
                [b_plus[y][x] if y >= mid_y else b_minus[y][x] for x in range(width)]
                for y in range(height)
            ]
        )

    # 3. Fill remaining budget with mixed continuous Uniform and extreme vertex draws.
    remaining = max(0, n_samples - len(realizations))
    for i in range(remaining):
        grid = [row[:] for row in b_minus]
        mode = i % 3
        if mode == 0:
            # Independent continuous Uniform(B^-, B^+)
            for x, y in uncertain:
                lo = b_minus[y][x]
                hi = b_plus[y][x]
                grid[y][x] = lo + rng.random() * (hi - lo)
        elif mode == 1:
            # Independent binary/endpoint vertices {B^-, B^+} with p = 0.5
            for x, y in uncertain:
                grid[y][x] = b_plus[y][x] if rng.random() < 0.5 else b_minus[y][x]
        else:
            # Skewed endpoint vertices (p in {0.1, 0.9}) to probe asymmetric corners
            prob = 0.1 if (i // 3) % 2 == 0 else 0.9
            for x, y in uncertain:
                grid[y][x] = b_plus[y][x] if rng.random() < prob else b_minus[y][x]
        realizations.append(grid)

    return realizations


def _assert_soundness_over_realizations(
    b_minus: list[list[float]],
    b_plus: list[list[float]],
    state: Any,
    *,
    i_pix: dict[tuple[int, int], Any] | None = None,
    n_realizations: int = 500,
    seed: int = 2026,
) -> None:
    """Assert 0 bound violations across N >= 500 realizations per UBAMA_MATH Section 5.4."""
    assert not state.is_degenerate
    assert state.centroid is not None
    assert state.central_moments is not None

    height = state.height
    width = state.width
    m00_upper = state.raw_moments[(0, 0)].hi
    i_inter = bm.intersect_central_moments(state.central_moments, i_pix) if i_pix else None

    # Physical non-negativity of mu_20 and mu_02
    assert state.central_moments[(2, 0)].lo >= 0.0
    assert state.central_moments[(0, 2)].lo >= 0.0
    if i_pix is not None:
        assert i_pix[(2, 0)].lo >= 0.0
        assert i_pix[(0, 2)].lo >= 0.0

    realizations = _sample_realizations(b_minus, b_plus, n_samples=n_realizations, seed=seed)
    assert len(realizations) >= n_realizations

    for grid in realizations:
        raw, (cx, cy), central = _classical_point_moments(grid)

        for order, val in raw.items():
            iv = state.raw_moments[order]
            tol = bm.interval_tolerance(iv.lo, iv.hi)
            assert iv.lo - tol <= val <= iv.hi + tol, (
                f"Raw moment M_{order} violation: {val} not in [{iv.lo}, {iv.hi}] (tol={tol})"
            )

        for axis_name, val, iv in (
            ("x_bar", cx, state.centroid[0]),
            ("y_bar", cy, state.centroid[1]),
        ):
            tol = bm.interval_tolerance(iv.lo, iv.hi)
            assert iv.lo - tol <= val <= iv.hi + tol, (
                f"Centroid {axis_name} violation: {val} not in [{iv.lo}, {iv.hi}] (tol={tol})"
            )

        for order, val in central.items():
            deg = order[0] + order[1]
            for label, enc in (
                ("I_ref", state.central_moments),
                *(
                    (("I_pix", i_pix), ("I_ref&I_pix", i_inter))
                    if (i_pix is not None and i_inter is not None)
                    else ()
                ),
            ):
                iv = enc[order]
                tol = bm.central_moment_tolerance(iv.lo, iv.hi, m00_upper, height, width, deg)
                assert iv.lo - tol <= val <= iv.hi + tol, (
                    f"{label} central moment mu_{order} violation: "
                    f"{val} not in [{iv.lo}, {iv.hi}] (tol={tol})"
                )


def _assert_state_matches_reference(
    inc_state: Any,
    b_minus: list[list[float]],
    b_plus: list[list[float]],
) -> None:
    """Verify incremental BoundedMomentState matches fresh full recomputation."""
    height, width = inc_state.height, inc_state.width
    fresh_raw = bm.compute_raw_moments(b_minus, b_plus)
    fresh_wx, fresh_hy = bm.compute_uncertainty_marginals(b_minus, b_plus)

    for order in bm.RAW_MOMENT_ORDERS:
        inc_iv = inc_state.raw_moments[order]
        ref_iv = fresh_raw[order]
        tol = bm.interval_tolerance(ref_iv.lo, ref_iv.hi)
        assert abs(inc_iv.lo - ref_iv.lo) <= tol
        assert abs(inc_iv.hi - ref_iv.hi) <= tol

    for x in range(width):
        assert inc_state.W_x[x] == pytest.approx(fresh_wx[x], rel=1e-12, abs=1e-12)
    for y in range(height):
        assert inc_state.H_y[y] == pytest.approx(fresh_hy[y], rel=1e-12, abs=1e-12)

    m00 = fresh_raw[(0, 0)]
    if m00.lo <= inc_state.epsilon_m00:
        assert inc_state.is_degenerate is True
        assert inc_state.centroid is None
        assert inc_state.central_moments is None
        return

    assert inc_state.is_degenerate is False
    assert inc_state.x_ref is not None and inc_state.y_ref is not None
    assert inc_state.shifted_moments is not None
    assert inc_state.centroid is not None
    assert inc_state.central_moments is not None

    fresh_centroid = bm.compute_coupled_centroid_bounds(
        m00.lo,
        fresh_raw[(1, 0)].lo,
        fresh_raw[(0, 1)].lo,
        fresh_wx,
        fresh_hy,
        epsilon_m00=inc_state.epsilon_m00,
    )
    for idx in (0, 1):
        tol = bm.interval_tolerance(fresh_centroid[idx].lo, fresh_centroid[idx].hi)
        assert abs(inc_state.centroid[idx].lo - fresh_centroid[idx].lo) <= tol
        assert abs(inc_state.centroid[idx].hi - fresh_centroid[idx].hi) <= tol

    fresh_shifted = bm.compute_shifted_moments(
        b_minus, b_plus, x_ref=inc_state.x_ref, y_ref=inc_state.y_ref
    )
    for order in bm.CENTRAL_MOMENT_ORDERS:
        deg = order[0] + order[1]
        ref_s = fresh_shifted[order]
        inc_s = inc_state.shifted_moments[order]
        tol = bm.central_moment_tolerance(ref_s.lo, ref_s.hi, m00.hi, height, width, deg)
        assert abs(inc_s.lo - ref_s.lo) <= tol
        assert abs(inc_s.hi - ref_s.hi) <= tol

    fresh_central = bm.compute_reference_central_moments(
        m00,
        fresh_shifted,
        fresh_centroid,
        inc_state.x_ref,
        inc_state.y_ref,
    )
    for order in bm.CENTRAL_MOMENT_ORDERS:
        deg = order[0] + order[1]
        ref_c = fresh_central[order]
        inc_c = inc_state.central_moments[order]
        tol = bm.central_moment_tolerance(ref_c.lo, ref_c.hi, m00.hi, height, width, deg)
        assert abs(inc_c.lo - ref_c.lo) <= tol
        assert abs(inc_c.hi - ref_c.hi) <= tol


def _assert_monotonic_contraction(prev_state: Any, curr_state: Any) -> None:
    """Assert exact bit-level monotonic contraction [L_{t+1}, U_{t+1}] <= [L_t, U_t]."""
    for order in bm.RAW_MOMENT_ORDERS:
        p = prev_state.raw_moments[order]
        c = curr_state.raw_moments[order]
        assert p.lo <= c.lo <= c.hi <= p.hi
        assert c.width <= p.width + 1e-15

    if not prev_state.is_degenerate:
        assert not curr_state.is_degenerate
        assert prev_state.x_ref == curr_state.x_ref
        assert prev_state.y_ref == curr_state.y_ref
        for idx in (0, 1):
            p = prev_state.centroid[idx]
            c = curr_state.centroid[idx]
            assert p.lo <= c.lo <= c.hi <= p.hi
            assert c.width <= p.width
        for order in bm.CENTRAL_MOMENT_ORDERS:
            ps = prev_state.shifted_moments[order]
            cs = curr_state.shifted_moments[order]
            assert ps.lo <= cs.lo <= cs.hi <= ps.hi
            pc = prev_state.central_moments[order]
            cc = curr_state.central_moments[order]
            assert pc.lo <= cc.lo <= cc.hi <= pc.hi
            assert cc.width <= pc.width


# ---------------------------------------------------------------------------
# 1. Interval Arithmetic Unit Tests
# ---------------------------------------------------------------------------


def test_interval_construction_validation_and_properties() -> None:
    iv = bm.Interval(-2.0, 6.0)
    assert iv.lo == -2.0
    assert iv.hi == 6.0
    assert iv.width == pytest.approx(8.0)
    assert iv.midpoint == pytest.approx(2.0)
    assert iv.contains(0.0)
    assert iv.contains(-2.0)
    assert iv.contains(6.0)
    assert not iv.contains(6.1)
    assert iv.contains(6.05, tol=0.1)
    assert not iv.is_point()
    assert iv.to_tuple() == (-2.0, 6.0)
    assert iv.to_dict() == {"lo": -2.0, "hi": 6.0}

    pt = bm.Interval.point(3.5)
    assert pt.lo == 3.5 and pt.hi == 3.5
    assert pt.width == 0.0
    assert pt.midpoint == 3.5
    assert pt.is_point()

    # Negative zero normalized cleanly
    zero_iv = bm.Interval(-0.0, 0.0)
    assert zero_iv.lo == 0.0 and zero_iv.hi == 0.0

    # Validation errors on NaN, Inf, inverted bounds, and booleans
    with pytest.raises(ValueError, match="finite"):
        bm.Interval(float("nan"), 1.0)
    with pytest.raises(ValueError, match="finite"):
        bm.Interval(0.0, float("inf"))
    with pytest.raises(ValueError, match="finite"):
        bm.Interval(float("-inf"), 0.0)
    with pytest.raises(ValueError, match="inverted"):
        bm.Interval(2.0, 1.0)
    with pytest.raises(ValueError, match="bool"):
        bm.Interval(False, 1.0)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="finite"):
        bm.Interval("bad", 1.0)  # type: ignore[arg-type]


def test_interval_arithmetic_operators_exactness_and_sign_crossing() -> None:
    a = bm.Interval(-2.0, 3.0)
    b = bm.Interval(1.0, 4.0)
    c = bm.Interval(-5.0, -1.0)

    # Addition, subtraction, negation
    assert a + b == bm.Interval(-1.0, 7.0)
    assert a - b == bm.Interval(-6.0, 2.0)
    assert -a == bm.Interval(-3.0, 2.0)
    assert a + 2.0 == bm.Interval(0.0, 5.0)
    assert 2.0 - a == bm.Interval(-1.0, 4.0)

    # Scalar multiplication
    assert 3.0 * a == bm.Interval(-6.0, 9.0)
    assert (-2.0) * a == bm.Interval(-6.0, 4.0)
    assert 0.0 * a == bm.Interval(0.0, 0.0)
    assert a.scale(-0.5) == bm.Interval(-1.5, 1.0)

    # General interval multiplication across all sign regimes
    assert a * b == bm.Interval(-8.0, 12.0)
    assert a * c == bm.Interval(-15.0, 10.0)
    assert c * c == bm.Interval(1.0, 25.0)
    assert a * a == bm.Interval(-6.0, 9.0)  # naive self-product has negative lower bound

    # Exact unary squaring avoids sign-crossing negative lower bound!
    assert a.sq() == bm.Interval(0.0, 9.0)
    assert bm.Interval(-4.0, 2.0).sq() == bm.Interval(0.0, 16.0)
    assert b.sq() == bm.Interval(1.0, 16.0)
    assert c.sq() == bm.Interval(1.0, 25.0)

    # Exact unary cubing
    assert a.cube() == bm.Interval(-8.0, 27.0)
    assert c.cube() == bm.Interval(-125.0, -1.0)
    assert b.cube() == bm.Interval(1.0, 64.0)

    # Sign-split non-negative multiplication matches general mul on valid inputs
    pos = bm.Interval(0.0, 4.0)
    for left in (a, b, c):
        assert left.mul_nonneg(pos) == left * pos
        assert left.mul_nonneg(b) == left * b
    with pytest.raises(ValueError, match="non-negative"):
        a.mul_nonneg(a)

    # Positive-denominator division across positive, negative, and sign-crossing numerators
    d = bm.Interval(2.0, 4.0)
    assert b / d == bm.Interval(0.25, 2.0)
    assert c / d == bm.Interval(-2.5, -0.25)
    assert a / d == bm.Interval(-1.0, 1.5)
    assert a / 2.0 == bm.Interval(-1.0, 1.5)
    assert a / (-2.0) == bm.Interval(-1.5, 1.0)

    for bad_den in (bm.Interval(0.0, 2.0), bm.Interval(-1.0, 1.0), bm.Interval(-3.0, -1.0)):
        with pytest.raises(ValueError, match="b.lo > 0"):
            _ = a / bad_den
    with pytest.raises(ValueError, match="zero"):
        _ = a / 0.0

    # Absolute value, positive power, and non-negative clamp
    assert abs(a) == bm.Interval(0.0, 3.0)
    assert abs(c) == bm.Interval(1.0, 5.0)
    assert abs(b) == b
    assert bm.Interval(4.0, 9.0).pow_pos(2.5) == bm.Interval(32.0, 243.0)
    with pytest.raises(ValueError, match="a.lo >= 0"):
        a.pow_pos(2.0)
    with pytest.raises(ValueError, match="strictly positive"):
        b.pow_pos(0.0)

    assert bm.clamp_nonneg(bm.Interval(-1e-15, -5e-16)) == bm.Interval(0.0, 0.0)
    assert bm.clamp_nonneg(bm.Interval(-2.0, 5.0)) == bm.Interval(0.0, 5.0)
    assert bm.clamp_nonneg(bm.Interval(1.0, 5.0)) == bm.Interval(1.0, 5.0)


def test_complex_scalar_rejection_and_interval_pow_pos_overflow() -> None:
    iv = bm.Interval(1.0, 2.0)

    # Python complex scalars are rejected cleanly in construction and arithmetic.
    with pytest.raises(ValueError, match="complex"):
        bm.Interval(1.0 + 2.0j, 3.0)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="complex"):
        bm.Interval.point(1.0 + 0.0j)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="complex"):
        bm.interval_scale(1.0 + 2.0j, iv)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        _ = iv + (1.0 + 2.0j)  # type: ignore[operator]
    with pytest.raises(TypeError):
        _ = (1.0 + 2.0j) * iv  # type: ignore[operator]

    # NumPy complex scalars (including zero imaginary part) are rejected when NumPy is installed.
    if bm.np is not None:
        c128 = bm.np.complex128(1.5 + 2.5j)
        c128_real = bm.np.complex128(1.5 + 0.0j)
        c64 = bm.np.complex64(1.0 - 1.0j)

        with pytest.raises(ValueError, match="complex"):
            bm.Interval(c128, 3.0)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="complex"):
            bm.Interval(0.0, c128_real)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="complex"):
            bm.Interval.point(c64)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="complex"):
            bm.interval_scale(c128, iv)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            _ = iv + c128  # type: ignore[operator]
        with pytest.raises(TypeError):
            _ = c128 * iv  # type: ignore[operator]

        # Real NumPy integer/floating scalars continue to work seamlessly.
        real_iv = bm.Interval(bm.np.int64(1), bm.np.float32(2.5))
        assert real_iv == bm.Interval(1.0, 2.5)
        assert real_iv + bm.np.float64(0.5) == bm.Interval(1.5, 3.0)
        assert bm.np.int32(2) * real_iv == bm.Interval(2.0, 5.0)

    # Overflow in interval_pow_pos raises ValueError("must be finite"), unified with add/sq.
    with pytest.raises(ValueError, match="must be finite"):
        bm.interval_pow_pos(bm.Interval(1.0, 1e200), 2.0)
    with pytest.raises(ValueError, match="must be finite"):
        bm.Interval(1e200, 1e201).pow_pos(2.5)
    with pytest.raises(ValueError, match="must be finite"):
        _ = bm.Interval(1e308, 1e308) + bm.Interval(1e308, 1e308)
    with pytest.raises(ValueError, match="must be finite"):
        _ = bm.Interval(1e200, 1e200).sq()


def test_intersect_clamp_all_overlap_and_disjoint_cases() -> None:
    prev = bm.Interval(1.0, 5.0)

    # Strictly inside
    assert bm.intersect_clamp(prev, bm.Interval(2.0, 4.0)) == bm.Interval(2.0, 4.0)
    # Partial left overlap
    assert bm.intersect_clamp(prev, bm.Interval(0.0, 3.0)) == bm.Interval(1.0, 3.0)
    # Partial right overlap
    assert bm.intersect_clamp(prev, bm.Interval(3.0, 7.0)) == bm.Interval(3.0, 5.0)
    # Superset (widening candidate clamped back to prev)
    assert bm.intersect_clamp(prev, bm.Interval(-1.0, 9.0)) == prev
    # Disjoint right (e.g. 1-ULP overshoot above prev.hi) -> collapses safely to [prev.hi, prev.hi]
    assert bm.intersect_clamp(prev, bm.Interval(6.0, 7.0)) == bm.Interval(5.0, 5.0)
    # Disjoint left (e.g. 1-ULP undershoot below prev.lo) -> collapses safely to [prev.lo, prev.lo]
    assert bm.intersect_clamp(prev, bm.Interval(-2.0, 0.0)) == bm.Interval(1.0, 1.0)
    # Staticmethod alias matches module function
    assert bm.Interval.intersect_clamp(prev, bm.Interval(2.5, 6.0)) == bm.Interval(2.5, 5.0)


def test_interval_operators_soundness_randomized() -> None:
    rng = random.Random(1337)
    for _ in range(200):
        a1, a2 = rng.uniform(-5.0, 5.0), rng.uniform(-5.0, 5.0)
        b1, b2 = rng.uniform(-5.0, 5.0), rng.uniform(-5.0, 5.0)
        ia = bm.Interval(min(a1, a2), max(a1, a2))
        ib = bm.Interval(min(b1, b2), max(b1, b2))
        ip = bm.Interval(rng.uniform(0.1, 3.0), rng.uniform(3.1, 6.0))

        x = rng.uniform(ia.lo, ia.hi)
        y = rng.uniform(ib.lo, ib.hi)
        z = rng.uniform(ip.lo, ip.hi)

        assert (ia + ib).contains(x + y, tol=1e-12)
        assert (ia - ib).contains(x - y, tol=1e-12)
        assert (ia * ib).contains(x * y, tol=1e-12)
        assert ia.mul_nonneg(ip).contains(x * z, tol=1e-12)
        assert (ia / ip).contains(x / z, tol=1e-12)
        assert ia.sq().contains(x * x, tol=1e-12)
        assert ia.cube().contains(x * x * x, tol=1e-12)
        assert abs(ia).contains(abs(x), tol=1e-12)


# ---------------------------------------------------------------------------
# 2. Adversarial Fuzz Soundness Contract (Section 5.4, N >= 500 Realizations)
# ---------------------------------------------------------------------------


def _make_adversarial_cases() -> list[tuple[str, list[list[float]], list[list[float]]]]:
    cases: list[tuple[str, list[list[float]], list[list[float]]]] = []

    # Case 1: Tiny 1-px definite core + ~80% uncertain halo (extreme mass-ratio stress)
    h1, w1 = 10, 10
    lo1 = [[0.0] * w1 for _ in range(h1)]
    hi1 = [[0.0] * w1 for _ in range(h1)]
    for y in range(1, 10):
        for x in range(1, 10):
            hi1[y][x] = 1.0  # 81 uncertain pixels (~81% of frame)
    lo1[5][5] = 1.0  # single definite core pixel
    cases.append(("tiny_1px_core_80pct_halo", lo1, hi1))

    # Case 2: Continuous soft intervals [B^-, B^+] subseteq [0, 1]
    rng = random.Random(42)
    h2, w2 = 12, 14
    lo2 = [[0.0] * w2 for _ in range(h2)]
    hi2 = [[0.0] * w2 for _ in range(h2)]
    for y in range(h2):
        for x in range(w2):
            dist = math.hypot(x - 7.3, y - 5.2)
            if dist <= 2.2:
                lo2[y][x] = round(rng.uniform(0.7, 0.95), 4)
                hi2[y][x] = round(rng.uniform(lo2[y][x], 1.0), 4)
            elif dist <= 5.0:
                lo2[y][x] = round(rng.uniform(0.0, 0.45), 4)
                hi2[y][x] = round(rng.uniform(lo2[y][x] + 0.05, 0.95), 4)
            else:
                lo2[y][x] = 0.0
                hi2[y][x] = round(rng.uniform(0.0, 0.15), 4)
    cases.append(("continuous_soft_mask", lo2, hi2))

    # Case 3a: Collinear off-origin vertical line at x = 37 (exact certain)
    h3, w3 = 17, 45
    lo3a = [[0.0] * w3 for _ in range(h3)]
    hi3a = [[0.0] * w3 for _ in range(h3)]
    for y in range(2, 15):
        lo3a[y][37] = 1.0
        hi3a[y][37] = 1.0
    cases.append(("collinear_vertical_x37_certain", lo3a, hi3a))

    # Case 3b: Collinear off-origin vertical line at x = 37 (with continuous uncertainty)
    lo3b = [[0.0] * w3 for _ in range(h3)]
    hi3b = [[0.0] * w3 for _ in range(h3)]
    for y in range(2, 15):
        lo3b[y][37] = 0.25 if y % 2 == 0 else 0.7
        hi3b[y][37] = 0.9 if y % 2 == 0 else 1.0
    cases.append(("collinear_vertical_x37_uncertain", lo3b, hi3b))

    # Case 4: Corner-heavy, asymmetric, disconnected components
    h4, w4 = 16, 20
    lo4 = [[0.0] * w4 for _ in range(h4)]
    hi4 = [[0.0] * w4 for _ in range(h4)]
    for y, x in ((0, 0), (0, 1), (1, 0), (0, w4 - 1), (h4 - 1, 0), (h4 - 1, w4 - 1)):
        lo4[y][x] = 1.0
        hi4[y][x] = 1.0
    for y in range(2, 5):
        for x in range(14, 19):
            lo4[y][x] = 0.0
            hi4[y][x] = 1.0
    for y in range(11, 15):
        for x in range(1, 5):
            lo4[y][x] = 0.3
            hi4[y][x] = 0.85
    cases.append(("corner_heavy_asymmetric_disconnected", lo4, hi4))

    # Case 5: Non-square (17, 31) mask with off-center uncertain crescent
    h5, w5 = 17, 31
    lo5 = [[0.0] * w5 for _ in range(h5)]
    hi5 = [[0.0] * w5 for _ in range(h5)]
    for y in range(h5):
        for x in range(w5):
            r1 = math.hypot(x - 21.0, y - 6.0)
            r2 = math.hypot(x - 23.0, y - 6.5)
            if r1 <= 4.0 and r2 >= 2.0:
                lo5[y][x] = 1.0
                hi5[y][x] = 1.0
            elif r1 <= 5.5 and r2 >= 1.2:
                lo5[y][x] = 0.0
                hi5[y][x] = 1.0
    cases.append(("nonsquare_17x31_crescent", lo5, hi5))

    return cases


@pytest.mark.parametrize(
    ("case_name", "b_minus", "b_plus"),
    _make_adversarial_cases(),
    ids=lambda item: item if isinstance(item, str) else None,
)
def test_adversarial_fuzz_soundness_500_realizations(
    case_name: str,
    b_minus: list[list[float]],
    b_plus: list[list[float]],
) -> None:
    state = bm.compute_bounded_moments(b_minus, b_plus)
    assert not state.is_degenerate
    assert state.centroid is not None
    i_pix = bm.compute_pixel_central_moments(b_minus, b_plus, centroid=state.centroid)

    # Extra check for collinear vertical line at x = 37: zero-canceled mu_12, mu_20 >= 0
    if "collinear_vertical_x37" in case_name:
        assert state.centroid[0].lo == pytest.approx(37.0, abs=1e-12)
        assert state.centroid[0].hi == pytest.approx(37.0, abs=1e-12)
        assert state.central_moments[(2, 0)].lo == 0.0
        assert state.central_moments[(2, 0)].hi == pytest.approx(0.0, abs=1e-12)
        assert state.central_moments[(1, 2)].lo == pytest.approx(0.0, abs=1e-12)
        assert state.central_moments[(1, 2)].hi == pytest.approx(0.0, abs=1e-12)

    _assert_soundness_over_realizations(
        b_minus,
        b_plus,
        state,
        i_pix=i_pix,
        n_realizations=500,
        seed=100 + len(case_name),
    )


def test_central_moment_exact_translation_invariance() -> None:
    """Proposition 2.3(2): shifting a bounded mask by (tx, ty) leaves I_ref & I_pix invariant."""
    h, w = 24, 30
    tx, ty = 9, 6
    lo_a = [[0.0] * w for _ in range(h)]
    hi_a = [[0.0] * w for _ in range(h)]
    lo_b = [[0.0] * w for _ in range(h)]
    hi_b = [[0.0] * w for _ in range(h)]

    for y in range(2, 10):
        for x in range(3, 12):
            lv = 1.0 if (4 <= x <= 9 and 4 <= y <= 8) else 0.0
            hv = 1.0 if (x + y) % 2 == 0 or lv > 0.0 else 0.4
            lo_a[y][x] = lv
            hi_a[y][x] = hv
            lo_b[y + ty][x + tx] = lv
            hi_b[y + ty][x + tx] = hv

    sa = bm.compute_bounded_moments(lo_a, hi_a)
    sb = bm.compute_bounded_moments(lo_b, hi_b)
    assert sa.centroid is not None and sb.centroid is not None
    assert sa.central_moments is not None and sb.central_moments is not None

    assert sb.centroid[0].lo == pytest.approx(sa.centroid[0].lo + tx, abs=1e-12)
    assert sb.centroid[0].hi == pytest.approx(sa.centroid[0].hi + tx, abs=1e-12)
    assert sb.centroid[1].lo == pytest.approx(sa.centroid[1].lo + ty, abs=1e-12)
    assert sb.centroid[1].hi == pytest.approx(sa.centroid[1].hi + ty, abs=1e-12)

    pix_a = bm.compute_pixel_central_moments(lo_a, hi_a, centroid=sa.centroid)
    pix_b = bm.compute_pixel_central_moments(lo_b, hi_b, centroid=sb.centroid)

    for order in bm.CENTRAL_MOMENT_ORDERS:
        assert sb.central_moments[order].lo == pytest.approx(
            sa.central_moments[order].lo, rel=1e-12, abs=1e-12
        )
        assert sb.central_moments[order].hi == pytest.approx(
            sa.central_moments[order].hi, rel=1e-12, abs=1e-12
        )
        assert pix_b[order].lo == pytest.approx(pix_a[order].lo, rel=1e-12, abs=1e-12)
        assert pix_b[order].hi == pytest.approx(pix_a[order].hi, rel=1e-12, abs=1e-12)


# ---------------------------------------------------------------------------
# 3. Theorem 2.2 Domination, Zero-Uncertainty Collapse & Degeneracy Guard
# ---------------------------------------------------------------------------


def test_theorem_2_2_strict_domination_over_naive_and_endpoint_attainability() -> None:
    # Off-center shape with boundary uncertainty band where naive centroid blows up past W - 1
    h, w = 20, 32
    lo = [[0.0] * w for _ in range(h)]
    hi = [[0.0] * w for _ in range(h)]
    for y in range(6, 14):
        for x in range(18, 28):
            if 7 <= y <= 12 and 20 <= x <= 25:
                lo[y][x] = 1.0
                hi[y][x] = 1.0
            else:
                lo[y][x] = 0.0
                hi[y][x] = 1.0

    state = bm.compute_bounded_moments(lo, hi)
    assert state.centroid is not None
    x_fp, y_fp = state.centroid
    x_naive, y_naive = bm.compute_naive_centroid_bounds(state.raw_moments)

    # Naive upper bound actually exceeds W - 1 due to interval dependency!
    assert x_naive.hi > float(w - 1)
    assert x_fp.hi <= float(w - 1)

    # Theorem 2.2 domination inequality
    assert 0.0 <= x_naive.lo <= x_fp.lo <= x_fp.hi <= min(float(w - 1), x_naive.hi)
    assert 0.0 <= y_naive.lo <= y_fp.lo <= y_fp.hi <= min(float(h - 1), y_naive.hi)
    assert x_fp.width < 0.25 * x_naive.width
    assert y_fp.width < 0.50 * y_naive.width

    # Exact attainability: some prefix/suffix realization achieves x_fp.lo and x_fp.hi!
    min_achieved = float("inf")
    max_achieved = float("-inf")
    for t in range(w + 1):
        real_lo = [[hi[y][x] if x < t else lo[y][x] for x in range(w)] for y in range(h)]
        real_hi = [[hi[y][x] if x >= t else lo[y][x] for x in range(w)] for y in range(h)]
        _, (cx_l, _), _ = _classical_point_moments(real_lo)
        _, (cx_u, _), _ = _classical_point_moments(real_hi)
        min_achieved = min(min_achieved, cx_l)
        max_achieved = max(max_achieved, cx_u)

    assert x_fp.lo == pytest.approx(min_achieved, abs=1e-12)
    assert x_fp.hi == pytest.approx(max_achieved, abs=1e-12)


@pytest.mark.parametrize("continuous", [False, True])
def test_zero_uncertainty_collapses_to_exact_classical_point_moments(continuous: bool) -> None:
    rng = random.Random(99)
    h, w = 13, 19
    mask = [[0.0] * w for _ in range(h)]
    for y in range(2, 11):
        for x in range(4, 16):
            if (x - 9) ** 2 + (y - 6) ** 2 <= 18:
                mask[y][x] = round(rng.uniform(0.2, 1.0), 4) if continuous else 1.0

    state = bm.compute_bounded_moments(mask, mask)
    assert not state.is_degenerate
    assert state.centroid is not None and state.central_moments is not None
    i_pix = bm.compute_pixel_central_moments(mask, mask, centroid=state.centroid)

    raw_ref, (cx_ref, cy_ref), central_ref = _classical_point_moments(mask)
    m00_hi = state.raw_moments[(0, 0)].hi

    for order, expected in raw_ref.items():
        iv = state.raw_moments[order]
        tol = bm.interval_tolerance(iv.lo, iv.hi)
        assert iv.width <= tol
        assert abs(iv.lo - expected) <= tol
        assert abs(iv.hi - expected) <= tol

    assert state.centroid[0].width == 0.0
    assert state.centroid[1].width == 0.0
    assert state.centroid[0].lo == pytest.approx(cx_ref, rel=1e-12, abs=1e-12)
    assert state.centroid[1].lo == pytest.approx(cy_ref, rel=1e-12, abs=1e-12)

    # Proposition 2.3(3): I_ref collapses to exact point moment for ANY fixed (x_ref, y_ref)
    far_shifted = bm.compute_shifted_moments(mask, mask, x_ref=0.25, y_ref=12.75)
    far_central = bm.compute_reference_central_moments(
        state.raw_moments[(0, 0)],
        far_shifted,
        state.centroid,
        0.25,
        12.75,
    )

    for order, expected in central_ref.items():
        deg = order[0] + order[1]
        for enc in (state.central_moments, i_pix, far_central):
            iv = enc[order]
            tol = bm.central_moment_tolerance(iv.lo, iv.hi, m00_hi, h, w, deg)
            assert iv.width <= tol
            assert abs(iv.lo - expected) <= tol
            assert abs(iv.hi - expected) <= tol


def test_mass_degeneracy_guard_and_input_validation() -> None:
    # 1. All-zero mask
    zero = [[0.0] * 6 for _ in range(5)]
    st_zero = bm.compute_bounded_moments(zero, zero)
    assert st_zero.is_degenerate is True
    assert st_zero.centroid is None
    assert st_zero.central_moments is None
    assert st_zero.x_ref is None and st_zero.y_ref is None
    assert st_zero.shifted_moments is None
    assert st_zero.m00 == bm.Interval(0.0, 0.0)
    assert st_zero.to_summary_dict()["is_degenerate"] is True

    # 2. Sub-epsilon continuous lower mass (M_00^- = 5e-13 <= 1e-12)
    sub_lo = [[0.0] * 4 for _ in range(4)]
    sub_hi = [[0.5] * 4 for _ in range(4)]
    sub_lo[2][2] = 5e-13
    st_sub = bm.compute_bounded_moments(sub_lo, sub_hi)
    assert st_sub.is_degenerate is True
    assert st_sub.centroid is None
    with pytest.raises(ValueError, match="Degenerate"):
        bm.compute_coupled_centroid_bounds(
            st_sub.m00.lo,
            st_sub.raw_moments[(1, 0)].lo,
            st_sub.raw_moments[(0, 1)].lo,
            st_sub.W_x,
            st_sub.H_y,
        )
    with pytest.raises(ValueError, match="Degenerate"):
        bm.compute_naive_centroid_bounds(st_sub.raw_moments)

    # 3. Invalid mask inputs raise ValueError
    with pytest.raises(ValueError, match="B\\^-"):
        bm.compute_bounded_moments([[0.8]], [[0.2]])
    with pytest.raises(ValueError, match="0 <= B"):
        bm.compute_bounded_moments([[-0.1]], [[0.5]])
    with pytest.raises(ValueError, match="0 <= B"):
        bm.compute_bounded_moments([[0.0]], [[1.2]])
    with pytest.raises(ValueError, match="non-finite"):
        bm.compute_bounded_moments([[float("nan")]], [[1.0]])
    with pytest.raises(ValueError, match="shape"):
        bm.compute_bounded_moments([[0.0, 0.0]], [[1.0]])

    # 4. Minimal 1x1 mask handles zero-span coordinates cleanly
    st_1x1 = bm.compute_bounded_moments([[0.5]], [[1.0]])
    assert not st_1x1.is_degenerate
    assert st_1x1.centroid == (bm.Interval(0.0, 0.0), bm.Interval(0.0, 0.0))
    assert st_1x1.central_moments is not None
    for order in bm.CENTRAL_MOMENT_ORDERS:
        assert st_1x1.central_moments[order] == bm.Interval(0.0, 0.0)


def test_collinear_collapse_with_off_line_reference_prevents_mu20_inversion() -> None:
    """Resolving an off-line pixel to 0 leaves a collinear x=37 line with x_ref != 37."""
    h, w = 17, 45
    b_lo = [[0.0] * w for _ in range(h)]
    b_hi = [[0.0] * w for _ in range(h)]
    for y in range(2, 15):
        b_lo[y][37] = 1.0
        b_hi[y][37] = 1.0
    # Off-line uncertain pixel shifts initial x_ref away from 37.0
    b_hi[5][30] = 1.0

    state = bm.compute_bounded_moments(b_lo, b_hi)
    assert state.x_ref is not None and state.x_ref < 37.0

    # Resolve off-line pixel to background -> exact vertical line at x=37 while x_ref stays < 37
    b_hi[5][30] = 0.0
    state.update_pixel(30, 5, 0.0, 1.0, 0.0, 0.0)
    assert state.centroid is not None and state.central_moments is not None
    assert state.centroid[0].lo == pytest.approx(37.0, abs=1e-12)
    assert state.centroid[0].hi == pytest.approx(37.0, abs=1e-12)
    # Non-negativity clamp prevents [0, -eps] inversion on zero-variance axis
    assert 0.0 <= state.central_moments[(2, 0)].lo <= state.central_moments[(2, 0)].hi
    assert state.central_moments[(2, 0)].hi == pytest.approx(0.0, abs=1e-12)
    _assert_state_matches_reference(state, b_lo, b_hi)


# ---------------------------------------------------------------------------
# 4. O(1) Incremental Updates, Degenerate Recovery, Monotonicity & OpCounter
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["binary", "continuous"])
def test_multistep_incremental_trajectory_matches_full_and_contracts_monotonically(
    mode: str,
) -> None:
    rng = random.Random(31415 if mode == "binary" else 27182)
    h, w = 15, 21
    b_lo = [[0.0] * w for _ in range(h)]
    b_hi = [[0.0] * w for _ in range(h)]
    uncertain: list[tuple[int, int]] = []

    for y in range(2, 13):
        for x in range(3, 18):
            dist = math.hypot(x - 10.2, y - 7.4)
            if dist <= 2.5:
                b_lo[y][x] = 1.0
                b_hi[y][x] = 1.0
            elif dist <= 5.2:
                if mode == "binary":
                    b_lo[y][x] = 0.0
                    b_hi[y][x] = 1.0
                else:
                    b_lo[y][x] = round(rng.uniform(0.05, 0.35), 3)
                    b_hi[y][x] = round(rng.uniform(0.65, 0.95), 3)
                uncertain.append((x, y))

    state = bm.compute_bounded_moments(b_lo, b_hi)
    assert state.step == 0
    _assert_state_matches_reference(state, b_lo, b_hi)

    # First 8 steps: single-pixel updates; remaining steps: batched tile updates until U == empty
    rng.shuffle(uncertain)
    target_vals = {
        (x, y): (
            (1.0 if rng.random() < 0.5 else 0.0)
            if mode == "binary"
            else round(rng.uniform(b_lo[y][x], b_hi[y][x]), 4)
        )
        for x, y in uncertain
    }

    idx = 0
    step_count = 0
    while idx < len(uncertain):
        prev_snap = state.copy()
        if step_count < 8:
            x, y = uncertain[idx]
            old_lo, old_hi = b_lo[y][x], b_hi[y][x]
            if mode == "continuous" and step_count % 2 == 0:
                # Partial continuous tightening first
                tgt = target_vals[(x, y)]
                new_lo = 0.5 * (old_lo + tgt)
                new_hi = 0.5 * (old_hi + tgt)
                b_lo[y][x], b_hi[y][x] = new_lo, new_hi
                state.update_pixel(x, y, old_lo, old_hi, new_lo, new_hi)
                # Keep pixel for later full collapse
                uncertain.append((x, y))
            else:
                tgt = target_vals[(x, y)]
                b_lo[y][x], b_hi[y][x] = tgt, tgt
                state.update_pixel(x, y, old_lo, old_hi, tgt, tgt)
            idx += 1
        else:
            batch_coords = uncertain[idx : idx + 7]
            updates = []
            for x, y in batch_coords:
                old_lo, old_hi = b_lo[y][x], b_hi[y][x]
                tgt = target_vals[(x, y)]
                b_lo[y][x], b_hi[y][x] = tgt, tgt
                updates.append((x, y, old_lo, old_hi, tgt, tgt))
            state.update_pixels(updates)
            idx += len(batch_coords)

        step_count += 1
        assert state.step == step_count
        _assert_monotonic_contraction(prev_snap, state)
        _assert_state_matches_reference(state, b_lo, b_hi)

    # At U == empty, incremental state collapses cleanly to exact classical point moments
    if mode == "binary":
        assert all(w_val == 0.0 for w_val in state.W_x)
        assert all(h_val == 0.0 for h_val in state.H_y)
    else:
        assert all(0.0 <= w_val <= 1e-12 for w_val in state.W_x)
        assert all(0.0 <= h_val <= 1e-12 for h_val in state.H_y)
    raw_ref, (cx_ref, cy_ref), central_ref = _classical_point_moments(b_lo)
    assert state.centroid is not None and state.central_moments is not None
    assert state.centroid[0].lo == pytest.approx(cx_ref, rel=1e-12, abs=1e-12)
    assert state.centroid[0].hi == pytest.approx(cx_ref, rel=1e-12, abs=1e-12)
    assert state.centroid[1].lo == pytest.approx(cy_ref, rel=1e-12, abs=1e-12)
    assert state.centroid[1].hi == pytest.approx(cy_ref, rel=1e-12, abs=1e-12)
    m00_hi = state.m00.hi
    for order, expected in central_ref.items():
        iv = state.central_moments[order]
        tol = bm.central_moment_tolerance(iv.lo, iv.hi, m00_hi, h, w, order[0] + order[1])
        assert iv.width <= tol
        assert abs(iv.lo - expected) <= tol
        assert abs(iv.hi - expected) <= tol
    for order, expected in raw_ref.items():
        iv = state.raw_moments[order]
        tol = bm.interval_tolerance(iv.lo, iv.hi)
        assert abs(iv.lo - expected) <= tol and abs(iv.hi - expected) <= tol


def test_degenerate_mass_recovery_anchors_reference_and_continues_incrementally() -> None:
    h, w = 10, 12
    b_lo = [[0.0] * w for _ in range(h)]
    b_hi = [[0.0] * w for _ in range(h)]
    for y in range(2, 8):
        for x in range(3, 10):
            b_hi[y][x] = 1.0  # all foreground candidates are initially uncertain

    state = bm.compute_bounded_moments(b_lo, b_hi)
    assert state.is_degenerate is True
    assert state.x_ref is None and state.y_ref is None
    assert state.centroid is None and state.central_moments is None

    # Step 1: resolve background pixels -> still degenerate, raw & marginals stay exact
    bg_batch = [(3, 2, 0.0, 1.0, 0.0, 0.0), (4, 2, 0.0, 1.0, 0.0, 0.0)]
    for x, y, _, _, nlo, nhi in bg_batch:
        b_lo[y][x], b_hi[y][x] = nlo, nhi
    state.update_pixels(bg_batch)
    assert state.step == 1
    assert state.is_degenerate is True
    _assert_state_matches_reference(state, b_lo, b_hi)

    # Step 2: certify a foreground pixel -> M_00^- crosses > epsilon_m00 -> mass recovery!
    b_lo[5][6], b_hi[5][6] = 1.0, 1.0
    state.update_pixel(6, 5, 0.0, 1.0, 1.0, 1.0)
    assert state.step == 2
    assert state.is_degenerate is False
    assert state.x_ref is not None and state.y_ref is not None and state.a_ref is not None
    assert state.centroid is not None and state.central_moments is not None
    _assert_state_matches_reference(state, b_lo, b_hi)

    anchored_ref = (state.x_ref, state.y_ref)

    # Steps 3 & 4: subsequent incremental updates keep fixed anchor and contract monotonically
    snap2 = state.copy()
    fg_batch = [(7, 5, 0.0, 1.0, 1.0, 1.0), (6, 4, 0.0, 1.0, 1.0, 1.0), (9, 7, 0.0, 1.0, 0.0, 0.0)]
    for x, y, _, _, nlo, nhi in fg_batch:
        b_lo[y][x], b_hi[y][x] = nlo, nhi
    state.update_pixels(fg_batch)
    assert (state.x_ref, state.y_ref) == anchored_ref
    _assert_monotonic_contraction(snap2, state)
    _assert_state_matches_reference(state, b_lo, b_hi)

    # Soundness check after recovery + incremental updates
    _assert_soundness_over_realizations(b_lo, b_hi, state, n_realizations=500, seed=777)


def test_update_pixel_validation_is_strict_and_atomic() -> None:
    lo = [[1.0, 0.0], [0.0, 0.0]]
    hi = [[1.0, 1.0], [1.0, 1.0]]
    state = bm.compute_bounded_moments(lo, hi)
    snap_raw = dict(state.raw_moments)

    # Out of bounds, bool coord, widening update, malformed tuple all rejected
    with pytest.raises(ValueError, match="out of bounds"):
        state.update_pixel(2, 0, 0.0, 1.0, 1.0, 1.0)
    with pytest.raises(ValueError, match="integer"):
        state.update_pixel(True, 0, 0.0, 1.0, 1.0, 1.0)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="refinement partial order"):
        state.update_pixel(1, 0, 0.3, 0.7, 0.2, 0.7)  # widening lower bound
    with pytest.raises(ValueError, match="refinement partial order"):
        state.update_pixel(1, 0, 0.3, 0.7, 0.3, 0.8)  # widening upper bound

    # Batch validation is atomic: an invalid 2nd entry must not apply the 1st entry
    with pytest.raises(ValueError, match="refinement partial order"):
        state.update_pixels(
            [
                (1, 0, 0.0, 1.0, 1.0, 1.0),
                (0, 1, 0.2, 0.8, 0.1, 0.8),
            ]
        )
    assert state.step == 0
    assert state.raw_moments == snap_raw

    # Empty batch is a clean no-op
    state.update_pixels([])
    assert state.step == 0


def _assert_state_identical(actual: Any, expected: Any) -> None:
    """Assert exact structural equality across every mutable field of BoundedMomentState."""
    assert actual.step == expected.step
    assert actual.is_degenerate == expected.is_degenerate
    assert actual.raw_moments == expected.raw_moments
    assert actual.W_x == expected.W_x
    assert actual.H_y == expected.H_y
    assert actual.x_ref == expected.x_ref
    assert actual.y_ref == expected.y_ref
    assert actual.a_ref == expected.a_ref
    assert actual.shifted_moments == expected.shifted_moments
    assert actual.centroid == expected.centroid
    assert actual.central_moments == expected.central_moments
    if expected._pending_b_minus is None:
        assert actual._pending_b_minus is None
    else:
        assert actual._pending_b_minus is not None
        assert list(actual._pending_b_minus) == list(expected._pending_b_minus)
    if expected._pending_b_plus is None:
        assert actual._pending_b_plus is None
    else:
        assert actual._pending_b_plus is not None
        assert list(actual._pending_b_plus) == list(expected._pending_b_plus)


def test_update_pixels_rejects_duplicate_coordinates_atomically() -> None:
    # 1. Non-degenerate state: duplicate (x, y) rejected atomically with zero mutation.
    lo = [
        [1.0, 1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0],
    ]
    hi = [
        [1.0, 1.0, 1.0, 1.0],
        [1.0, 1.0, 1.0, 0.0],
        [0.0, 1.0, 0.5, 0.0],
    ]
    state = bm.compute_bounded_moments(lo, hi)
    assert not state.is_degenerate
    snap = state.copy()

    counter = metrics.OpCounter()
    with pytest.raises(ValueError, match="Duplicate"):
        state.update_pixels(
            [
                (2, 0, 0.0, 1.0, 1.0, 1.0),
                (1, 1, 0.0, 1.0, 0.0, 0.0),
                (2, 0, 0.0, 1.0, 1.0, 1.0),
            ],
            op_counter=counter,
        )
    _assert_state_identical(state, snap)
    assert counter.total_ops == 0

    # Duplicate coordinate with chained bounds or recompute_derived=False is also rejected.
    with pytest.raises(ValueError, match="Duplicate"):
        state.update_pixels(
            [
                (1, 1, 0.0, 1.0, 0.25, 0.75),
                (1, 1, 0.25, 0.75, 0.5, 0.5),
            ],
            recompute_derived=False,
        )
    _assert_state_identical(state, snap)

    if bm.np is not None:
        with pytest.raises(ValueError, match="Duplicate"):
            state.update_pixels(
                [
                    (2, 0, 0.0, 1.0, 1.0, 1.0),
                    (bm.np.int64(2), bm.np.int64(0), 0.0, 1.0, 1.0, 1.0),  # type: ignore[arg-type]
                ]
            )
        _assert_state_identical(state, snap)

    # 2. Degenerate mass-recovery state (is_degenerate=True): duplicate (x, y) leaves
    # raw_moments, marginals, and _pending_b_minus/_pending_b_plus completely unchanged.
    deg_lo = [[0.0] * 5 for _ in range(4)]
    deg_hi = [[0.0] * 5 for _ in range(4)]
    for y in range(1, 3):
        for x in range(1, 4):
            deg_hi[y][x] = 1.0
    deg_state = bm.compute_bounded_moments(deg_lo, deg_hi)
    assert deg_state.is_degenerate is True
    deg_snap = deg_state.copy()

    deg_counter = metrics.OpCounter()
    with pytest.raises(ValueError, match="Duplicate"):
        deg_state.update_pixels(
            [
                (1, 1, 0.0, 1.0, 0.0, 0.0),
                (2, 1, 0.0, 1.0, 1.0, 1.0),
                (2, 1, 0.0, 1.0, 1.0, 1.0),
            ],
            op_counter=deg_counter,
        )
    _assert_state_identical(deg_state, deg_snap)
    assert deg_counter.total_ops == 0

    # A subsequent valid batch on the untouched degenerate state recovers cleanly and exactly.
    deg_lo[1][2], deg_hi[1][2] = 1.0, 1.0
    deg_lo[1][1], deg_hi[1][1] = 0.0, 0.0
    deg_state.update_pixels(
        [
            (1, 1, 0.0, 1.0, 0.0, 0.0),
            (2, 1, 0.0, 1.0, 1.0, 1.0),
        ]
    )
    assert deg_state.is_degenerate is False
    assert deg_state.step == 1
    _assert_state_matches_reference(deg_state, deg_lo, deg_hi)


@pytest.mark.parametrize("seg_mode", ["binary", "continuous"])
def test_diff_mask_pixels_deduplicates_and_matches_full_recomputation(seg_mode: str) -> None:
    blurred = ds.apply_motion_blur(
        ds.render_geometric_shape(
            "star",
            resolution=(32, 40),
            size_ratio=0.35,
            rotation_deg=18.0,
            grayscale=True,
        ),
        kernel_size=5,
        angle_deg=25.0,
    )
    cfg = seg.SegmentationConfig(
        band_half_width=0.09,
        mode=seg_mode,
        gradient_weight=0.12,
        auto_polarity=True,
    )
    m0 = seg.segment_bounded(blurred, cfg)
    assert not m0.is_degenerate
    assert m0.n_uncertain >= 8

    # Build a non-sorted coordinate list with repeated uncertain and certain pixels.
    sample = list(m0.uncertain_pixels[:8])
    first_seen_order = [
        sample[5],
        sample[1],
        sample[7],
        sample[0],
        (0, 0),
        sample[3],
        sample[2],
    ]
    dup_coords = [
        first_seen_order[0],
        first_seen_order[1],
        first_seen_order[0],
        first_seen_order[2],
        first_seen_order[1],
        first_seen_order[3],
        first_seen_order[4],
        first_seen_order[4],
        first_seen_order[5],
        first_seen_order[2],
        first_seen_order[6],
        first_seen_order[6],
    ]

    m1 = seg.refine_pixels(m0, dup_coords, config=cfg)
    diffs = bm.diff_mask_pixels(m0, m1, dup_coords)

    # Emitted coordinates are strictly unique and preserve first-seen deterministic order.
    emitted_coords = [(entry[0], entry[1]) for entry in diffs]
    assert len(emitted_coords) == len(set(emitted_coords))
    expected_changed = [
        (x, y)
        for x, y in first_seen_order
        if (
            float(m1.b_minus[y, x]) != float(m0.b_minus[y, x])
            or float(m1.b_plus[y, x]) != float(m0.b_plus[y, x])
        )
    ]
    assert emitted_coords == expected_changed
    assert len(diffs) > 0

    # Canonical refine_pixels -> diff_mask_pixels -> update_pixels matches full recomputation.
    state = bm.BoundedMomentState.from_mask(m0)
    snap0 = state.copy()
    state.update_pixels(diffs)
    assert state.step == 1
    _assert_monotonic_contraction(snap0, state)
    _assert_state_matches_reference(state, m1.b_minus.tolist(), m1.b_plus.tolist())

    # Out-of-bounds coordinates after duplicates are still strictly validated.
    with pytest.raises(ValueError, match="out of bounds"):
        bm.diff_mask_pixels(m0, m1, [first_seen_order[0], first_seen_order[0], (m0.width, 0)])


def test_op_counter_incremental_o1_and_sublinear_vs_hw() -> None:
    """Verify per-pixel accumulator update is O(1) and full update does NOT scale with H*W."""
    sizes = [(16, 16), (32, 32), (64, 64), (128, 128)]
    init_totals: list[int] = []
    pixel_only_flops: list[int] = []
    pixel_only_totals: list[int] = []
    full_update_totals: list[int] = []

    for h, w in sizes:
        lo = [[0.0] * w for _ in range(h)]
        hi = [[0.0] * w for _ in range(h)]
        lo[h // 2][w // 2] = 1.0
        hi[h // 2][w // 2] = 1.0
        hi[h // 2][w // 2 + 1] = 1.0
        hi[h // 2 + 1][w // 2] = 1.0

        c_init = metrics.OpCounter(big_o="O(HW)")
        state = bm.compute_bounded_moments(lo, hi, op_counter=c_init)
        assert c_init.flops > 0 and c_init.int_ops > 0 and c_init.comparisons > 0
        assert c_init.memory_reads > 0 and c_init.memory_writes > 0
        init_totals.append(c_init.total_ops)

        # Pure O(1) per-pixel accumulator update (without W+H centroid scan)
        c_acc = metrics.OpCounter(big_o="O(1)")
        state_acc = state.copy()
        state_acc.update_pixel(
            w // 2 + 1, h // 2, 0.0, 1.0, 1.0, 1.0, c_acc, recompute_derived=False
        )
        assert c_acc.flops == 87  # exact UBAMA_MATH Table 2.5 per-pixel FLOP count
        assert c_acc.int_ops > 0 and c_acc.comparisons > 0
        assert c_acc.memory_reads > 0 and c_acc.memory_writes > 0
        pixel_only_flops.append(c_acc.flops)
        pixel_only_totals.append(c_acc.total_ops)

        # Full update_pixel (O(1) accumulators + O(W+H) centroid + O(1) I_ref)
        c_upd = metrics.OpCounter(big_o="O(W+H)")
        state.update_pixel(w // 2 + 1, h // 2, 0.0, 1.0, 1.0, 1.0, c_upd)
        full_update_totals.append(c_upd.total_ops)

    # Pure per-pixel accumulator cost is strictly constant O(1) across 64x pixel growth!
    assert len(set(pixel_only_flops)) == 1
    assert len(set(pixel_only_totals)) == 1

    # Full update grows only O(W+H), NOT O(H*W):
    # From 16x16 (256 px) to 128x128 (16384 px = 64x pixels), init grows ~64x while
    # update_pixel grows < 7x and is < 1% of full-frame recomputation at 128x128.
    init_ratio = init_totals[-1] / init_totals[0]
    upd_ratio = full_update_totals[-1] / full_update_totals[0]
    assert init_ratio > 50.0
    assert upd_ratio < 8.0
    assert full_update_totals[-1] < 0.01 * init_totals[-1]

    # Marginal cost of an additional pixel in update_pixels is strictly O(1) (87 FLOPs)
    h, w = 64, 64
    lo = [[0.0] * w for _ in range(h)]
    hi = [[0.0] * w for _ in range(h)]
    lo[32][32] = 1.0
    hi[32][32] = 1.0
    for dx in range(1, 12):
        hi[32][32 + dx] = 1.0
    base = bm.compute_bounded_moments(lo, hi)

    c1 = metrics.OpCounter()
    base.copy().update_pixels([(33, 32, 0.0, 1.0, 1.0, 1.0)], c1)
    c11 = metrics.OpCounter()
    base.copy().update_pixels([(32 + dx, 32, 0.0, 1.0, 1.0, 1.0) for dx in range(1, 12)], c11)
    assert c11.flops - c1.flops == 10 * 87

    # metrics.measure_ops compatibility
    states, report = metrics.measure_ops(
        lambda pair, counter: bm.compute_bounded_moments(pair[0], pair[1], op_counter=counter),
        [(lo, hi), (lo, hi)],
        big_o="O(HW)",
    )
    assert len(states) == 2
    assert report.n_images == 2
    assert report.total_ops > 0


# ---------------------------------------------------------------------------
# 5. End-to-End Segmentation Integration & NumPy/Stdlib Exact Parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seg_mode", ["binary", "continuous"])
def test_end_to_end_dataset_segmentation_bounded_moments_and_refinement(seg_mode: str) -> None:
    clean = ds.render_geometric_shape(
        "star",
        resolution=(36, 44),
        size_ratio=0.35,
        rotation_deg=22.0,
        grayscale=True,
    )
    perturbed_cases = [
        ("clean", clean),
        ("gaussian_noise", ds.apply_noise(clean, level=0.14, mode="gaussian", seed=42)),
        ("motion_blur", ds.apply_motion_blur(clean, kernel_size=5, angle_deg=35.0)),
        ("illumination", ds.apply_illumination(clean, alpha=0.72, beta=-12.0, gradient=0.25)),
        ("occlusion", ds.apply_partial_occlusion(clean, fraction=0.12, seed=42, fill_value=0)),
    ]

    cfg = seg.SegmentationConfig(
        band_half_width=0.09,
        mode=seg_mode,
        gradient_weight=0.12,
        auto_polarity=True,
    )

    for idx, (_name, img) in enumerate(perturbed_cases):
        m0 = seg.segment_bounded(img, cfg)
        assert not m0.is_degenerate

        state = bm.BoundedMomentState.from_mask(m0)
        assert not state.is_degenerate
        assert state.shape == (36, 44)
        assert state.m00.lo == pytest.approx(m0.m00_lower, abs=1e-12)
        assert state.m00.hi == pytest.approx(m0.m00_upper, abs=1e-12)

        # Verify soundness over random realizations on clean + blurred masks
        if idx in (0, 2):
            _assert_soundness_over_realizations(
                m0.b_minus.tolist(),
                m0.b_plus.tolist(),
                state,
                n_realizations=500,
                seed=500 + idx,
            )

        # Multi-step refinement through 05_ubama_segmentation -> 06_ubama_bounded_moments
        if m0.n_uncertain >= 10:
            curr_mask = m0
            for step in range(3):
                if curr_mask.n_uncertain == 0:
                    break
                coords = curr_mask.uncertain_pixels[: min(15, curr_mask.n_uncertain)]
                next_mask = seg.refine_pixels(curr_mask, coords, config=cfg)
                updates = bm.diff_mask_pixels(curr_mask, next_mask, coords)
                prev_snap = state.copy()
                state.update_pixels(updates)
                if updates:
                    assert state.step == step + 1
                    _assert_monotonic_contraction(prev_snap, state)
                    _assert_state_matches_reference(
                        state,
                        next_mask.b_minus.tolist(),
                        next_mask.b_plus.tolist(),
                    )
                curr_mask = next_mask


def test_numpy_vs_stdlib_exact_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    if bm.np is None:
        pytest.skip("NumPy not installed; pure-stdlib path is already exercised by all tests.")

    np_mod = bm.np
    blurred = ds.apply_motion_blur(
        ds.render_geometric_shape(
            "pentagon",
            resolution=(22, 28),
            rotation_deg=17.0,
            grayscale=True,
        ),
        kernel_size=5,
        angle_deg=15.0,
    )
    m_bin = seg.segment_bounded(
        blurred, seg.SegmentationConfig(band_half_width=0.08, mode="binary")
    )
    m_cont = seg.segment_bounded(
        blurred, seg.SegmentationConfig(band_half_width=0.10, mode="continuous")
    )

    # Degenerate mask for mass-recovery parity
    deg_lo = np_mod.zeros((8, 10), dtype=np_mod.float64)
    deg_hi = np_mod.zeros((8, 10), dtype=np_mod.float64)
    deg_hi[2:6, 3:8] = 1.0

    # Collinear off-origin vertical line
    col_lo = np_mod.zeros((13, 39), dtype=np_mod.float64)
    col_hi = np_mod.zeros((13, 39), dtype=np_mod.float64)
    col_lo[2:11, 35] = 0.4
    col_hi[2:11, 35] = 0.9

    parity_cases: list[tuple[Any, Any | None]] = [
        (m_bin, None),
        (m_cont, None),
        (deg_lo, deg_hi),
        (col_lo, col_hi),
    ]

    for arg1, arg2 in parity_cases:
        c_np = metrics.OpCounter()
        monkeypatch.setattr(bm, "np", np_mod)
        s_np = bm.compute_bounded_moments(arg1, arg2, op_counter=c_np)

        c_py = metrics.OpCounter()
        monkeypatch.setattr(bm, "np", None)
        s_py = bm.compute_bounded_moments(arg1, arg2, op_counter=c_py)

        assert s_np.is_degenerate == s_py.is_degenerate
        assert s_np.shape == s_py.shape
        assert c_np.to_report() == c_py.to_report()

        for order in bm.RAW_MOMENT_ORDERS:
            assert s_np.raw_moments[order].lo == pytest.approx(
                s_py.raw_moments[order].lo, rel=1e-12, abs=1e-12
            )
            assert s_np.raw_moments[order].hi == pytest.approx(
                s_py.raw_moments[order].hi, rel=1e-12, abs=1e-12
            )
        assert s_np.W_x == pytest.approx(s_py.W_x, rel=1e-12, abs=1e-12)
        assert s_np.H_y == pytest.approx(s_py.H_y, rel=1e-12, abs=1e-12)

        if not s_np.is_degenerate:
            assert s_np.centroid is not None and s_py.centroid is not None
            assert s_np.central_moments is not None and s_py.central_moments is not None
            assert s_np.shifted_moments is not None and s_py.shifted_moments is not None
            assert s_np.x_ref == pytest.approx(s_py.x_ref, rel=1e-12, abs=1e-12)
            assert s_np.y_ref == pytest.approx(s_py.y_ref, rel=1e-12, abs=1e-12)
            for idx in (0, 1):
                assert s_np.centroid[idx].lo == pytest.approx(
                    s_py.centroid[idx].lo, rel=1e-12, abs=1e-12
                )
                assert s_np.centroid[idx].hi == pytest.approx(
                    s_py.centroid[idx].hi, rel=1e-12, abs=1e-12
                )
            for order in bm.CENTRAL_MOMENT_ORDERS:
                assert s_np.shifted_moments[order].lo == pytest.approx(
                    s_py.shifted_moments[order].lo, rel=1e-12, abs=1e-12
                )
                assert s_np.shifted_moments[order].hi == pytest.approx(
                    s_py.shifted_moments[order].hi, rel=1e-12, abs=1e-12
                )
                assert s_np.central_moments[order].lo == pytest.approx(
                    s_py.central_moments[order].lo, rel=1e-12, abs=1e-12
                )
                assert s_np.central_moments[order].hi == pytest.approx(
                    s_py.central_moments[order].hi, rel=1e-12, abs=1e-12
                )

            # I_pix parity as well
            pc_np = metrics.OpCounter()
            monkeypatch.setattr(bm, "np", np_mod)
            pix_np = bm.compute_pixel_central_moments(
                arg1, arg2, centroid=s_np.centroid, op_counter=pc_np
            )
            pc_py = metrics.OpCounter()
            monkeypatch.setattr(bm, "np", None)
            pix_py = bm.compute_pixel_central_moments(
                arg1, arg2, centroid=s_py.centroid, op_counter=pc_py
            )
            assert pc_np.to_report() == pc_py.to_report()
            for order in bm.CENTRAL_MOMENT_ORDERS:
                assert pix_np[order].lo == pytest.approx(pix_py[order].lo, rel=1e-12, abs=1e-12)
                assert pix_np[order].hi == pytest.approx(pix_py[order].hi, rel=1e-12, abs=1e-12)
        else:
            # Degenerate mass-recovery parity across backends
            uc_np = metrics.OpCounter()
            monkeypatch.setattr(bm, "np", np_mod)
            s_np.update_pixels(
                [(4, 3, 0.0, 1.0, 1.0, 1.0), (5, 4, 0.0, 1.0, 1.0, 1.0)],
                uc_np,
            )
            uc_py = metrics.OpCounter()
            monkeypatch.setattr(bm, "np", None)
            s_py.update_pixels(
                [(4, 3, 0.0, 1.0, 1.0, 1.0), (5, 4, 0.0, 1.0, 1.0, 1.0)],
                uc_py,
            )
            assert s_np.is_degenerate is False and s_py.is_degenerate is False
            assert uc_np.to_report() == uc_py.to_report()
            assert s_np.centroid is not None and s_py.centroid is not None
            assert s_np.central_moments is not None and s_py.central_moments is not None
            for order in bm.CENTRAL_MOMENT_ORDERS:
                assert s_np.central_moments[order].lo == pytest.approx(
                    s_py.central_moments[order].lo, rel=1e-12, abs=1e-12
                )
                assert s_np.central_moments[order].hi == pytest.approx(
                    s_py.central_moments[order].hi, rel=1e-12, abs=1e-12
                )
