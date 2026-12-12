"""Unit tests for the M1 Hu Moment Invariants baseline."""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path
from typing import Any

import pytest

HU_PATH = Path(__file__).resolve().parents[1] / "src" / "02_hu_moments.py"


def _load_hu_module() -> Any:
    spec = importlib.util.spec_from_file_location("ubama_hu_moments", HU_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


hu = _load_hu_module()


class _FakeArray:
    """Minimal array-like wrapper exposing .tolist() without third-party imports."""

    def __init__(self, data: list[Any]) -> None:
        self._data = data

    def tolist(self) -> list[Any]:
        return list(self._data)


def _inverse_rotate(
    x: float,
    y: float,
    cx: float,
    cy: float,
    angle_deg: float,
) -> tuple[float, float]:
    theta = math.radians(angle_deg)
    cos_t = math.cos(theta)
    sin_t = math.sin(theta)
    dx = x - cx
    dy = y - cy
    return cos_t * dx + sin_t * dy, -sin_t * dx + cos_t * dy


def _make_rectangle(
    size: int,
    cx: float,
    cy: float,
    half_w: float,
    half_h: float,
    angle_deg: float = 0.0,
) -> list[list[float]]:
    grid: list[list[float]] = []
    for y in range(size):
        row: list[float] = []
        for x in range(size):
            lx, ly = _inverse_rotate(x, y, cx, cy, angle_deg)
            inside = abs(lx) <= half_w and abs(ly) <= half_h
            row.append(1.0 if inside else 0.0)
        grid.append(row)
    return grid


def _make_l_shape(
    size: int,
    cx: float,
    cy: float,
    scale: float = 1.0,
    angle_deg: float = 0.0,
    mirror_x: bool = False,
) -> list[list[float]]:
    """Asymmetric L-shape so all 7 Hu invariants (including phi3..phi7) are non-zero."""
    arm_len = 16.0 * scale
    arm_thick = 6.0 * scale
    grid: list[list[float]] = []
    for y in range(size):
        row: list[float] = []
        for x in range(size):
            lx, ly = _inverse_rotate(x, y, cx, cy, angle_deg)
            if mirror_x:
                lx = -lx
            in_vert = (-arm_len * 0.5 <= lx <= -arm_len * 0.5 + arm_thick) and (
                -arm_len * 0.6 <= ly <= arm_len * 0.6
            )
            in_horiz = (-arm_len * 0.5 <= lx <= arm_len * 0.5) and (
                arm_len * 0.6 - arm_thick <= ly <= arm_len * 0.6
            )
            row.append(1.0 if (in_vert or in_horiz) else 0.0)
        grid.append(row)
    return grid


def _make_circle(size: int, cx: float, cy: float, radius: float) -> list[list[float]]:
    r2 = radius * radius
    return [
        [1.0 if ((x - cx) ** 2 + (y - cy) ** 2) <= r2 else 0.0 for x in range(size)]
        for y in range(size)
    ]


def _make_triangle(
    size: int,
    cx: float,
    cy: float,
    scale: float = 1.0,
    angle_deg: float = 0.0,
) -> list[list[float]]:
    h = 18.0 * scale
    half_base = 15.0 * scale
    grid: list[list[float]] = []
    for y in range(size):
        row: list[float] = []
        for x in range(size):
            lx, ly = _inverse_rotate(x, y, cx, cy, angle_deg)
            # Apex at (0, -0.6*h), base at y = +0.4*h
            t = (ly + 0.6 * h) / h
            inside = 0.0 <= t <= 1.0 and abs(lx) <= t * half_base
            row.append(1.0 if inside else 0.0)
        grid.append(row)
    return grid


def test_hu_translation_invariance() -> None:
    base = _make_l_shape(96, 40.0, 44.0, scale=1.2)
    shifted = _make_l_shape(96, 51.0, 35.0, scale=1.2)

    res_base = hu.compute_hu_moments(base)
    res_shifted = hu.compute_hu_moments(shifted)

    assert not res_base.is_empty
    expected_centroid = (res_shifted.centroid[0] - 11.0, res_shifted.centroid[1] + 9.0)
    assert res_base.centroid == pytest.approx(expected_centroid)
    for v_a, v_b in zip(res_base.raw_hu, res_shifted.raw_hu, strict=True):
        assert v_a == pytest.approx(v_b, rel=1e-10, abs=1e-12)
    for v_a, v_b in zip(res_base.log_hu, res_shifted.log_hu, strict=True):
        assert v_a == pytest.approx(v_b, rel=1e-10, abs=1e-12)


def test_hu_exact_and_continuous_rotation_invariance() -> None:
    base = _make_l_shape(96, 48.0, 48.0, scale=1.3, angle_deg=0.0)
    rot90 = _make_l_shape(96, 48.0, 48.0, scale=1.3, angle_deg=90.0)
    rot37 = _make_l_shape(96, 48.0, 48.0, scale=1.3, angle_deg=37.0)

    res_base = hu.compute_hu_moments(base)
    res_90 = hu.compute_hu_moments(rot90)
    res_37 = hu.compute_hu_moments(rot37)

    # Exact 90-degree lattice rotation matches to numerical precision
    for v_a, v_b in zip(res_base.raw_hu, res_90.raw_hu, strict=True):
        assert v_a == pytest.approx(v_b, rel=1e-9, abs=1e-12)

    # Continuous rotation on discrete raster preserves low-order invariants tightly
    assert res_37.raw_hu[0] == pytest.approx(res_base.raw_hu[0], rel=0.05)
    assert res_37.raw_hu[1] == pytest.approx(res_base.raw_hu[1], rel=0.08)
    assert res_37.log_hu[0] == pytest.approx(res_base.log_hu[0], abs=0.05)
    assert res_37.log_hu[1] == pytest.approx(res_base.log_hu[1], abs=0.08)


def test_hu_scale_invariance() -> None:
    small = _make_l_shape(160, 80.0, 80.0, scale=1.5)
    medium = _make_l_shape(160, 80.0, 80.0, scale=2.0)
    large = _make_l_shape(160, 80.0, 80.0, scale=2.5)

    res_s = hu.compute_hu_moments(small)
    res_m = hu.compute_hu_moments(medium)
    res_l = hu.compute_hu_moments(large)

    assert res_m.raw_hu[0] == pytest.approx(res_s.raw_hu[0], rel=0.05)
    assert res_l.raw_hu[0] == pytest.approx(res_s.raw_hu[0], rel=0.05)
    assert res_m.raw_hu[1] == pytest.approx(res_s.raw_hu[1], rel=0.08)
    assert res_l.raw_hu[1] == pytest.approx(res_s.raw_hu[1], rel=0.08)


def test_hu_reflection_sign_and_abs_phi7() -> None:
    orig = _make_l_shape(96, 48.0, 48.0, scale=1.3, mirror_x=False)
    mirrored = _make_l_shape(96, 48.0, 48.0, scale=1.3, mirror_x=True)

    res_orig = hu.compute_hu_moments(orig, abs_phi7=False)
    res_mir = hu.compute_hu_moments(mirrored, abs_phi7=False)

    assert abs(res_orig.raw_hu[6]) > 1e-12
    for idx in range(6):
        assert res_orig.raw_hu[idx] == pytest.approx(res_mir.raw_hu[idx], rel=1e-9, abs=1e-12)
    assert res_mir.raw_hu[6] == pytest.approx(-res_orig.raw_hu[6], rel=1e-9, abs=1e-12)

    feat_orig = hu.extract_hu_features(orig, abs_phi7=True)
    feat_mir = hu.extract_hu_features(mirrored, abs_phi7=True)
    assert feat_orig[6] == pytest.approx(feat_mir[6], rel=1e-9, abs=1e-12)


def test_hu_edge_cases_empty_rgb_threshold_and_array_like() -> None:
    blank = [[0.0] * 16 for _ in range(16)]
    res_blank = hu.compute_hu_moments(blank)
    assert res_blank.is_empty is True
    assert res_blank.m00 == 0.0
    assert res_blank.raw_hu == (0.0,) * 7
    assert res_blank.log_hu == (0.0,) * 7

    gray_rect = _make_rectangle(48, 24.0, 24.0, 8.0, 4.0)
    rgb_rect = [[[val * 200.0, val * 200.0, val * 200.0] for val in row] for row in gray_rect]
    res_gray = hu.compute_hu_moments(_FakeArray(gray_rect))
    res_rgb = hu.compute_hu_moments(rgb_rect, threshold=100.0)
    for v_a, v_b in zip(res_gray.raw_hu, res_rgb.raw_hu, strict=True):
        assert v_a == pytest.approx(v_b, rel=1e-12, abs=1e-12)
