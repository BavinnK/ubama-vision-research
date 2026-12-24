"""Unit, edge-case, integration, and parity tests for UBAMA bounded segmentation."""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path
from typing import Any

import pytest

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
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


seg = _load_module("ubama_segmentation", SEG_MODULE_PATH)
ds = _load_module("ubama_dataset_preparation_for_seg", DATASET_MODULE_PATH)
metrics = _load_module("ubama_metrics_for_seg", METRICS_MODULE_PATH)


def _assert_mask_invariants(mask: Any) -> None:
    """Verify all mathematical invariants of BoundedMask from docs/UBAMA_MATH.md."""
    h, w = mask.height, mask.width
    assert mask.shape == (h, w)
    assert tuple(mask.b_minus.shape) == (h, w)
    assert tuple(mask.b_plus.shape) == (h, w)

    lo_rows = mask.b_minus.tolist()
    hi_rows = mask.b_plus.tolist()

    expected_uncertain: list[tuple[int, int]] = []
    sum_lo = 0.0
    sum_hi = 0.0
    for y in range(h):
        for x in range(w):
            lo = lo_rows[y][x]
            hi = hi_rows[y][x]
            assert math.isfinite(lo) and math.isfinite(hi)
            assert 0.0 <= lo <= hi <= 1.0
            if mask.mode == "binary":
                assert lo in (0.0, 1.0)
                assert hi in (0.0, 1.0)
            if lo < hi:
                expected_uncertain.append((x, y))
            sum_lo += lo
            sum_hi += hi

    assert mask.uncertain_pixels == tuple(expected_uncertain)
    assert mask.n_uncertain == len(expected_uncertain)

    # Strict deterministic row-major ordering (increasing y * W + x)
    linear_indices = [y * w + x for x, y in mask.uncertain_pixels]
    assert linear_indices == sorted(linear_indices)
    assert len(linear_indices) == len(set(linear_indices))

    assert mask.m00_lower == pytest.approx(sum_lo, abs=1e-12)
    assert mask.m00_upper == pytest.approx(sum_hi, abs=1e-12)
    assert mask.is_degenerate == (mask.m00_lower <= mask.epsilon_m00)


def _assert_refinement_partial_order(before: Any, after: Any) -> None:
    """Verify [B_after^-, B_after^+] <= [B_before^-, B_before^+] everywhere."""
    assert before.shape == after.shape
    lo_old = before.b_minus.tolist()
    hi_old = before.b_plus.tolist()
    lo_new = after.b_minus.tolist()
    hi_new = after.b_plus.tolist()
    for y in range(before.height):
        for x in range(before.width):
            assert lo_old[y][x] <= lo_new[y][x] <= hi_new[y][x] <= hi_old[y][x]
    assert before.m00_lower <= after.m00_lower + 1e-12
    assert after.m00_upper <= before.m00_upper + 1e-12
    assert set(after.uncertain_pixels).issubset(set(before.uncertain_pixels))


# ---------------------------------------------------------------------------
# 1. Core Invariants, Binary & Continuous Modes, Zero-Uncertainty Collapse
# ---------------------------------------------------------------------------


def test_binary_mode_three_valued_logic_and_row_major_uncertain_set() -> None:
    # 5x7 non-square float grid with explicit certain bg, uncertain band, certain fg
    grid = [
        [0.10, 0.10, 0.45, 0.50, 0.55, 0.90, 0.10],
        [0.10, 0.40, 0.48, 0.95, 0.52, 0.10, 0.10],
        [0.10, 0.10, 0.90, 0.95, 0.90, 0.10, 0.10],
        [0.10, 0.59, 0.60, 0.41, 0.10, 0.10, 0.10],
        [0.10, 0.10, 0.10, 0.10, 0.10, 0.10, 0.10],
    ]
    cfg = seg.SegmentationConfig(
        threshold=0.50,
        band_half_width=0.10,
        mode="binary",
        auto_polarity=False,
    )
    mask = seg.segment_bounded(grid, cfg)
    _assert_mask_invariants(mask)

    assert mask.height == 5
    assert mask.width == 7
    assert mask.mode == "binary"
    assert mask.threshold == pytest.approx(0.50)
    assert mask.band_half_width == pytest.approx(0.10)
    assert not mask.is_degenerate

    # Threshold band is [0.40, 0.60): B^- = I[s >= 0.60], B^+ = I[s >= 0.40]
    expected_u = (
        (2, 0),
        (3, 0),
        (4, 0),
        (1, 1),
        (2, 1),
        (4, 1),
        (1, 3),
        (3, 3),
    )
    assert mask.uncertain_pixels == expected_u
    # s == 0.60 at (x=2, y=3) is certified foreground (1, 1)
    assert mask.b_minus[3, 2] == 1.0
    assert mask.b_plus[3, 2] == 1.0
    # s == 0.40 at (x=1, y=1) is uncertain (0, 1)
    assert mask.b_minus[1, 1] == 0.0
    assert mask.b_plus[1, 1] == 1.0
    # s == 0.10 at (x=0, y=0) is certified background (0, 0)
    assert mask.b_minus[0, 0] == 0.0
    assert mask.b_plus[0, 0] == 0.0


def test_continuous_mode_soft_ramps_and_strict_subinterval_of_binary() -> None:
    row = [0.0, 0.30, 0.40, 0.45, 0.50, 0.55, 0.60, 0.70, 1.0]
    grid = [row, row]

    cfg_bin = seg.SegmentationConfig(
        threshold=0.50,
        band_half_width=0.10,
        mode="binary",
        auto_polarity=False,
    )
    cfg_cont = seg.SegmentationConfig(
        threshold=0.50,
        band_half_width=0.10,
        mode="continuous",
        auto_polarity=False,
    )
    m_bin = seg.segment_bounded(grid, cfg_bin)
    m_cont = seg.segment_bounded(grid, cfg_cont)
    _assert_mask_invariants(m_bin)
    _assert_mask_invariants(m_cont)

    assert m_cont.mode == "continuous"
    # Verify exact piecewise-linear ramp values at each column:
    # u = (s - 0.50) / 0.10 -> B^- = clip(u, 0, 1), B^+ = clip(u + 1, 0, 1)
    expected = [
        (0.0, 0.0),  # s=0.00
        (0.0, 0.0),  # s=0.30
        (0.0, 0.0),  # s=0.40 (tau - delta)
        (0.0, 0.5),  # s=0.45
        (0.0, 1.0),  # s=0.50 (tau)
        (0.5, 1.0),  # s=0.55
        (1.0, 1.0),  # s=0.60 (tau + delta)
        (1.0, 1.0),  # s=0.70
        (1.0, 1.0),  # s=1.00
    ]
    for x, (exp_lo, exp_hi) in enumerate(expected):
        assert m_cont.b_minus[0, x] == pytest.approx(exp_lo, abs=1e-12)
        assert m_cont.b_plus[0, x] == pytest.approx(exp_hi, abs=1e-12)
        # Continuous bounds are always a sub-interval of binary Three-Valued Logic bounds
        assert m_bin.b_minus[0, x] <= m_cont.b_minus[0, x] + 1e-12
        assert m_cont.b_plus[0, x] <= m_bin.b_plus[0, x] + 1e-12

    assert m_cont.total_uncertainty_width < m_bin.total_uncertainty_width


@pytest.mark.parametrize("mode", ["binary", "continuous"])
@pytest.mark.parametrize("gradient_weight", [0.0, 0.3])
def test_zero_band_half_width_collapses_cleanly_to_ubama_v0(
    mode: str,
    gradient_weight: float,
) -> None:
    grid = [
        [0.10, 0.20, 0.49, 0.50, 0.51, 0.80, 0.90],
        [0.05, 0.35, 0.48, 0.55, 0.65, 0.85, 0.95],
        [0.10, 0.25, 0.45, 0.50, 0.60, 0.75, 0.90],
    ]
    cfg = seg.SegmentationConfig(
        threshold=0.50,
        band_half_width=0.0,
        mode=mode,
        auto_polarity=False,
        gradient_weight=gradient_weight,
        contrast_weight=0.5,
    )
    mask = seg.segment_bounded(grid, cfg)
    _assert_mask_invariants(mask)

    assert mask.uncertain_pixels == ()
    assert mask.m00_lower == mask.m00_upper
    assert mask.total_uncertainty_width == 0.0
    assert mask.b_minus.tolist() == mask.b_plus.tolist()


def test_gradient_and_contrast_aware_uncertainty_expansion() -> None:
    # Smooth step edge from 0.1 to 0.9 with a 1-pixel intermediate boundary
    row = [0.1, 0.1, 0.1, 0.1, 0.35, 0.65, 0.9, 0.9, 0.9, 0.9]
    grid = [row for _ in range(8)]

    base_mask = seg.segment_bounded(
        grid,
        seg.SegmentationConfig(
            threshold=0.5,
            band_half_width=0.05,
            gradient_weight=0.0,
            auto_polarity=False,
        ),
    )
    grad_mask = seg.segment_bounded(
        grid,
        seg.SegmentationConfig(
            threshold=0.5,
            band_half_width=0.05,
            gradient_weight=0.45,
            auto_polarity=False,
        ),
    )
    _assert_mask_invariants(base_mask)
    _assert_mask_invariants(grad_mask)

    # Flat regions remain certain, while edge pixels enter U with gradient expansion
    assert base_mask.n_uncertain == 0
    assert grad_mask.n_uncertain > 0
    for x, _y in grad_mask.uncertain_pixels:
        assert x in (4, 5)
    assert grad_mask.b_plus[0, 0] == 0.0
    assert grad_mask.b_minus[0, 9] == 1.0

    # Contrast-aware expansion increases uncertainty on low-contrast images
    low_contrast = [[0.42 if x < 5 else 0.58 for x in range(10)] for _ in range(8)]
    hi_contrast = [[0.05 if x < 5 else 0.95 for x in range(10)] for _ in range(8)]
    cfg_contrast = seg.SegmentationConfig(
        threshold=0.5,
        band_half_width=0.05,
        contrast_weight=1.0,
        auto_polarity=False,
    )
    m_low = seg.segment_bounded(low_contrast, cfg_contrast)
    m_hi = seg.segment_bounded(hi_contrast, cfg_contrast)
    _assert_mask_invariants(m_low)
    _assert_mask_invariants(m_hi)
    assert m_low.n_uncertain > m_hi.n_uncertain


# ---------------------------------------------------------------------------
# 2. Monotonic Clamping & refine_pixels (Partial Order <=)
# ---------------------------------------------------------------------------


def test_clamp_pixel_interval_contract_and_adversarial_proposals() -> None:
    assert seg.clamp_pixel_interval(0.2, 0.8, 0.3, 0.7) == (0.3, 0.7)
    # Out-of-bounds widening proposals clamp strictly to [0.2, 0.8]
    assert seg.clamp_pixel_interval(0.2, 0.8, -0.5, 1.5) == (0.2, 0.8)
    # Proposal wholly above upper bound collapses to [0.8, 0.8]
    assert seg.clamp_pixel_interval(0.2, 0.8, 0.9, 1.0) == (0.8, 0.8)
    # Proposal wholly below lower bound collapses to [0.2, 0.2]
    assert seg.clamp_pixel_interval(0.2, 0.8, 0.0, 0.1) == (0.2, 0.2)
    # Inverted proposal (p_lo > p_hi) stays valid and inside [0.2, 0.8]
    lo, hi = seg.clamp_pixel_interval(0.2, 0.8, 0.9, 0.1)
    assert 0.2 <= lo <= hi <= 0.8
    # Already-certain pixel cannot move
    assert seg.clamp_pixel_interval(1.0, 1.0, 0.0, 0.0) == (1.0, 1.0)

    with pytest.raises(ValueError, match="finite"):
        seg.clamp_pixel_interval(0.2, 0.8, float("nan"), 0.5)
    with pytest.raises(ValueError, match="inverted"):
        seg.clamp_pixel_interval(0.8, 0.2, 0.3, 0.5)


@pytest.mark.parametrize("mode", ["binary", "continuous"])
def test_refine_pixels_monotonicity_immutability_and_convergence(mode: str) -> None:
    # Blurry 12x14 rectangle with wide transition band
    grid = []
    for y in range(12):
        row = []
        for x in range(14):
            dx = abs(x - 6.5)
            dy = abs(y - 5.5)
            d = max(dx / 3.5, dy / 3.0)
            val = max(0.05, min(0.95, 1.15 - 0.85 * d))
            row.append(val)
        grid.append(row)

    cfg = seg.SegmentationConfig(
        band_half_width=0.18,
        mode=mode,
        auto_polarity=True,
        refinement_shrink_factor=0.5,
    )
    m0 = seg.segment_bounded(grid, cfg)
    _assert_mask_invariants(m0)
    assert m0.n_uncertain > 4

    snap_lo = m0.b_minus.tolist()
    snap_hi = m0.b_plus.tolist()

    # Refine half the uncertain pixels (with duplicates and unsorted order) + a certain pixel
    first_half = list(m0.uncertain_pixels[: m0.n_uncertain // 2])
    coords = list(reversed(first_half)) + [first_half[0], (0, 0)]
    m1 = seg.refine_pixels(m0, coords, config=cfg)
    _assert_mask_invariants(m1)
    _assert_refinement_partial_order(m0, m1)

    # Original mask must remain unmutated
    assert m0.b_minus.tolist() == snap_lo
    assert m0.b_plus.tolist() == snap_hi

    # Unrequested uncertain pixels remain unchanged
    requested = set(first_half)
    for x, y in m0.uncertain_pixels:
        if (x, y) not in requested:
            assert m1.b_minus[y, x] == m0.b_minus[y, x]
            assert m1.b_plus[y, x] == m0.b_plus[y, x]

    if mode == "binary":
        assert m1.n_uncertain == m0.n_uncertain - len(requested)
        # Refining remaining uncertain pixels collapses U to empty
        m2 = seg.refine_pixels(m1, m1.uncertain_pixels, config=cfg)
        _assert_mask_invariants(m2)
        _assert_refinement_partial_order(m1, m2)
        assert m2.uncertain_pixels == ()
    else:
        # Continuous refinement strictly contracts total uncertainty width
        assert m1.total_uncertainty_width < m0.total_uncertainty_width
        # shrink_factor=0.0 resolves requested pixels completely
        m2 = seg.refine_pixels(m1, m1.uncertain_pixels, shrink_factor=0.0)
        _assert_mask_invariants(m2)
        _assert_refinement_partial_order(m1, m2)
        assert m2.uncertain_pixels == ()


def test_refine_pixels_adversarial_proposed_bounds_and_explicit_image_fallback() -> None:
    grid = [
        [0.10, 0.10, 0.10, 0.10, 0.10],
        [0.10, 0.46, 0.54, 0.90, 0.10],
        [0.10, 0.50, 0.90, 0.90, 0.10],
        [0.10, 0.10, 0.10, 0.10, 0.10],
    ]
    cfg = seg.SegmentationConfig(
        threshold=0.50,
        band_half_width=0.10,
        mode="continuous",
        auto_polarity=False,
    )
    m0 = seg.segment_bounded(grid, cfg)
    _assert_mask_invariants(m0)
    assert len(m0.uncertain_pixels) >= 2

    p0, p1 = m0.uncertain_pixels[0], m0.uncertain_pixels[1]
    adversarial = {
        p0: (-10.0, 10.0),  # tries to widen outside [0, 1]
        p1: (0.95, 0.05),  # inverted bounds
        (0, 0): (1.0, 1.0),  # already-certain background must stay (0, 0)
    }
    m1 = seg.refine_pixels(m0, [p0, p1, (0, 0)], proposed_bounds=adversarial)
    _assert_mask_invariants(m1)
    _assert_refinement_partial_order(m0, m1)
    assert m1.b_minus[0, 0] == 0.0 and m1.b_plus[0, 0] == 0.0

    # Test explicit image fallback when score_map is stripped
    stripped = seg.BoundedMask(
        b_minus=m0.b_minus,
        b_plus=m0.b_plus,
        uncertain_pixels=m0.uncertain_pixels,
        threshold=m0.threshold,
        band_half_width=m0.band_half_width,
        height=m0.height,
        width=m0.width,
        mode=m0.mode,
        m00_lower=m0.m00_lower,
        m00_upper=m0.m00_upper,
        is_degenerate=m0.is_degenerate,
        score_map=None,
        polarity_inverted=m0.polarity_inverted,
        segmentation_mode=m0.segmentation_mode,
        epsilon_m00=m0.epsilon_m00,
    )
    with pytest.raises(ValueError, match="score_map"):
        seg.refine_pixels(stripped, [p0])

    m_from_img = seg.refine_pixels(stripped, [p0], image=grid)
    m_from_map = seg.refine_pixels(m0, [p0])
    assert m_from_img.b_minus.tolist() == m_from_map.b_minus.tolist()
    assert m_from_img.b_plus.tolist() == m_from_map.b_plus.tolist()

    # Invalid coordinates rejected
    with pytest.raises(ValueError, match="out of bounds"):
        seg.refine_pixels(m0, [(5, 0)])
    with pytest.raises(ValueError, match="out of bounds"):
        seg.refine_pixels(m0, [(0, -1)])
    with pytest.raises(ValueError, match="integers"):
        seg.refine_pixels(m0, [(True, 0)])  # type: ignore[list-item]


def test_refine_pixels_degenerate_mass_recovery_and_window_5() -> None:
    """Low-contrast mask starting with M_00^- = 0 recovers M_00^- > eps under refinement."""
    h, w = 10, 10
    grid = [[0.46] * w for _ in range(h)]
    fg_coords: list[tuple[int, int]] = []
    for y in range(3, 7):
        for x in range(3, 7):
            grid[y][x] = 0.54
            fg_coords.append((x, y))

    cfg = seg.SegmentationConfig(
        threshold=0.50,
        band_half_width=0.08,
        mode="binary",
        auto_polarity=False,
    )
    m0 = seg.segment_bounded(grid, cfg)
    _assert_mask_invariants(m0)
    assert m0.m00_lower == 0.0
    assert m0.m00_upper == float(h * w)
    assert m0.is_degenerate is True

    m1 = seg.refine_pixels(m0, fg_coords, window_size=5)
    _assert_mask_invariants(m1)
    _assert_refinement_partial_order(m0, m1)
    assert m1.m00_lower > m1.epsilon_m00
    assert m1.is_degenerate is False

    summary = m1.to_summary_dict()
    assert summary["is_degenerate"] is False
    assert summary["m00_lower"] == pytest.approx(m1.m00_lower)
    assert summary["n_uncertain"] == m1.n_uncertain


def test_float2d_array_api_and_float_255_normalization() -> None:
    arr = seg.Float2DArray([0.1, 0.2, 0.3, 0.4, 0.5, 0.6], (2, 3))
    assert arr.shape == (2, 3)
    assert arr.ndim == 2
    assert arr.size == 6
    assert len(arr) == 2
    assert arr[0, 2] == pytest.approx(0.3)
    assert arr[-1, -1] == pytest.approx(0.6)
    assert arr[-1] == [0.4, 0.5, 0.6]
    assert list(arr) == [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]
    assert arr.copy() == arr
    with pytest.raises(IndexError):
        _ = arr[2, 0]

    # Float [0, 255] normalizes identically to uint8 [0, 255], while float [0, 1] stays unscaled
    f255 = [[0.0, 255.0], [51.0, 204.0]]
    f01 = [[0.0, 1.0], [0.2, 0.8]]
    n255, _ = seg.normalize_image(f255)
    n01, _ = seg.normalize_image(f01)
    for row_a, row_b in zip(n255.tolist(), n01.tolist(), strict=True):
        assert row_a == pytest.approx(row_b, abs=1e-12)


# ---------------------------------------------------------------------------
# 3. Input Normalization, BT.601 Luminance, Dark uint8 Continuity, Guards
# ---------------------------------------------------------------------------


def test_bt601_luminance_and_all_supported_input_containers() -> None:
    # 3x4 RGB image with known BT.601 values
    rgb_list = [
        [[255, 0, 0], [0, 255, 0], [0, 0, 255], [255, 255, 255]],
        [[0, 0, 0], [100, 150, 200], [50, 100, 150], [200, 100, 50]],
        [[10, 20, 30], [30, 20, 10], [128, 128, 128], [64, 192, 32]],
    ]
    rgba_list = [[px + [42] for px in row] for row in rgb_list]
    rgb_bytes = bytearray(ch for row in rgb_list for px in row for ch in px)
    u8_rgb = ds.Uint8Image(rgb_bytes, (3, 4, 3))

    lum_list = seg.to_bt601_luminance(rgb_list)
    lum_rgba = seg.to_bt601_luminance(rgba_list)
    lum_u8 = seg.to_bt601_luminance(u8_rgb)

    assert lum_list.tolist() == lum_rgba.tolist()
    assert lum_list.tolist() == lum_u8.tolist()

    # Exact BT.601 weights check
    assert lum_list[0, 0] == pytest.approx(0.299, abs=1e-12)
    assert lum_list[0, 1] == pytest.approx(0.587, abs=1e-12)
    assert lum_list[0, 2] == pytest.approx(0.114, abs=1e-12)
    assert lum_list[0, 3] == pytest.approx(1.0, abs=1e-12)
    assert lum_list[1, 0] == pytest.approx(0.0, abs=1e-12)
    expected_mix = (0.299 * 100 + 0.587 * 150 + 0.114 * 200) / 255.0
    assert lum_list[1, 1] == pytest.approx(expected_mix, abs=1e-12)

    # 3D single-channel (H, W, 1) matches 2D (H, W)
    gray_2d = [[0, 255], [51, 204]]
    gray_3d = [[[0], [255]], [[51], [204]]]
    assert seg.to_bt601_luminance(gray_2d).tolist() == seg.to_bt601_luminance(gray_3d).tolist()

    # Boolean grid stays in {0.0, 1.0} rather than {0, 1/255}
    bool_grid = [[False, True], [True, False]]
    norm_bool, ch = seg.normalize_image(bool_grid)
    assert ch == 1
    assert norm_bool.tolist() == [[0.0, 1.0], [1.0, 0.0]]


def test_dark_uint8_continuity_max_1_vs_max_2() -> None:
    """Dark uint8 images with max == 1 must scale by 1/255, never jumping 127.5x."""
    h, w = 8, 8
    raw1 = bytearray(h * w)
    raw2 = bytearray(h * w)
    for y in range(2, 6):
        for x in range(2, 6):
            raw1[y * w + x] = 1
            raw2[y * w + x] = 2

    candidates: list[tuple[Any, Any]] = [
        (ds.Uint8Image(raw1, (h, w)), ds.Uint8Image(raw2, (h, w))),
        (ds.Uint8Image(raw1, (h, w)).tolist(), ds.Uint8Image(raw2, (h, w)).tolist()),
    ]
    if seg.np is not None:
        arr1 = seg.np.frombuffer(bytes(raw1), dtype=seg.np.uint8).reshape((h, w)).copy()
        arr2 = seg.np.frombuffer(bytes(raw2), dtype=seg.np.uint8).reshape((h, w)).copy()
        candidates.append((arr1, arr2))

    cfg_v0 = seg.SegmentationConfig(band_half_width=0.0, auto_polarity=True)
    for img1, img2 in candidates:
        lum1 = seg.to_bt601_luminance(img1)
        lum2 = seg.to_bt601_luminance(img2)
        assert lum1[3, 3] == pytest.approx(1.0 / 255.0, abs=1e-15)
        assert lum2[3, 3] == pytest.approx(2.0 / 255.0, abs=1e-15)
        assert lum2[3, 3] / lum1[3, 3] == pytest.approx(2.0, abs=1e-12)

        m1 = seg.segment_bounded(img1, cfg_v0)
        m2 = seg.segment_bounded(img2, cfg_v0)
        _assert_mask_invariants(m1)
        _assert_mask_invariants(m2)
        assert m1.threshold == pytest.approx(0.5 / 255.0, abs=1e-12)
        assert m2.threshold == pytest.approx(1.0 / 255.0, abs=1e-12)
        assert m2.threshold / m1.threshold == pytest.approx(2.0, abs=1e-12)
        assert m1.m00_lower == 16.0
        assert m2.m00_lower == 16.0


def test_invalid_inputs_raise_clear_value_errors() -> None:
    bad_inputs: list[Any] = [
        [],
        [[]],
        [1, 2, 3],
        [[1, 2], [3]],
        [[[1, 2, 3], [1, 2]]],
        [[[1, 2], [3, 4]]],  # 2 channels unsupported
        [[[1, 2, 3, 4, 5]]],  # 5 channels unsupported
        [[[[1, 2, 3]]]],  # 4D single-image rejected
        [[0.0, float("nan")], [0.5, 1.0]],
        [[0.0, float("inf")], [0.5, 1.0]],
        [[0.0, float("-inf")], [0.5, 1.0]],
        [[[0.2, 0.3, 0.4, float("nan")]]],  # NaN in alpha rejected
        "not_an_image",
        [["a", "b"], ["c", "d"]],
    ]
    if seg.np is not None:
        bad_inputs.extend(
            [
                seg.np.zeros((1, 8, 8, 3), dtype=seg.np.uint8),  # 4D batch array
                seg.np.zeros((0, 8), dtype=seg.np.uint8),
                seg.np.array([[0.0, seg.np.nan], [0.5, 1.0]], dtype=seg.np.float64),
                seg.np.array([[0.0, seg.np.inf], [0.5, 1.0]], dtype=seg.np.float64),
                seg.np.zeros((4, 4, 2), dtype=seg.np.uint8),
            ]
        )

    for bad in bad_inputs:
        with pytest.raises(ValueError):
            seg.segment_bounded(bad)

    # Config validation guards
    with pytest.raises(ValueError):
        seg.SegmentationConfig(band_half_width=-0.1)
    with pytest.raises(ValueError):
        seg.SegmentationConfig(mode="soft")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        seg.SegmentationConfig(threshold=1.5)
    with pytest.raises(ValueError):
        seg.SegmentationConfig(noise_filter="gaussian")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        seg.SegmentationConfig(segmentation_mode="hsv")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        seg.SegmentationConfig(refinement_window=4)
    with pytest.raises(ValueError):
        seg.SegmentationConfig(refinement_shrink_factor=1.0)


# ---------------------------------------------------------------------------
# 4. Edge Cases: Blank, Single-Pixel, Non-Square, Corner Salt, Denoise, Color
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fill_val", [0, 128, 255])
@pytest.mark.parametrize("mode", ["binary", "continuous"])
@pytest.mark.parametrize("delta", [0.0, 0.05])
def test_blank_and_constant_images_are_degenerate(
    fill_val: int,
    mode: str,
    delta: float,
) -> None:
    gray = [[fill_val] * 10 for _ in range(8)]
    rgb = [[[fill_val, fill_val, fill_val]] * 10 for _ in range(8)]
    cfg = seg.SegmentationConfig(band_half_width=delta, mode=mode)

    for img in (gray, rgb):
        mask = seg.segment_bounded(img, cfg)
        _assert_mask_invariants(mask)
        assert mask.m00_lower == 0.0
        assert mask.m00_upper == 0.0
        assert mask.is_degenerate is True
        assert mask.uncertain_pixels == ()

    # Constant 1x1 image also handled safely
    tiny = seg.segment_bounded([[fill_val]], cfg)
    _assert_mask_invariants(tiny)
    assert tiny.is_degenerate is True


@pytest.mark.parametrize("bright_fg", [True, False])
def test_single_pixel_foreground_segments_cleanly(bright_fg: bool) -> None:
    bg = 10 if bright_fg else 245
    fg = 245 if bright_fg else 10
    grid = [[bg] * 12 for _ in range(10)]
    grid[4][7] = fg  # y=4, x=7

    mask = seg.segment_bounded(
        grid,
        seg.SegmentationConfig(band_half_width=0.05, auto_polarity=True),
    )
    _assert_mask_invariants(mask)
    assert mask.is_degenerate is False
    assert mask.polarity_inverted is (not bright_fg)
    assert mask.m00_lower == 1.0
    assert mask.m00_upper == 1.0
    assert mask.b_minus[4, 7] == 1.0
    assert mask.b_plus[4, 7] == 1.0
    assert mask.b_plus[0, 0] == 0.0


def test_non_square_images_preserve_shape_and_xy_coordinate_convention() -> None:
    # Height=16, Width=28; place uncertain stripe at x=20, y=3..12
    h, w = 16, 28
    grid = [[0.10] * w for _ in range(h)]
    for y in range(3, 13):
        for x in range(18, 25):
            grid[y][x] = 0.90
        grid[y][20] = 0.50

    mask = seg.segment_bounded(
        grid,
        seg.SegmentationConfig(threshold=0.50, band_half_width=0.08, auto_polarity=False),
    )
    _assert_mask_invariants(mask)
    assert mask.height == h and mask.width == w
    assert mask.uncertain_pixels == tuple((20, y) for y in range(3, 13))

    refined = seg.refine_pixels(mask, [(20, 5), (20, 6)])
    _assert_mask_invariants(refined)
    _assert_refinement_partial_order(mask, refined)
    assert (20, 5) not in refined.uncertain_pixels
    assert (20, 6) not in refined.uncertain_pixels


@pytest.mark.parametrize("n_corrupt_corners", [2, 3, 4])
def test_auto_polarity_not_inverted_by_corner_salt_or_pepper_noise(
    n_corrupt_corners: int,
) -> None:
    h, w = 24, 28
    corners = [(0, 0), (0, w - 1), (h - 1, 0), (h - 1, w - 1)]

    # Bright shape on dark background + 2..4 salt (255) corners -> must NOT invert
    bright_on_dark = [[20] * w for _ in range(h)]
    for y in range(6, 18):
        for x in range(8, 20):
            bright_on_dark[y][x] = 230
    for cy, cx in corners[:n_corrupt_corners]:
        bright_on_dark[cy][cx] = 255

    m_bright = seg.segment_bounded(
        bright_on_dark,
        seg.SegmentationConfig(band_half_width=0.05, auto_polarity=True),
    )
    _assert_mask_invariants(m_bright)
    assert m_bright.polarity_inverted is False
    assert m_bright.b_minus[12, 14] == 1.0
    assert m_bright.b_plus[2, 14] == 0.0

    # Dark shape on bright background + 2..4 pepper (0) corners -> MUST invert cleanly
    dark_on_bright = [[235] * w for _ in range(h)]
    for y in range(6, 18):
        for x in range(8, 20):
            dark_on_bright[y][x] = 25
    for cy, cx in corners[:n_corrupt_corners]:
        dark_on_bright[cy][cx] = 0

    m_dark = seg.segment_bounded(
        dark_on_bright,
        seg.SegmentationConfig(band_half_width=0.05, auto_polarity=True),
    )
    _assert_mask_invariants(m_dark)
    assert m_dark.polarity_inverted is True
    assert m_dark.b_minus[12, 14] == 1.0
    assert m_dark.b_plus[2, 14] == 0.0


def test_median9_network_zero_one_principle_and_spatial_filters() -> None:
    # By Knuth's 0-1 Principle, exact median on all 2^9 = 512 binary inputs proves
    # exact median on all real inputs.
    for bits in range(512):
        vals = [float((bits >> i) & 1) for i in range(9)]
        assert seg._median9(*vals) == sorted(vals)[4]

    # Single-pixel salt & pepper spikes removed completely by median_3x3
    h, w = 16, 16
    grid = [[20] * w for _ in range(h)]
    for y in range(4, 12):
        for x in range(4, 12):
            grid[y][x] = 230
    grid[2][2] = 255  # isolated salt in background
    grid[8][8] = 0  # isolated pepper inside foreground

    m_raw = seg.segment_bounded(
        grid,
        seg.SegmentationConfig(noise_filter="none", band_half_width=0.05),
    )
    m_med = seg.segment_bounded(
        grid,
        seg.SegmentationConfig(noise_filter="median_3x3", band_half_width=0.05),
    )
    m_box = seg.segment_bounded(
        grid,
        seg.SegmentationConfig(noise_filter="box_3x3", band_half_width=0.05),
    )
    _assert_mask_invariants(m_raw)
    _assert_mask_invariants(m_med)
    _assert_mask_invariants(m_box)

    # Without filtering, salt pixel is falsely foreground and pepper pixel is falsely background
    assert m_raw.b_minus[2, 2] == 1.0
    assert m_raw.b_plus[8, 8] == 0.0

    # With median_3x3, isolated impulses are eliminated cleanly (and the 4 sharp
    # square corners are mathematically rounded by a 3x3 median: 64 - 4 = 60).
    assert m_med.b_plus[2, 2] == 0.0
    assert m_med.b_minus[8, 8] == 1.0
    assert m_med.m00_lower == 60.0
    assert m_med.m00_upper == 60.0

    # Box filter averages interior pepper pixel: (8*230 + 0) / (9*255) ~= 0.8017 -> still fg
    assert m_box.b_minus[8, 8] == 1.0
    assert m_box.b_plus[2, 2] == 0.0


def test_color_distance_segments_isoluminant_rgb_shape() -> None:
    # Red background (255, 0, 0): BT.601 luminance = 0.299 * 255 = 76.245
    # Green foreground (0, 130, 0): BT.601 luminance = 0.587 * 130 = 76.310
    # Luminance gap is only ~0.00025 in [0, 1]!
    h, w = 24, 24
    bg_rgb = [255, 0, 0]
    fg_rgb = [0, 130, 0]
    img = [[list(bg_rgb) for _ in range(w)] for _ in range(h)]
    gt_fg: set[tuple[int, int]] = set()
    for y in range(6, 18):
        for x in range(6, 18):
            img[y][x] = list(fg_rgb)
            gt_fg.add((x, y))

    # Corrupt all 4 corners with white salt noise to verify robust RGB border median
    for cy, cx in ((0, 0), (0, w - 1), (h - 1, 0), (h - 1, w - 1)):
        img[cy][cx] = [255, 255, 255]

    m_gray = seg.segment_bounded(
        img,
        seg.SegmentationConfig(
            segmentation_mode="grayscale",
            band_half_width=0.05,
            noise_filter="median_3x3",
        ),
    )
    m_color_raw = seg.segment_bounded(
        img,
        seg.SegmentationConfig(
            segmentation_mode="color_distance",
            band_half_width=0.05,
            noise_filter="none",
        ),
    )
    m_color = seg.segment_bounded(
        img,
        seg.SegmentationConfig(
            segmentation_mode="color_distance",
            band_half_width=0.05,
            noise_filter="median_3x3",
        ),
    )
    _assert_mask_invariants(m_gray)
    _assert_mask_invariants(m_color_raw)
    _assert_mask_invariants(m_color)

    # Grayscale mode fails to certify any foreground due to isoluminance (< 0.001 contrast)
    assert m_gray.is_degenerate is True
    assert m_gray.m00_lower == 0.0

    # Without median filtering, border median still resists the 4 white corners and
    # every pixel of the 12x12 isoluminant square is certified foreground.
    assert m_color_raw.is_degenerate is False
    for x, y in gt_fg:
        assert m_color_raw.b_minus[y, x] == 1.0

    # With median_3x3, the 4 corner impulses vanish and the 12x12 square is recovered
    # (144 - 4 median-rounded corners = 140 pixels, 0 background false positives).
    assert m_color.is_degenerate is False
    assert m_color.segmentation_mode == "color_distance"
    square_corners = {(6, 6), (17, 6), (6, 17), (17, 17)}
    expected_med_fg = gt_fg - square_corners
    assert m_color.m00_lower == float(len(expected_med_fg))
    assert m_color.m00_upper == float(len(expected_med_fg))
    for y in range(h):
        for x in range(w):
            expected = 1.0 if (x, y) in expected_med_fg else 0.0
            assert m_color.b_minus[y, x] == expected
            assert m_color.b_plus[y, x] == expected


# ---------------------------------------------------------------------------
# 5. Integration with 01_dataset_preparation.py Synthetic Shapes & Perturbations
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("grayscale", [True, False])
def test_integration_with_synthetic_shapes_and_perturbations(grayscale: bool) -> None:
    clean = ds.render_geometric_shape(
        "star",
        resolution=(48, 56),
        size_ratio=0.34,
        rotation_deg=25.0,
        grayscale=grayscale,
    )
    noisy = ds.apply_noise(clean, level=0.20, mode="gaussian", seed=42)
    salt_pepper = ds.apply_noise(clean, level=0.06, mode="salt_pepper", seed=42)
    illum = ds.apply_illumination(clean, alpha=0.65, beta=-20.0, gradient=0.35)
    occluded = ds.apply_partial_occlusion(clean, fraction=0.15, seed=42, fill_value=0)
    blurred = ds.apply_motion_blur(clean, kernel_size=7, angle_deg=30.0)

    cfg = seg.SegmentationConfig(
        band_half_width=0.08,
        mode="binary",
        gradient_weight=0.10,
        auto_polarity=True,
    )
    m_clean = seg.segment_bounded(clean, cfg)
    m_noisy = seg.segment_bounded(noisy, cfg)
    m_illum = seg.segment_bounded(illum, cfg)
    m_occl = seg.segment_bounded(occluded, cfg)
    m_blur = seg.segment_bounded(blurred, cfg)

    for mask in (m_clean, m_noisy, m_illum, m_occl, m_blur):
        _assert_mask_invariants(mask)
        assert not mask.is_degenerate

    # Perturbations that blur/degrade boundaries expand the uncertain pixel set U
    assert m_blur.n_uncertain > m_clean.n_uncertain
    assert m_noisy.n_uncertain > m_clean.n_uncertain

    # Gradient-aware uncertainty tracks sharp occlusion boundaries too
    m_occl_grad = seg.segment_bounded(
        occluded,
        seg.SegmentationConfig(
            band_half_width=0.10,
            mode="binary",
            gradient_weight=0.60,
            auto_polarity=True,
        ),
    )
    _assert_mask_invariants(m_occl_grad)
    assert m_occl_grad.n_uncertain > 0

    # Refining uncertain pixels on perturbed masks shrinks U monotonically
    for perturbed_mask in (m_blur, m_noisy, m_illum, m_occl_grad):
        if perturbed_mask.n_uncertain > 0:
            step1 = seg.refine_pixels(
                perturbed_mask,
                perturbed_mask.uncertain_pixels[: min(25, perturbed_mask.n_uncertain)],
                config=cfg,
            )
            _assert_mask_invariants(step1)
            _assert_refinement_partial_order(perturbed_mask, step1)
            assert step1.n_uncertain < perturbed_mask.n_uncertain

    # Continuous mode works cleanly across perturbed synthetic shapes too
    m_blur_cont = seg.segment_bounded(
        blurred,
        seg.SegmentationConfig(band_half_width=0.10, mode="continuous"),
    )
    _assert_mask_invariants(m_blur_cont)
    assert not m_blur_cont.is_degenerate
    assert m_blur_cont.n_uncertain > 0

    # Median filtering reduces salt-and-pepper noise uncertainty & artifacts
    m_sp_raw = seg.segment_bounded(
        salt_pepper,
        seg.SegmentationConfig(band_half_width=0.06, noise_filter="none"),
    )
    m_sp_med = seg.segment_bounded(
        salt_pepper,
        seg.SegmentationConfig(band_half_width=0.06, noise_filter="median_3x3"),
    )
    _assert_mask_invariants(m_sp_raw)
    _assert_mask_invariants(m_sp_med)
    assert not m_sp_med.is_degenerate
    # Compare foreground core error against clean mask
    clean_hard = seg.segment_bounded(clean, seg.SegmentationConfig(band_half_width=0.0))
    err_raw = sum(
        abs(m_sp_raw.b_minus[y, x] - clean_hard.b_minus[y, x])
        for y in range(48)
        for x in range(56)
    )
    err_med = sum(
        abs(m_sp_med.b_minus[y, x] - clean_hard.b_minus[y, x])
        for y in range(48)
        for x in range(56)
    )
    assert err_med < err_raw


# ---------------------------------------------------------------------------
# 6. OpCounter Tracking & metrics.py Integration
# ---------------------------------------------------------------------------


def test_op_counter_tracks_actual_executed_branches_and_metrics_measure_ops() -> None:
    gray = ds.render_geometric_shape("circle", resolution=(32, 32), grayscale=True)
    rgb = ds.render_geometric_shape("circle", resolution=(32, 32), grayscale=False)
    blurred = ds.apply_motion_blur(gray, kernel_size=5, angle_deg=0.0)

    c_gray = metrics.OpCounter(big_o="O(HW)")
    seg.segment_bounded(gray, seg.SegmentationConfig(band_half_width=0.05), op_counter=c_gray)

    c_rgb = metrics.OpCounter(big_o="O(HW)")
    seg.segment_bounded(rgb, seg.SegmentationConfig(band_half_width=0.05), op_counter=c_rgb)
    assert c_rgb.flops > c_gray.flops
    assert c_rgb.memory_reads > c_gray.memory_reads

    c_fixed_tau = metrics.OpCounter(big_o="O(HW)")
    seg.segment_bounded(
        gray,
        seg.SegmentationConfig(threshold=0.5, band_half_width=0.05),
        op_counter=c_fixed_tau,
    )
    assert c_fixed_tau.total_ops < c_gray.total_ops

    c_med = metrics.OpCounter(big_o="O(HW)")
    seg.segment_bounded(
        gray,
        seg.SegmentationConfig(band_half_width=0.05, noise_filter="median_3x3"),
        op_counter=c_med,
    )
    assert c_med.comparisons > c_gray.comparisons

    c_v0 = metrics.OpCounter(big_o="O(HW)")
    seg.segment_bounded(gray, seg.SegmentationConfig(band_half_width=0.0), op_counter=c_v0)
    assert c_v0.total_ops < c_gray.total_ops

    # refine_pixels scales with actually refined uncertain pixels
    m_blur = seg.segment_bounded(blurred, seg.SegmentationConfig(band_half_width=0.10))
    assert m_blur.n_uncertain >= 5

    c_ref_certain = metrics.OpCounter(big_o="O(k)")
    seg.refine_pixels(m_blur, [(0, 0)], op_counter=c_ref_certain)

    c_ref_uncertain = metrics.OpCounter(big_o="O(k)")
    seg.refine_pixels(m_blur, m_blur.uncertain_pixels[:5], op_counter=c_ref_uncertain)
    assert c_ref_uncertain.total_ops > c_ref_certain.total_ops
    assert c_ref_uncertain.flops > c_ref_certain.flops

    # metrics.measure_ops integration (must not double-count n_images)
    masks, report = metrics.measure_ops(
        lambda img, counter: seg.segment_bounded(img, op_counter=counter),
        [gray, blurred],
        big_o="O(HW)",
    )
    assert len(masks) == 2
    assert report.n_images == 2
    assert report.total_ops > 0
    assert report.ops_per_image == pytest.approx(report.total_ops / 2.0)


# ---------------------------------------------------------------------------
# 7. Exact NumPy vs. Pure-Stdlib Parity
# ---------------------------------------------------------------------------


def test_numpy_vs_stdlib_exact_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    if seg.np is None:
        pytest.skip("NumPy not installed; pure-stdlib path is already exercised by all tests.")

    np_mod = seg.np
    circle_gray = ds.render_geometric_shape("circle", resolution=(28, 36), grayscale=True)
    star_rgb = ds.render_geometric_shape("star", resolution=(24, 32), grayscale=False)
    blurred_gray = ds.apply_motion_blur(circle_gray, kernel_size=5, angle_deg=20.0)
    noisy_rgb = ds.apply_noise(star_rgb, level=0.08, mode="gaussian", seed=7)

    # Dark uint8 (max == 1) and inverted polarity image
    dark_u8 = np_mod.zeros((10, 12), dtype=np_mod.uint8)
    dark_u8[3:7, 4:8] = 1

    inv_gray = (255 - circle_gray).astype(np_mod.uint8)
    inv_gray[0, 0] = 0
    inv_gray[0, -1] = 0
    inv_gray[-1, 0] = 0

    # Isoluminant RGBA float image
    iso_rgba = np_mod.zeros((16, 20, 4), dtype=np_mod.float64)
    iso_rgba[:, :, 0] = 1.0
    iso_rgba[:, :, 3] = 0.75
    iso_rgba[4:12, 5:15, 0] = 0.0
    iso_rgba[4:12, 5:15, 1] = 130.0 / 255.0

    # Constant blank image
    blank = np_mod.full((8, 10), 120, dtype=np_mod.uint8)

    cases: list[tuple[Any, Any]] = [
        (blurred_gray, seg.SegmentationConfig(band_half_width=0.08, mode="binary")),
        (blurred_gray, seg.SegmentationConfig(band_half_width=0.10, mode="continuous")),
        (
            blurred_gray,
            seg.SegmentationConfig(
                band_half_width=0.06,
                mode="binary",
                gradient_weight=0.20,
                contrast_weight=0.30,
            ),
        ),
        (
            blurred_gray,
            seg.SegmentationConfig(
                band_half_width=0.06,
                mode="continuous",
                gradient_weight=0.15,
            ),
        ),
        (blurred_gray, seg.SegmentationConfig(band_half_width=0.0, mode="binary")),
        (noisy_rgb, seg.SegmentationConfig(band_half_width=0.07, noise_filter="median_3x3")),
        (noisy_rgb, seg.SegmentationConfig(band_half_width=0.07, noise_filter="box_3x3")),
        (inv_gray, seg.SegmentationConfig(band_half_width=0.05, auto_polarity=True)),
        (dark_u8, seg.SegmentationConfig(band_half_width=0.0, auto_polarity=True)),
        (
            iso_rgba,
            seg.SegmentationConfig(
                segmentation_mode="color_distance",
                noise_filter="median_3x3",
                band_half_width=0.06,
                mode="continuous",
            ),
        ),
        (blank, seg.SegmentationConfig(band_half_width=0.05)),
    ]

    for img, cfg in cases:
        c_np = metrics.OpCounter()
        monkeypatch.setattr(seg, "np", np_mod)
        m_np = seg.segment_bounded(img, cfg, op_counter=c_np)

        c_py = metrics.OpCounter()
        monkeypatch.setattr(seg, "np", None)
        m_py = seg.segment_bounded(img, cfg, op_counter=c_py)

        assert isinstance(m_np.b_minus, np_mod.ndarray)
        assert isinstance(m_py.b_minus, seg.Float2DArray)

        _assert_mask_invariants(m_np)
        _assert_mask_invariants(m_py)

        assert m_np.height == m_py.height
        assert m_np.width == m_py.width
        assert m_np.mode == m_py.mode
        assert m_np.polarity_inverted == m_py.polarity_inverted
        assert m_np.is_degenerate == m_py.is_degenerate
        assert m_np.threshold == pytest.approx(m_py.threshold, abs=1e-14)
        assert m_np.uncertain_pixels == m_py.uncertain_pixels
        assert m_np.m00_lower == pytest.approx(m_py.m00_lower, abs=1e-12)
        assert m_np.m00_upper == pytest.approx(m_py.m00_upper, abs=1e-12)

        np_lo = m_np.b_minus.tolist()
        py_lo = m_py.b_minus.tolist()
        np_hi = m_np.b_plus.tolist()
        py_hi = m_py.b_plus.tolist()
        for y in range(m_np.height):
            for x in range(m_np.width):
                if cfg.mode == "binary":
                    assert np_lo[y][x] == py_lo[y][x]
                    assert np_hi[y][x] == py_hi[y][x]
                else:
                    assert np_lo[y][x] == pytest.approx(py_lo[y][x], abs=1e-14)
                    assert np_hi[y][x] == pytest.approx(py_hi[y][x], abs=1e-14)

        # OpCounter exact parity between NumPy and pure-stdlib
        assert c_np.flops == c_py.flops
        assert c_np.int_ops == c_py.int_ops
        assert c_np.comparisons == c_py.comparisons
        assert c_np.memory_reads == c_py.memory_reads
        assert c_np.memory_writes == c_py.memory_writes

        # Refinement parity as well
        if m_np.n_uncertain > 0:
            subset = m_np.uncertain_pixels[: min(12, m_np.n_uncertain)]
            rc_np = metrics.OpCounter()
            monkeypatch.setattr(seg, "np", np_mod)
            r_np = seg.refine_pixels(m_np, subset, config=cfg, op_counter=rc_np)

            rc_py = metrics.OpCounter()
            monkeypatch.setattr(seg, "np", None)
            r_py = seg.refine_pixels(m_py, subset, config=cfg, op_counter=rc_py)

            assert r_np.uncertain_pixels == r_py.uncertain_pixels
            assert r_np.m00_lower == pytest.approx(r_py.m00_lower, abs=1e-12)
            assert r_np.m00_upper == pytest.approx(r_py.m00_upper, abs=1e-12)
            assert rc_np.to_report() == rc_py.to_report()
