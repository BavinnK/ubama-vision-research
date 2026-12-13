"""Unit tests for the M2 Zernike Moments (LUT-ready) baseline."""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path
from typing import Any

import pytest

ZERNIKE_PATH = Path(__file__).resolve().parents[1] / "src" / "03_zernike_moments.py"


def _load_zernike_module() -> Any:
    spec = importlib.util.spec_from_file_location("ubama_zernike_moments", ZERNIKE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


zm = _load_zernike_module()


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


def _make_l_shape(
    size: int,
    cx: float,
    cy: float,
    scale: float = 1.0,
    angle_deg: float = 0.0,
) -> list[list[float]]:
    arm_len = 16.0 * scale
    arm_thick = 6.0 * scale
    grid: list[list[float]] = []
    for y in range(size):
        row: list[float] = []
        for x in range(size):
            lx, ly = _inverse_rotate(x, y, cx, cy, angle_deg)
            in_vert = (-arm_len * 0.5 <= lx <= -arm_len * 0.5 + arm_thick) and (
                -arm_len * 0.6 <= ly <= arm_len * 0.6
            )
            in_horiz = (-arm_len * 0.5 <= lx <= arm_len * 0.5) and (
                arm_len * 0.6 - arm_thick <= ly <= arm_len * 0.6
            )
            row.append(1.0 if (in_vert or in_horiz) else 0.0)
        grid.append(row)
    return grid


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
            row.append(1.0 if (abs(lx) <= half_w and abs(ly) <= half_h) else 0.0)
        grid.append(row)
    return grid


def test_radial_polynomial_exact_formulas_and_validation() -> None:
    for rho in (0.0, 0.25, 0.5, 0.75, 1.0):
        assert zm.radial_polynomial(0, 0, rho) == pytest.approx(1.0)
        assert zm.radial_polynomial(1, 1, rho) == pytest.approx(rho)
        assert zm.radial_polynomial(2, 0, rho) == pytest.approx(2.0 * rho**2 - 1.0)
        assert zm.radial_polynomial(3, 1, rho) == pytest.approx(3.0 * rho**3 - 2.0 * rho)
        assert zm.radial_polynomial(4, 0, rho) == pytest.approx(
            6.0 * rho**4 - 6.0 * rho**2 + 1.0
        )

    for n, m in zm.zernike_orders(8):
        assert zm.radial_polynomial(n, m, 1.0) == pytest.approx(1.0)

    with pytest.raises(ValueError):
        zm.radial_polynomial(3, 2, 0.5)  # n - m odd
    with pytest.raises(ValueError):
        zm.radial_polynomial(2, 4, 0.5)  # m > n
    with pytest.raises(ValueError):
        zm.radial_polynomial(2, 0, 1.5)  # rho > 1


def test_lut_consistency_against_direct_analytical() -> None:
    img = _make_l_shape(64, 31.5, 31.5, scale=1.1, angle_deg=15.0)
    radial_lut = zm.RadialPolynomialLUT(max_order=8, n_bins=1024)
    basis_lut = zm.ZernikeBasisLUT(height=64, width=64, max_order=8)

    assert radial_lut.nbytes == len(radial_lut.orders) * 1024 * 8
    assert basis_lut.nbytes > 0

    direct = zm.compute_zernike_moments(img, max_order=8, normalize_pose=False)
    via_basis = zm.compute_zernike_moments(
        img, max_order=8, normalize_pose=False, basis_lut=basis_lut
    )
    via_radial = zm.compute_zernike_moments(
        img, max_order=8, normalize_pose=False, radial_lut=radial_lut
    )

    assert direct.used_lut == "none"
    assert via_basis.used_lut == "basis"
    assert via_radial.used_lut == "radial"

    for order in direct.orders:
        assert via_basis.moments[order].real == pytest.approx(
            direct.moments[order].real, rel=1e-11, abs=1e-12
        )
        assert via_basis.moments[order].imag == pytest.approx(
            direct.moments[order].imag, rel=1e-11, abs=1e-12
        )
    for m_dir, m_bas, m_rad in zip(
        direct.magnitudes, via_basis.magnitudes, via_radial.magnitudes, strict=True
    ):
        assert m_bas == pytest.approx(m_dir, rel=1e-11, abs=1e-12)
        assert m_rad == pytest.approx(m_dir, abs=1e-3)


def test_zernike_rotation_invariance_exact_and_continuous() -> None:
    base = _make_l_shape(64, 31.5, 31.5, scale=1.1, angle_deg=0.0)
    rot90 = _make_l_shape(64, 31.5, 31.5, scale=1.1, angle_deg=90.0)
    rot37 = _make_l_shape(64, 31.5, 31.5, scale=1.1, angle_deg=37.0)

    basis_lut = zm.ZernikeBasisLUT(height=64, width=64, max_order=6)
    res_base = zm.compute_zernike_moments(base, max_order=6, basis_lut=basis_lut)
    res_90 = zm.compute_zernike_moments(rot90, max_order=6, basis_lut=basis_lut)
    res_37 = zm.compute_zernike_moments(rot37, max_order=6, basis_lut=basis_lut)

    # 90-degree lattice rotation preserves complex moment magnitudes to numerical precision
    for a, b in zip(res_base.magnitudes, res_90.magnitudes, strict=True):
        assert a == pytest.approx(b, rel=1e-10, abs=1e-12)

    # Continuous 37-degree rotation preserves magnitudes closely across low/mid orders
    for a, b in zip(res_base.magnitudes, res_37.magnitudes, strict=True):
        assert b == pytest.approx(a, abs=0.025)


def test_zernike_pose_normalized_translation_and_scale_invariance() -> None:
    ref = _make_l_shape(96, 48.0, 48.0, scale=1.2, angle_deg=0.0)
    shifted = _make_l_shape(96, 60.0, 36.0, scale=1.2, angle_deg=45.0)
    scaled = _make_l_shape(96, 48.0, 48.0, scale=1.6, angle_deg=0.0)

    basis_lut = zm.ZernikeBasisLUT(height=64, width=64, max_order=6)
    radial_lut = zm.RadialPolynomialLUT(max_order=6, n_bins=512)

    f_ref = zm.extract_zernike_features(ref, max_order=6, normalize_pose=True, basis_lut=basis_lut)
    f_shift = zm.extract_zernike_features(
        shifted, max_order=6, normalize_pose=True, basis_lut=basis_lut
    )
    f_scale = zm.extract_zernike_features(
        scaled, max_order=6, normalize_pose=True, basis_lut=basis_lut
    )
    f_rad = zm.extract_zernike_features(
        shifted, max_order=6, normalize_pose=True, radial_lut=radial_lut
    )

    for a, b, c in zip(f_ref, f_shift, f_scale, strict=True):
        assert b == pytest.approx(a, abs=0.04)
        assert c == pytest.approx(a, abs=0.04)
    assert len(f_rad) == len(f_ref)


def test_zernike_edge_cases_otsu_polarity_and_validation() -> None:
    blank = [[0.0] * 24 for _ in range(24)]
    res_blank = zm.compute_zernike_moments(blank, max_order=4)
    assert res_blank.is_empty is True
    assert all(m == 0.0 for m in res_blank.magnitudes)

    mask = _make_rectangle(48, 24.0, 24.0, 10.0, 5.0)
    ref = zm.compute_zernike_moments(_FakeArray(mask), max_order=4)
    dark_bg = [[220.0 if px > 0.5 else 20.0 for px in row] for row in mask]
    bright_bg = [[20.0 if px > 0.5 else 220.0 for px in row] for row in mask]
    res_dark_bg = zm.compute_zernike_moments(dark_bg, max_order=4, threshold="otsu")
    res_bright_bg = zm.compute_zernike_moments(
        bright_bg, max_order=4, threshold="otsu", auto_polarity=True
    )
    for a, b, c in zip(
        ref.magnitudes, res_dark_bg.magnitudes, res_bright_bg.magnitudes, strict=True
    ):
        assert b == pytest.approx(a, rel=1e-12, abs=1e-12)
        assert c == pytest.approx(a, rel=1e-12, abs=1e-12)

    radial_lut = zm.RadialPolynomialLUT(max_order=4, n_bins=64)
    basis_lut = zm.ZernikeBasisLUT(48, 48, max_order=4)
    with pytest.raises(ValueError, match="at most one"):
        zm.compute_zernike_moments(mask, max_order=4, basis_lut=basis_lut, radial_lut=radial_lut)
    with pytest.raises(ValueError, match="Unsupported string threshold"):
        zm.compute_zernike_moments(mask, max_order=4, threshold="bad")
    with pytest.raises(ValueError, match="lut_mode"):
        zm.ZernikeClassifierConfig(lut_mode="invalid")


def test_zernike_classifier_lut_modes_and_rejection() -> None:
    ds = zm._load_dataset_prep_module()
    samples = ds.generate_synthetic_dataset(
        samples_per_class=5,
        classes=("circle", "rectangle", "triangle", "star"),
        resolution=(48, 48),
        grayscale=False,
        seed=42,
    )
    split = ds.stratified_split(samples, seed=42, dataset_name="synthetic_m2_cls")
    train_x, train_y = split.get_images_and_labels("train")
    test_x, test_y = split.get_images_and_labels("test")

    for lut_mode in ("basis", "radial", "none"):
        clf_knn = zm.ZernikeMomentsClassifier(
            zm.ZernikeClassifierConfig(
                max_order=6,
                lut_mode=lut_mode,
                lut_size=48,
                n_radial_bins=256,
                classifier_type="knn",
                k_neighbors=1,
            )
        ).fit(train_x, train_y)
        preds_knn = clf_knn.predict(test_x)
        acc_knn = sum(p == t for p, t in zip(preds_knn, test_y, strict=True)) / len(test_y)
        assert acc_knn >= 0.75

        clf_cent = zm.ZernikeMomentsClassifier(
            zm.ZernikeClassifierConfig(
                max_order=6,
                lut_mode=lut_mode,
                lut_size=48,
                n_radial_bins=256,
                classifier_type="nearest_centroid",
            )
        ).fit(train_x, train_y)
        preds_cent = clf_cent.predict(test_x)
        assert len(preds_cent) == len(test_y)

    rej_clf = zm.ZernikeMomentsClassifier(
        zm.ZernikeClassifierConfig(
            max_order=6,
            lut_mode="basis",
            lut_size=48,
            classifier_type="nearest_centroid",
            reject_distance_threshold=0.25,
            reject_label="REJECTED",
        )
    ).fit(train_x, train_y)
    blank = [[0.0] * 48 for _ in range(48)]
    assert rej_clf.predict_one(blank) == "REJECTED"


def test_benchmark_lut_vs_direct() -> None:
    imgs = [
        _make_l_shape(48, 24.0, 24.0, scale=1.0, angle_deg=0.0),
        _make_rectangle(48, 24.0, 24.0, 10.0, 5.0, angle_deg=30.0),
    ]
    bench = zm.benchmark_lut_vs_direct(
        imgs,
        max_order=6,
        threshold="otsu",
        n_radial_bins=512,
        warmup=0,
        repeats=1,
    )
    assert bench["basis_lut"]["ops_per_image"] < bench["direct"]["ops_per_image"]
    assert bench["radial_lut"]["ops_per_image"] < bench["direct"]["ops_per_image"]
    assert bench["basis_lut"]["lut_bytes"] > 0
    assert bench["radial_lut"]["lut_bytes"] > 0
    assert bench["consistency"]["max_abs_diff_basis_vs_direct"] < 1e-11
    assert bench["consistency"]["max_abs_diff_radial_vs_direct"] < 1e-3
    assert bench["basis_lut"]["timing_metadata"]["is_embedded_timing"] is False


def test_zernike_integration_with_01_dataset_preparation_and_cli(capsys: Any) -> None:
    ds = zm._load_dataset_prep_module()
    samples = ds.generate_synthetic_dataset(
        samples_per_class=6,
        classes=("circle", "rectangle", "triangle", "star"),
        resolution=(64, 64),
        grayscale=False,
        seed=42,
    )
    split = ds.stratified_split(samples, seed=42, dataset_name="synthetic_m2_test")
    res_sweep = ds.build_resolution_sweep(resolutions=[(32, 32), (64, 64)], samples=split.test[:4])
    rot_sweep = ds.build_perturbation_sweep(split.test, "rotation", levels=[0.0, 45.0], seed=42)

    clf, report = zm.evaluate_dataset_split(
        split,
        config=zm.ZernikeClassifierConfig(
            max_order=6,
            lut_mode="basis",
            lut_size=48,
            classifier_type="knn",
            k_neighbors=1,
        ),
        resolution_splits=res_sweep,
        robustness_splits={"rotation": rot_sweep},
        warmup=0,
        repeats=1,
        n_resamples=40,
        seed=42,
    )
    assert report.method_id == "M2_ZERNIKE"
    assert report.dataset_name == "synthetic_m2_test"
    assert report.classification.accuracy >= 0.5
    assert report.timing_metadata.is_embedded_timing is False
    assert report.memory.is_embedded_memory is False
    assert report.memory.static_bytes >= clf.lut_nbytes() > 0
    assert report.complexity.big_o == "O(M * H * W)"
    assert report.complexity.total_ops > 0
    assert len(report.resolution_scalability.points) == 2
    assert "rotation" in report.robustness_curves

    decoded = json.loads(json.dumps(report.to_dict()))
    assert decoded["method_id"] == "M2_ZERNIKE"

    rc = zm.main(
        [
            "--samples-per-class",
            "4",
            "--height",
            "48",
            "--width",
            "48",
            "--max-order",
            "6",
            "--lut-mode",
            "basis",
        ]
    )
    assert rc == 0
    cli_out = json.loads(capsys.readouterr().out)
    assert cli_out["method_id"] == "M2_ZERNIKE"
    assert cli_out["lut_nbytes"] > 0
    assert cli_out["is_embedded_timing"] is False
