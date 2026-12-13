"""Unit tests for Phase 1 dataset loaders, stratified splits, and perturbations."""

from __future__ import annotations

import importlib.util
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
DATASET_MODULE_PATH = SRC_DIR / "01_dataset_preparation.py"
METRICS_MODULE_PATH = SRC_DIR / "metrics.py"


def _load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


ds = _load_module("ubama_dataset_preparation", DATASET_MODULE_PATH)
metrics = _load_module("ubama_metrics_for_datasets", METRICS_MODULE_PATH)


def test_synthetic_generation_determinism_and_schema() -> None:
    samples_a = ds.generate_synthetic_dataset(
        samples_per_class=2,
        resolution=(48, 48),
        grayscale=False,
        seed=42,
    )
    samples_b = ds.generate_synthetic_dataset(
        samples_per_class=2,
        resolution=(48, 48),
        grayscale=False,
        seed=42,
    )
    samples_other = ds.generate_synthetic_dataset(
        samples_per_class=2,
        resolution=(48, 48),
        grayscale=False,
        seed=99,
    )

    assert len(samples_a) == len(ds.GEOMETRIC_SHAPE_CLASSES) * 2
    assert len(samples_b) == len(samples_a)

    seen_classes = {s.class_name for s in samples_a}
    assert seen_classes == set(ds.GEOMETRIC_SHAPE_CLASSES)

    for sa, sb in zip(samples_a, samples_b, strict=True):
        assert sa.sample_id == sb.sample_id
        assert sa.label == sb.label
        assert sa.class_name == sb.class_name
        assert sa.dataset_name == "synthetic"
        assert sa.resolution == (48, 48)
        assert tuple(sa.image.shape) == (48, 48, 3)
        assert str(sa.image.dtype) == "uint8"
        assert sa.metadata == sb.metadata
        assert ds.images_equal(sa.image, sb.image)

    assert any(
        not ds.images_equal(sa.image, sc.image)
        for sa, sc in zip(samples_a, samples_other, strict=True)
    )

    gray_samples = ds.generate_synthetic_dataset(
        samples_per_class=1,
        classes=("circle", "star"),
        resolution=(32, 40),
        grayscale=True,
        seed=7,
    )
    assert len(gray_samples) == 2
    for sample in gray_samples:
        assert sample.resolution == (32, 40)
        assert tuple(sample.image.shape) == (32, 40)
        assert str(sample.image.dtype) == "uint8"
        assert sample.channels == 1


@pytest.mark.parametrize("grayscale", [True, False])
def test_perturbation_rotation_identity_and_effect(grayscale: bool) -> None:
    img = ds.render_geometric_shape(
        "rectangle",
        resolution=(48, 48),
        size_ratio=0.35,
        rotation_deg=0.0,
        grayscale=grayscale,
    )

    rot_zero = ds.apply_rotation(img, 0.0)
    rot_full = ds.apply_rotation(img, 360.0)
    assert tuple(rot_zero.shape) == tuple(img.shape)
    assert str(rot_zero.dtype) == "uint8"
    assert ds.images_equal(rot_zero, img)
    assert ds.images_equal(rot_full, img)

    rot_45 = ds.apply_rotation(img, 45.0)
    assert tuple(rot_45.shape) == tuple(img.shape)
    assert str(rot_45.dtype) == "uint8"
    assert ds.image_mean_abs_diff(rot_45, img) > 1.0


@pytest.mark.parametrize("grayscale", [True, False])
@pytest.mark.parametrize("mode", ["gaussian", "salt_pepper"])
def test_perturbation_noise_identity_effect_and_determinism(grayscale: bool, mode: str) -> None:
    img = ds.render_geometric_shape(
        "star",
        resolution=(48, 48),
        size_ratio=0.35,
        grayscale=grayscale,
    )

    zero_out = ds.apply_noise(img, level=0.0, mode=mode, rng=random.Random(10))
    assert tuple(zero_out.shape) == tuple(img.shape)
    assert str(zero_out.dtype) == "uint8"
    assert ds.images_equal(zero_out, img)

    noisy_a = ds.apply_noise(img, level=0.15, mode=mode, rng=random.Random(123))
    noisy_b = ds.apply_noise(img, level=0.15, mode=mode, rng=random.Random(123))
    noisy_c = ds.apply_noise(img, level=0.15, mode=mode, rng=random.Random(456))
    assert tuple(noisy_a.shape) == tuple(img.shape)
    assert str(noisy_a.dtype) == "uint8"
    assert ds.images_equal(noisy_a, noisy_b)
    assert not ds.images_equal(noisy_a, noisy_c)
    assert ds.image_mean_abs_diff(noisy_a, img) > 1.0


@pytest.mark.parametrize("grayscale", [True, False])
def test_perturbation_illumination_identity_and_shifts(grayscale: bool) -> None:
    img = ds.render_geometric_shape(
        "hexagon",
        resolution=(48, 48),
        size_ratio=0.32,
        color=(180, 160, 140),
        background=(40, 40, 40),
        grayscale=grayscale,
    )

    ident = ds.apply_illumination(img, alpha=1.0, beta=0.0, gradient=0.0)
    assert tuple(ident.shape) == tuple(img.shape)
    assert str(ident.dtype) == "uint8"
    assert ds.images_equal(ident, img)

    shifted = ds.apply_illumination(img, alpha=0.75, beta=25.0)
    assert tuple(shifted.shape) == tuple(img.shape)
    assert str(shifted.dtype) == "uint8"
    assert ds.image_mean_abs_diff(shifted, img) > 1.0

    grad_shifted = ds.apply_illumination(
        img, alpha=1.0, beta=0.0, gradient=0.4, gradient_angle_deg=30.0
    )
    assert tuple(grad_shifted.shape) == tuple(img.shape)
    assert str(grad_shifted.dtype) == "uint8"
    assert ds.image_mean_abs_diff(grad_shifted, img) > 1.0


@pytest.mark.parametrize("grayscale", [True, False])
def test_perturbation_partial_occlusion_identity_and_effect(grayscale: bool) -> None:
    img = ds.render_geometric_shape(
        "circle",
        resolution=(48, 48),
        size_ratio=0.35,
        color=(220, 220, 220),
        background=(30, 30, 30),
        grayscale=grayscale,
    )

    zero_occ = ds.apply_partial_occlusion(img, fraction=0.0, rng=random.Random(5))
    assert tuple(zero_occ.shape) == tuple(img.shape)
    assert str(zero_occ.dtype) == "uint8"
    assert ds.images_equal(zero_occ, img)

    occ_a = ds.apply_partial_occlusion(img, fraction=0.25, rng=random.Random(5))
    occ_b = ds.apply_partial_occlusion(img, fraction=0.25, rng=random.Random(5))
    assert tuple(occ_a.shape) == tuple(img.shape)
    assert str(occ_a.dtype) == "uint8"
    assert ds.images_equal(occ_a, occ_b)
    assert ds.image_mean_abs_diff(occ_a, img) > 1.0


@pytest.mark.parametrize("grayscale", [True, False])
def test_perturbation_motion_blur_identity_and_effect(grayscale: bool) -> None:
    img = ds.render_geometric_shape(
        "triangle",
        resolution=(48, 48),
        size_ratio=0.35,
        grayscale=grayscale,
    )

    blur_zero = ds.apply_motion_blur(img, kernel_size=0, angle_deg=0.0)
    blur_one = ds.apply_motion_blur(img, kernel_size=1, angle_deg=45.0)
    assert tuple(blur_zero.shape) == tuple(img.shape)
    assert str(blur_zero.dtype) == "uint8"
    assert ds.images_equal(blur_zero, img)
    assert ds.images_equal(blur_one, img)

    blur_horiz = ds.apply_motion_blur(img, kernel_size=7, angle_deg=0.0)
    blur_diag = ds.apply_motion_blur(img, kernel_size=7, angle_deg=45.0)
    assert tuple(blur_horiz.shape) == tuple(img.shape)
    assert str(blur_horiz.dtype) == "uint8"
    assert ds.image_mean_abs_diff(blur_horiz, img) > 1.0
    assert ds.image_mean_abs_diff(blur_diag, img) > 1.0
    assert not ds.images_equal(blur_horiz, blur_diag)


def test_perturbation_validation_errors() -> None:
    img = ds.render_geometric_shape("square", resolution=(24, 24), grayscale=True)
    with pytest.raises(ValueError, match="Unsupported noise mode"):
        ds.apply_noise(img, level=0.1, mode="poisson")
    with pytest.raises(ValueError, match="salt_pepper"):
        ds.apply_noise(img, level=1.5, mode="salt_pepper")
    with pytest.raises(ValueError, match="alpha"):
        ds.apply_illumination(img, alpha=-0.2, beta=0.0)
    with pytest.raises(ValueError, match="fraction"):
        ds.apply_partial_occlusion(img, fraction=1.2)
    with pytest.raises(ValueError, match="kernel_size"):
        ds.apply_motion_blur(img, kernel_size=-3)


def test_resolution_sweep_native_and_resized_shapes() -> None:
    target_resolutions = [(32, 32), (64, 64), (240, 320)]
    native_sweep = ds.build_resolution_sweep(
        resolutions=target_resolutions,
        samples_per_class=1,
        classes=("circle", "square"),
        grayscale=True,
        seed=11,
    )
    assert list(native_sweep.keys()) == target_resolutions
    for res, sample_list in native_sweep.items():
        assert len(sample_list) == 2
        for sample in sample_list:
            assert sample.resolution == res
            assert tuple(sample.image.shape) == res
            assert str(sample.image.dtype) == "uint8"

    base_samples = ds.generate_synthetic_dataset(
        samples_per_class=1,
        classes=("diamond", "pentagon"),
        resolution=(48, 48),
        grayscale=False,
        seed=19,
    )
    resized_sweep = ds.build_resolution_sweep(
        resolutions=[(24, 32), (64, 64)],
        samples=base_samples,
    )
    for res, sample_list in resized_sweep.items():
        assert len(sample_list) == len(base_samples)
        for sample in sample_list:
            assert sample.resolution == res
            assert tuple(sample.image.shape) == (res[0], res[1], 3)
            assert str(sample.image.dtype) == "uint8"


def test_stratified_split_proportions_no_leakage_and_manifest_roundtrip(tmp_path: Path) -> None:
    samples = ds.generate_synthetic_dataset(
        samples_per_class=10,
        classes=("circle", "square", "triangle"),
        resolution=(32, 32),
        grayscale=True,
        seed=42,
    )
    split_a = ds.stratified_split(
        samples, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15, seed=42
    )
    split_b = ds.stratified_split(
        samples, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15, seed=42
    )
    split_other = ds.stratified_split(
        samples, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15, seed=7
    )

    assert [s.sample_id for s in split_a.train] == [s.sample_id for s in split_b.train]
    assert [s.sample_id for s in split_a.val] == [s.sample_id for s in split_b.val]
    assert [s.sample_id for s in split_a.test] == [s.sample_id for s in split_b.test]
    assert [s.sample_id for s in split_a.test] != [s.sample_id for s in split_other.test]

    train_ids = {s.sample_id for s in split_a.train}
    val_ids = {s.sample_id for s in split_a.val}
    test_ids = {s.sample_id for s in split_a.test}
    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)
    assert len(train_ids) + len(val_ids) + len(test_ids) == len(samples)

    # 10 samples per class with 0.7/0.15/0.15 -> exact 7 train / 2 val / 1 test (or 7/1/2) per class
    train_counts = Counter(s.label for s in split_a.train)
    val_counts = Counter(s.label for s in split_a.val)
    test_counts = Counter(s.label for s in split_a.test)
    assert set(train_counts.values()) == {7}
    assert all(c >= 1 for c in val_counts.values())
    assert all(c >= 1 for c in test_counts.values())

    # Leakage guard
    with pytest.raises(ValueError, match="Data leakage"):
        ds.DatasetSplit(
            dataset_name="synthetic",
            seed=42,
            class_names=split_a.class_names,
            train=[samples[0]],
            val=[samples[0]],
            test=[samples[1]],
        )

    # JSON manifest round-trip inside tmp_path
    manifest_path = ds.save_split_manifest(split_a, output_path=tmp_path / "split_manifest.json")
    assert manifest_path.is_file()
    manifest = ds.load_split_manifest(manifest_path)
    assert manifest["dataset_name"] == "synthetic"
    assert manifest["seed"] == 42

    restored = ds.apply_split_manifest(samples, manifest)
    assert [s.sample_id for s in restored.train] == [s.sample_id for s in split_a.train]
    assert [s.sample_id for s in restored.val] == [s.sample_id for s in split_a.val]
    assert [s.sample_id for s in restored.test] == [s.sample_id for s in split_a.test]

    # Tampered manifest with overlapping IDs must fail validation
    corrupted = json.loads(manifest_path.read_text(encoding="utf-8"))
    corrupted["splits"]["val"].append(corrupted["splits"]["train"][0])
    bad_path = tmp_path / "corrupted_manifest.json"
    bad_path.write_text(json.dumps(corrupted), encoding="utf-8")
    with pytest.raises(ValueError, match="Manifest leakage"):
        ds.load_split_manifest(bad_path)


def test_mendeley_loader_mock_trees_and_missing_dir(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist"
    with pytest.raises(FileNotFoundError, match="Mendeley 2D Geometric Shapes"):
        ds.load_mendeley_shapes(missing)

    empty_dir = tmp_path / "empty_mendeley"
    empty_dir.mkdir()
    with pytest.raises(FileNotFoundError, match="No supported image files"):
        ds.load_mendeley_shapes(empty_dir)

    # Subdirectory layout (with single wrapper folder like output/)
    mendeley_root = tmp_path / "mendeley_sub"
    mendeley_classes = (("Circle", "circle"), ("Square", "square"), ("Triangle", "triangle"))
    for cls_name, shape_name in mendeley_classes:
        for idx in range(4):
            img = ds.render_geometric_shape(
                shape_name,
                resolution=(40, 40),
                rotation_deg=idx * 15.0,
                grayscale=False,
            )
            ds.save_image(img, mendeley_root / "output" / cls_name / f"{cls_name}_{idx:02d}.png")

    split = ds.load_mendeley_shapes(
        data_dir=mendeley_root,
        resolution=(32, 32),
        grayscale=False,
        split=True,
        seed=42,
    )
    assert isinstance(split, ds.DatasetSplit)
    assert split.dataset_name == "mendeley"
    assert split.class_names == ("circle", "square", "triangle")
    assert len(split.all_samples) == 12
    for sample in split.all_samples:
        assert sample.resolution == (32, 32)
        assert tuple(sample.image.shape) == (32, 32, 3)
        assert str(sample.image.dtype) == "uint8"
        assert sample.source_path is not None

    # Flat filename-prefix layout with max_per_class
    flat_root = tmp_path / "mendeley_flat"
    for cls_name, shape_name in (("Hexagon", "hexagon"), ("Star", "star")):
        for idx in range(5):
            img = ds.render_geometric_shape(shape_name, resolution=(32, 32), grayscale=False)
            ds.save_image(img, flat_root / f"{cls_name}_sample_{idx}.png")

    flat_samples = ds.load_mendeley_shapes(
        data_dir=flat_root,
        resolution=(24, 24),
        grayscale=True,
        max_per_class=2,
        seed=9,
    )
    assert len(flat_samples) == 4
    assert {s.class_name for s in flat_samples} == {"hexagon", "star"}
    assert all(tuple(s.image.shape) == (24, 24) for s in flat_samples)


def test_mpeg7_loader_mock_trees_and_missing_dir(tmp_path: Path) -> None:
    missing = tmp_path / "missing_mpeg7"
    with pytest.raises(FileNotFoundError, match="MPEG-7 CE-Shape-1"):
        ds.load_mpeg7_shapes(missing)

    mpeg7_root = tmp_path / "mpeg7_flat"
    mock_files = [
        ("apple-1.png", "circle"),
        ("apple-2.png", "circle"),
        ("apple-3.png", "circle"),
        ("device0-1.pgm", "square"),
        ("device0-2.pgm", "square"),
        ("device0-3.pgm", "square"),
        ("personal_car-1.png", "rectangle"),
        ("personal_car-2.png", "rectangle"),
        ("personal_car-3.png", "rectangle"),
    ]
    for fname, shape_name in mock_files:
        img = ds.render_geometric_shape(shape_name, resolution=(36, 44), grayscale=True)
        ds.save_image(img, mpeg7_root / fname)

    split = ds.load_mpeg7_shapes(
        data_dir=mpeg7_root,
        resolution=(32, 32),
        split=True,
        seed=42,
    )
    assert isinstance(split, ds.DatasetSplit)
    assert split.dataset_name == "mpeg7"
    assert split.class_names == ("apple", "device0", "personal_car")
    assert len(split.all_samples) == 9
    for sample in split.all_samples:
        assert sample.resolution == (32, 32)
        assert tuple(sample.image.shape) == (32, 32)
        assert str(sample.image.dtype) == "uint8"


def test_sweeps_interoperate_with_metrics_harness() -> None:
    assert ds.PERTURBATION_TYPES == metrics.ROBUSTNESS_PERTURBATIONS

    samples = ds.generate_synthetic_dataset(
        samples_per_class=3,
        classes=("circle", "square", "triangle"),
        resolution=(32, 32),
        grayscale=True,
        seed=42,
    )
    split = ds.stratified_split(samples, seed=42)

    curves: dict[str, Any] = {}
    for ptype in metrics.ROBUSTNESS_PERTURBATIONS:
        levels = [0.0, 0.2] if ptype != "motion_blur" else [1, 3]
        sweep = ds.build_perturbation_sweep(split.test, perturbation=ptype, levels=levels, seed=42)
        level_preds = {
            lvl: ([s.label for s in s_list], [s.label for s in s_list])
            for lvl, s_list in sweep.items()
        }
        curves[ptype] = metrics.evaluate_robustness_curve(
            perturbation=ptype,
            level_predictions=level_preds,
            labels=split.labels,
            n_resamples=40,
            seed=42,
        )
        assert curves[ptype].perturbation == ptype
        assert curves[ptype].points[0].accuracy.estimate == pytest.approx(1.0)

    res_sweep = ds.build_resolution_sweep(
        resolutions=[(24, 24), (32, 32)],
        samples=split.test,
    )

    def _eval_resolution(height: int, width: int) -> tuple[Any, Any, Any, Any, Any]:
        batch = res_sweep[(height, width)]
        y_true = [s.label for s in batch]
        y_pred, lat = metrics.measure_latency(lambda s: s.label, batch, warmup=0, repeats=1)
        _, comp = metrics.measure_ops(
            lambda s, counter: (counter.add_int_ops(height * width), s.label)[1],
            batch,
            big_o="O(HW)",
        )
        return y_true, y_pred, lat, comp, None

    scalability = metrics.benchmark_resolution_scalability(
        [(24, 24), (32, 32)],
        _eval_resolution,
        labels=split.labels,
    )
    assert len(scalability.points) == 2

    test_images, test_labels = split.get_images_and_labels("test")
    assert len(test_images) == len(test_labels) == len(split.test)
    report = metrics.build_evaluation_report(
        method_id="M4_UBAMA",
        dataset_name=split.dataset_name,
        y_true=test_labels,
        y_pred=test_labels,
        labels=split.labels,
        resolution_scalability=scalability,
        robustness_curves=curves,
        n_resamples=40,
        seed=42,
    )
    assert report.classification.accuracy == pytest.approx(1.0)
    assert set(report.robustness_curves.keys()) == set(metrics.ROBUSTNESS_PERTURBATIONS)


def test_cli_synthetic_and_manifest_output(tmp_path: Path, capsys: Any) -> None:
    manifest_out = tmp_path / "cli_manifest.json"
    rc = ds.main(
        [
            "--dataset",
            "synthetic",
            "--samples-per-class",
            "3",
            "--height",
            "24",
            "--width",
            "24",
            "--grayscale",
            "--seed",
            "17",
            "--save-manifest",
            str(manifest_out),
        ]
    )
    assert rc == 0
    assert manifest_out.is_file()
    output = json.loads(capsys.readouterr().out)
    assert output["dataset_name"] == "synthetic"
    assert output["num_classes"] == 9
    assert output["resolution"] == [24, 24]
    assert sum(output["split_sizes"].values()) == 27


def _border_pixels(image: Any) -> list[int]:
    """Extract all perimeter pixel values from a 2D grayscale uint8 image."""
    h, w = int(image.shape[0]), int(image.shape[1])
    rows = image.tolist()
    border: list[int] = list(rows[0])
    if h > 1:
        border.extend(rows[-1])
    for r in range(1, h - 1):
        border.append(rows[r][0])
        if w > 1:
            border.append(rows[r][-1])
    return border


def test_synthetic_shapes_never_clip_frame_borders() -> None:
    # Direct max size_ratio=0.49 at 45 deg across all 9 geometric classes
    for shape_name in ds.GEOMETRIC_SHAPE_CLASSES:
        img = ds.render_geometric_shape(
            shape_name,
            resolution=(48, 48),
            size_ratio=0.49,
            rotation_deg=45.0,
            color=230,
            background=20,
            grayscale=True,
        )
        assert all(px == 20 for px in _border_pixels(img)), f"{shape_name} clipped border"

    # Default generate_synthetic_dataset jitter/size across seeds including known square stress
    for seed in (0, 14, 21, 22, 32):
        samples = ds.generate_synthetic_dataset(
            samples_per_class=3,
            classes=("square", "rectangle", "star", "triangle"),
            resolution=(48, 48),
            grayscale=True,
            vary_color=False,
            seed=seed,
        )
        for sample in samples:
            assert all(px == 20 for px in _border_pixels(sample.image)), (
                f"{sample.class_name} (seed={seed}) clipped frame border"
            )


def test_stratified_split_non_contiguous_labels_and_small_counts(tmp_path: Path) -> None:
    samples = ds.generate_synthetic_dataset(
        samples_per_class=4,
        resolution=(24, 24),
        grayscale=True,
        seed=42,
    )
    subset = [s for s in samples if s.class_name in {"square", "star"}]
    expected_labels = sorted({s.label for s in subset})
    assert expected_labels == [1, 6]

    sub_split = ds.stratified_split(subset, seed=42)
    assert sub_split.labels == [1, 6]
    assert sub_split.class_names == ("square", "star")

    _, y_test = sub_split.get_images_and_labels("test")
    report = metrics.compute_classification_metrics(y_test, y_test, labels=sub_split.labels)
    assert report.accuracy == pytest.approx(1.0)
    assert report.macro_f1 == pytest.approx(1.0)
    assert set(report.per_class.keys()) == {1, 6}
    assert all(m.support > 0 for m in report.per_class.values())

    manifest_path = ds.save_split_manifest(sub_split, output_path=tmp_path / "subset.json")
    restored = ds.apply_split_manifest(subset, ds.load_split_manifest(manifest_path))
    assert restored.labels == [1, 6]

    # Small class counts (1, 2, 3) split safely with exact sample conservation
    for n_per_class in (1, 2, 3):
        tiny = ds.generate_synthetic_dataset(
            samples_per_class=n_per_class,
            classes=("circle", "square"),
            resolution=(16, 16),
            grayscale=True,
            seed=3,
        )
        tiny_split = ds.stratified_split(tiny, seed=3)
        assert len(tiny_split.all_samples) == 2 * n_per_class


def test_apply_perturbation_from_severity_and_illumination_validation() -> None:
    sample = ds.generate_synthetic_dataset(
        samples_per_class=1,
        classes=("rectangle",),
        resolution=(36, 36),
        grayscale=True,
        vary_color=False,
        seed=5,
    )[0]
    img = sample.image

    non_zero_severities: dict[str, float | int] = {
        "rotation": 30.0,
        "noise": 0.12,
        "illumination": 0.6,
        "partial_occlusion": 0.20,
        "motion_blur": 5,
    }
    for ptype, sev in non_zero_severities.items():
        zero_sev: float | int = 0 if ptype == "motion_blur" else 0.0
        zero_out = ds.apply_perturbation(
            img, ds.PerturbationConfig(perturbation_type=ptype, severity=zero_sev, seed=42)
        )
        assert ds.images_equal(zero_out, img), f"{ptype} severity=0 did not preserve image"

        pert_out = ds.apply_perturbation(
            img, ds.PerturbationConfig(perturbation_type=ptype, severity=sev, seed=42)
        )
        assert tuple(pert_out.shape) == tuple(img.shape)
        assert str(pert_out.dtype) == "uint8"
        assert ds.image_mean_abs_diff(pert_out, img) > 0.5, f"{ptype} severity={sev} was a no-op"

    # Illumination severity mapping in apply_perturbation must match build_perturbation_sweep
    sweep = ds.build_perturbation_sweep([sample], "illumination", levels=[0.6], seed=42)
    direct = ds.apply_perturbation(
        img, ds.PerturbationConfig(perturbation_type="illumination", severity=0.6, seed=42)
    )
    assert ds.images_equal(direct, sweep[0.6][0].image)

    with pytest.raises(ValueError, match="gradient_angle_deg"):
        ds.apply_illumination(
            img, alpha=1.0, beta=0.0, gradient=0.3, gradient_angle_deg=float("nan")
        )

    row_img = ds.as_uint8_image([[100, 100, 100, 100, 100, 100]])
    row_grad = ds.apply_illumination(
        row_img, alpha=1.0, beta=0.0, gradient=0.5, gradient_angle_deg=90.0
    )
    assert tuple(row_grad.shape) == (1, 6)
    assert str(row_grad.dtype) == "uint8"
    assert ds.images_equal(row_grad, row_img)


def test_partial_occlusion_anchors_to_foreground_on_non_zero_bg() -> None:
    for shape_name in ("circle", "triangle", "star"):
        img = ds.render_geometric_shape(
            shape_name,
            resolution=(48, 48),
            size_ratio=0.22,
            color=230,
            background=20,
            grayscale=True,
        )
        orig_rows = img.tolist()
        fg_coords = [
            (r, c)
            for r in range(48)
            for c in range(48)
            if orig_rows[r][c] == 230
        ]
        assert fg_coords

        for seed in range(10):
            occ = ds.apply_partial_occlusion(img, fraction=0.05, seed=seed, fill_value=0)
            occ_rows = occ.tolist()
            assert any(occ_rows[r][c] == 0 for r, c in fg_coords), (
                f"Occlusion missed {shape_name} foreground on seed={seed}"
            )


def test_gif_loading_writable_and_wrapper_directory_layouts(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    # 2-level zip wrapper directory (archive_root/output/Class_*.png)
    nested_root = tmp_path / "mendeley_nested"
    for cls_name, shape_name in (("Circle", "circle"), ("Square", "square")):
        for idx in range(2):
            img = ds.render_geometric_shape(shape_name, resolution=(24, 24), grayscale=False)
            ds.save_image(img, nested_root / "archive_root" / "output" / f"{cls_name}_{idx}.png")
    nested_samples = ds.load_mendeley_shapes(nested_root, resolution=(24, 24))
    assert sorted({s.class_name for s in nested_samples}) == ["circle", "square"]

    # Single-class subdirectory with numeric filenames must keep folder name as class
    single_root = tmp_path / "mendeley_single"
    for idx in range(3):
        img = ds.render_geometric_shape("circle", resolution=(24, 24), grayscale=True)
        ds.save_image(img, single_root / "circle" / f"{idx:03d}.png")
    single_samples = ds.load_mendeley_shapes(single_root, resolution=(24, 24), grayscale=True)
    assert {s.class_name for s in single_samples} == {"circle"}

    # GIF loading via Pillow (both NumPy writable path and stdlib fallback when np is None)
    if ds.PILImage is not None:
        gif_dir = tmp_path / "mpeg7_gif"
        gif_dir.mkdir()
        gif_path = gif_dir / "apple-1.gif"
        ds.PILImage.new("L", (24, 24), 180).save(gif_path)

        loaded = ds.load_image(gif_path, grayscale=True)
        assert tuple(loaded.shape) == (24, 24)
        assert str(loaded.dtype) == "uint8"
        if ds.np is not None and isinstance(loaded, ds.np.ndarray):
            assert loaded.flags.writeable

        monkeypatch.setattr(ds, "np", None)
        loaded_no_np = ds.load_image(gif_path, grayscale=True)
        assert isinstance(loaded_no_np, ds.Uint8Image)
        assert tuple(loaded_no_np.shape) == (24, 24)
        assert str(loaded_no_np.dtype) == "uint8"
        assert loaded_no_np[0, 0] == 180


def test_global_rng_state_invariance() -> None:
    random.seed(98765)
    py_before = random.getstate()
    np_before = None
    if ds.np is not None:
        ds.np.random.seed(98765)
        np_before = ds.np.random.get_state()

    samples = ds.generate_synthetic_dataset(
        samples_per_class=3,
        classes=("circle", "square"),
        resolution=(24, 24),
        grayscale=True,
        seed=42,
    )
    split = ds.stratified_split(samples, seed=42)
    img = samples[0].image
    _ = ds.apply_rotation(img, 30.0)
    _ = ds.apply_noise(img, 0.1, mode="gaussian", seed=42)
    _ = ds.apply_noise(img, 0.1, mode="salt_pepper", seed=42)
    _ = ds.apply_illumination(img, alpha=0.8, beta=10.0, gradient=0.3)
    _ = ds.apply_partial_occlusion(img, 0.2, seed=42)
    _ = ds.apply_motion_blur(img, 3, angle_deg=30.0)
    for ptype in ds.PERTURBATION_TYPES:
        levels: list[float | int] = [0, 3] if ptype == "motion_blur" else [0.0, 0.2]
        _ = ds.build_perturbation_sweep(split.test, ptype, levels=levels, seed=42)

    assert random.getstate() == py_before
    if ds.np is not None and np_before is not None:
        np_after = ds.np.random.get_state()
        assert ds.np.array_equal(np_before[1], np_after[1])
        assert np_before[2:] == np_after[2:]
