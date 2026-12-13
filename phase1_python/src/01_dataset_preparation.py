"""Dataset loaders, deterministic splitting, and synthetic perturbations for Phase 1.

Provides a unified sample/split schema, local loaders for Mendeley 2D Geometric Shapes
and MPEG-7 CE-Shape-1, a deterministic 9-class synthetic shape generator, composable
stress perturbations, and sweep builders compatible with ``metrics.py``.
"""

from __future__ import annotations

import json
import math
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

try:
    import numpy as np
except ImportError:  # pragma: no cover - stdlib fallback for minimal CI environments
    np = None  # type: ignore[assignment]

PHASE1_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = PHASE1_ROOT / "data"
DEFAULT_MENDELEY_DIR = DEFAULT_DATA_DIR / "mendeley"
DEFAULT_MPEG7_DIR = DEFAULT_DATA_DIR / "mpeg7"
DEFAULT_MANIFEST_DIR = DEFAULT_DATA_DIR / "manifests"

DEFAULT_SEED = 42
DEFAULT_RESOLUTION: tuple[int, int] = (128, 128)
DEFAULT_RESOLUTIONS: tuple[tuple[int, int], ...] = ((64, 64), (128, 128), (240, 320))

SUPPORTED_IMAGE_EXTENSIONS: tuple[str, ...] = (
    ".png",
    ".jpg",
    ".jpeg",
    ".bmp",
    ".gif",
    ".tif",
    ".tiff",
    ".pgm",
    ".ppm",
)

GEOMETRIC_SHAPE_CLASSES: tuple[str, ...] = (
    "circle",
    "square",
    "rectangle",
    "triangle",
    "pentagon",
    "hexagon",
    "star",
    "ellipse",
    "diamond",
)

PERTURBATION_TYPES: tuple[str, ...] = (
    "rotation",
    "noise",
    "illumination",
    "partial_occlusion",
    "motion_blur",
)

ImageArray = Any


class Uint8Image:
    """Lightweight stdlib uint8 image container used when NumPy is unavailable.

    Exposes the core array attributes (``shape``, ``dtype``, ``ndim``, ``size``,
    ``tolist``, ``tobytes``, ``copy``) so downstream code and CI tests can operate
    uniformly on grayscale ``(H, W)`` and RGB ``(H, W, 3)`` images.
    """

    dtype: str = "uint8"

    def __init__(self, data: bytearray | bytes, shape: tuple[int, ...]) -> None:
        if len(shape) not in (2, 3):
            raise ValueError(f"Image shape must be 2D or 3D, got {shape}.")
        if shape[0] <= 0 or shape[1] <= 0:
            raise ValueError(f"Image dimensions must be positive, got {shape}.")
        if len(shape) == 3 and shape[2] != 3:
            raise ValueError(f"3D image must have 3 RGB channels, got {shape}.")

        expected_size = shape[0] * shape[1] * (shape[2] if len(shape) == 3 else 1)
        buf = bytearray(data)
        if len(buf) != expected_size:
            raise ValueError(
                f"Buffer length {len(buf)} does not match shape {shape} ({expected_size})."
            )
        self._data = buf
        self.shape = shape

    @property
    def ndim(self) -> int:
        return len(self.shape)

    @property
    def size(self) -> int:
        return len(self._data)

    def copy(self) -> Uint8Image:
        return Uint8Image(bytearray(self._data), self.shape)

    def tobytes(self) -> bytes:
        return bytes(self._data)

    def tolist(self) -> list[Any]:
        h, w = self.shape[0], self.shape[1]
        if len(self.shape) == 2:
            return [list(self._data[r * w : (r + 1) * w]) for r in range(h)]
        stride = w * 3
        rows: list[list[list[int]]] = []
        for r in range(h):
            base = r * stride
            rows.append(
                [
                    [
                        self._data[base + c * 3],
                        self._data[base + c * 3 + 1],
                        self._data[base + c * 3 + 2],
                    ]
                    for c in range(w)
                ]
            )
        return rows

    def __getitem__(self, key: Any) -> Any:
        h, w = self.shape[0], self.shape[1]
        if isinstance(key, tuple):
            if len(self.shape) == 2 and len(key) == 2:
                r, c = key
                if isinstance(r, int) and isinstance(c, int):
                    r = r + h if r < 0 else r
                    c = c + w if c < 0 else c
                    return self._data[r * w + c]
            elif len(self.shape) == 3 and len(key) == 2:
                r, c = key
                if isinstance(r, int) and isinstance(c, int):
                    r = r + h if r < 0 else r
                    c = c + w if c < 0 else c
                    idx = (r * w + c) * 3
                    return list(self._data[idx : idx + 3])
            elif len(self.shape) == 3 and len(key) == 3:
                r, c, ch = key
                if isinstance(r, int) and isinstance(c, int) and isinstance(ch, int):
                    r = r + h if r < 0 else r
                    c = c + w if c < 0 else c
                    ch = ch + 3 if ch < 0 else ch
                    return self._data[(r * w + c) * 3 + ch]
        if isinstance(key, int):
            r = key + h if key < 0 else key
            if len(self.shape) == 2:
                return list(self._data[r * w : (r + 1) * w])
            stride = w * 3
            base = r * stride
            return [
                [
                    self._data[base + c * 3],
                    self._data[base + c * 3 + 1],
                    self._data[base + c * 3 + 2],
                ]
                for c in range(w)
            ]
        raise IndexError(f"Unsupported index {key!r} for Uint8Image with shape {self.shape}.")

    def __eq__(self, other: object) -> bool:
        if isinstance(other, Uint8Image):
            return self.shape == other.shape and self._data == other._data
        return NotImplemented


def _clamp_u8(val: float) -> int:
    rounded = int(round(val))
    if rounded <= 0:
        return 0
    if rounded >= 255:
        return 255
    return rounded


def _image_from_buffer(data: bytearray | bytes, shape: tuple[int, ...]) -> ImageArray:
    """Create a uint8 NumPy ndarray when available, or Uint8Image otherwise."""
    if np is not None:
        return np.frombuffer(bytes(data), dtype=np.uint8).reshape(shape).copy()
    return Uint8Image(data, shape)


def _image_to_buffer(image: ImageArray) -> tuple[bytes, tuple[int, ...]]:
    """Extract contiguous row-major uint8 bytes and shape from any supported image."""
    img = as_uint8_image(image)
    if np is not None and isinstance(img, np.ndarray):
        return np.ascontiguousarray(img, dtype=np.uint8).tobytes(), tuple(int(d) for d in img.shape)
    return img.tobytes(), img.shape


def as_uint8_image(image: Any) -> ImageArray:
    """Validate and normalize an image into a uint8 grayscale or RGB image array."""
    if np is not None:
        if isinstance(image, Uint8Image):
            return np.frombuffer(image.tobytes(), dtype=np.uint8).reshape(image.shape).copy()
        arr = np.asarray(image)
        if arr.ndim not in (2, 3):
            raise ValueError(f"Image must be 2D grayscale or 3D RGB, got shape {arr.shape}.")
        if arr.shape[0] <= 0 or arr.shape[1] <= 0:
            raise ValueError(f"Image dimensions must be positive, got shape {arr.shape}.")
        if arr.ndim == 3 and arr.shape[2] != 3:
            raise ValueError(f"3D image must have 3 RGB channels, got shape {arr.shape}.")
        if arr.dtype != np.uint8:
            arr = np.clip(np.rint(arr), 0, 255).astype(np.uint8)
        else:
            arr = np.ascontiguousarray(arr)
        return arr

    if isinstance(image, Uint8Image):
        return image

    nested = image.tolist() if hasattr(image, "tolist") else image
    if not isinstance(nested, list) or not nested or not isinstance(nested[0], list):
        raise ValueError("Image must be a 2D grayscale or 3D RGB array-like.")
    h = len(nested)
    w = len(nested[0])
    if w == 0:
        raise ValueError("Image width must be positive.")
    first_cell = nested[0][0]
    if isinstance(first_cell, list):
        if len(first_cell) != 3:
            raise ValueError(f"3D image must have 3 RGB channels, got {len(first_cell)}.")
        buf = bytearray(h * w * 3)
        idx = 0
        for row in nested:
            if len(row) != w:
                raise ValueError("Ragged image rows are not supported.")
            for px in row:
                if len(px) != 3:
                    raise ValueError("All RGB pixels must have 3 channels.")
                buf[idx] = _clamp_u8(float(px[0]))
                buf[idx + 1] = _clamp_u8(float(px[1]))
                buf[idx + 2] = _clamp_u8(float(px[2]))
                idx += 3
        return Uint8Image(buf, (h, w, 3))

    buf = bytearray(h * w)
    idx = 0
    for row in nested:
        if len(row) != w:
            raise ValueError("Ragged image rows are not supported.")
        for px in row:
            buf[idx] = _clamp_u8(float(px))
            idx += 1
    return Uint8Image(buf, (h, w))


def get_image_resolution(image: ImageArray) -> tuple[int, int]:
    """Return ``(height, width)`` after validating the image array."""
    arr = as_uint8_image(image)
    return int(arr.shape[0]), int(arr.shape[1])


def images_equal(img_a: ImageArray, img_b: ImageArray) -> bool:
    """Return True if two uint8 images have identical shape and pixel values."""
    buf_a, shape_a = _image_to_buffer(img_a)
    buf_b, shape_b = _image_to_buffer(img_b)
    return shape_a == shape_b and buf_a == buf_b


def image_mean_abs_diff(img_a: ImageArray, img_b: ImageArray) -> float:
    """Compute mean absolute pixel difference in [0, 255] between two images."""
    a = as_uint8_image(img_a)
    b = as_uint8_image(img_b)
    if tuple(a.shape) != tuple(b.shape):
        raise ValueError(f"Image shape mismatch: {a.shape} != {b.shape}.")
    if np is not None and isinstance(a, np.ndarray) and isinstance(b, np.ndarray):
        return float(np.mean(np.abs(a.astype(np.int16) - b.astype(np.int16))))
    buf_a, _ = _image_to_buffer(a)
    buf_b, _ = _image_to_buffer(b)
    total = sum(abs(x - y) for x, y in zip(buf_a, buf_b, strict=True))
    return total / len(buf_a)


def validate_resolution(resolution: tuple[int, int]) -> tuple[int, int]:
    """Validate and normalize a ``(height, width)`` tuple."""
    if len(resolution) != 2:
        raise ValueError(f"resolution must be a (height, width) pair, got {resolution!r}.")
    height, width = int(resolution[0]), int(resolution[1])
    if height <= 0 or width <= 0:
        raise ValueError(f"resolution dimensions must be positive, got {(height, width)}.")
    return height, width


@dataclass(frozen=True)
class PerturbationConfig:
    """Metadata describing the perturbation applied to a dataset sample."""

    perturbation_type: str = "none"
    severity: float | int | str = 0.0
    params: dict[str, Any] = field(default_factory=dict)
    seed: int | None = None

    def __post_init__(self) -> None:
        if not self.perturbation_type or not isinstance(self.perturbation_type, str):
            raise ValueError("perturbation_type must be a non-empty string.")

    def to_dict(self) -> dict[str, Any]:
        """Serialize perturbation metadata to JSON-compatible primitives."""
        return {
            "perturbation_type": self.perturbation_type,
            "severity": self.severity,
            "params": dict(self.params),
            "seed": self.seed,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> PerturbationConfig:
        """Reconstruct a PerturbationConfig from a manifest dictionary."""
        return cls(
            perturbation_type=str(payload.get("perturbation_type", "none")),
            severity=payload.get("severity", 0.0),
            params=dict(payload.get("params") or {}),
            seed=int(payload["seed"]) if payload.get("seed") is not None else None,
        )


@dataclass
class DatasetSample:
    """Unified Phase 1 sample container shared across M1-M4."""

    sample_id: str
    image: ImageArray
    label: int
    class_name: str
    dataset_name: str
    resolution: tuple[int, int]
    perturbation: PerturbationConfig = field(default_factory=PerturbationConfig)
    source_path: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.sample_id:
            raise ValueError("sample_id must not be empty.")
        if self.label < 0:
            raise ValueError(f"label must be >= 0, got {self.label}.")
        if not self.class_name:
            raise ValueError("class_name must not be empty.")
        if not self.dataset_name:
            raise ValueError("dataset_name must not be empty.")
        self.image = as_uint8_image(self.image)
        self.resolution = validate_resolution(self.resolution)
        actual_res = (int(self.image.shape[0]), int(self.image.shape[1]))
        if actual_res != self.resolution:
            raise ValueError(
                f"Sample {self.sample_id!r} resolution {self.resolution} "
                f"does not match image shape {actual_res}."
            )

    @property
    def channels(self) -> int:
        """Number of image channels (1 for grayscale, 3 for RGB)."""
        return 1 if len(self.image.shape) == 2 else int(self.image.shape[2])

    def to_manifest_entry(self) -> dict[str, Any]:
        """Serialize sample metadata (excluding raw pixel data) for split manifests."""
        return {
            "sample_id": self.sample_id,
            "label": self.label,
            "class_name": self.class_name,
            "dataset_name": self.dataset_name,
            "resolution": [self.resolution[0], self.resolution[1]],
            "channels": self.channels,
            "perturbation": self.perturbation.to_dict(),
            "source_path": self.source_path,
            "metadata": dict(self.metadata),
        }


@dataclass
class DatasetSplit:
    """Deterministic stratified train/val/test split with leakage verification."""

    dataset_name: str
    seed: int
    class_names: tuple[str, ...]
    train: list[DatasetSample]
    val: list[DatasetSample]
    test: list[DatasetSample]
    ratios: tuple[float, float, float] = (0.7, 0.15, 0.15)

    def __post_init__(self) -> None:
        if not self.dataset_name:
            raise ValueError("dataset_name must not be empty.")
        if not self.class_names:
            raise ValueError("class_names must not be empty.")
        self.verify_no_leakage()

    @property
    def labels(self) -> list[int]:
        """Ordered integer class labels ``0 .. len(class_names) - 1``."""
        return list(range(len(self.class_names)))

    @property
    def all_samples(self) -> list[DatasetSample]:
        """All samples across train, val, and test."""
        return [*self.train, *self.val, *self.test]

    @property
    def split_sizes(self) -> dict[str, int]:
        """Sample counts per partition."""
        return {
            "train": len(self.train),
            "val": len(self.val),
            "test": len(self.test),
        }

    def verify_no_leakage(self) -> None:
        """Raise ValueError if any sample_id appears in more than one split."""
        seen: dict[str, str] = {}
        for split_name, partition in (
            ("train", self.train),
            ("val", self.val),
            ("test", self.test),
        ):
            for sample in partition:
                prev = seen.get(sample.sample_id)
                if prev is not None:
                    raise ValueError(
                        f"Data leakage detected: sample_id {sample.sample_id!r} "
                        f"appears in both {prev!r} and {split_name!r}."
                    )
                seen[sample.sample_id] = split_name

    def get_images_and_labels(
        self,
        partition: str = "test",
    ) -> tuple[list[ImageArray], list[int]]:
        """Extract ``(images, labels)`` lists for a named partition."""
        if partition == "train":
            selected = self.train
        elif partition == "val":
            selected = self.val
        elif partition == "test":
            selected = self.test
        else:
            raise ValueError(
                f"Unknown partition {partition!r}; expected 'train', 'val', or 'test'."
            )
        return [s.image for s in selected], [s.label for s in selected]

    def to_manifest(self) -> dict[str, Any]:
        """Serialize split membership and metadata (without raw pixels) to a dict."""
        return {
            "dataset_name": self.dataset_name,
            "seed": self.seed,
            "class_names": list(self.class_names),
            "ratios": [float(r) for r in self.ratios],
            "split_sizes": self.split_sizes,
            "splits": {
                "train": [s.to_manifest_entry() for s in self.train],
                "val": [s.to_manifest_entry() for s in self.val],
                "test": [s.to_manifest_entry() for s in self.test],
            },
        }


def _apportion_split_counts(
    total: int,
    ratios: tuple[float, float, float],
) -> tuple[int, int, int]:
    """Deterministically apportion ``total`` items across (train, val, test).

    Uses Hamilton (largest-remainder) apportionment on exact target quotas and
    guarantees that when ``total`` is at least the number of positive-ratio
    partitions, every positive-ratio partition receives at least one sample.
    """
    active = [i for i, r in enumerate(ratios) if r > 0.0]
    if total == 0 or not active:
        return (0, 0, 0)

    exact = [ratios[i] * total for i in range(3)]
    counts = [int(math.floor(x)) if ratios[i] > 0.0 else 0 for i, x in enumerate(exact)]
    leftover = total - sum(counts)

    if leftover > 0:
        remainders = sorted(
            active,
            key=lambda i: (exact[i] - counts[i], ratios[i], -i),
            reverse=True,
        )
        for i in range(leftover):
            counts[remainders[i % len(remainders)]] += 1

    if total >= len(active):
        for idx in active:
            if counts[idx] == 0:
                donors = [d for d in active if counts[d] > 1]
                donor = max(donors, key=lambda d: (counts[d] - exact[d], counts[d], -d))
                counts[donor] -= 1
                counts[idx] += 1

    return counts[0], counts[1], counts[2]


def stratified_split(
    samples: Sequence[DatasetSample],
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = DEFAULT_SEED,
    dataset_name: str | None = None,
) -> DatasetSplit:
    """Split samples into deterministic stratified train/val/test partitions."""
    if not samples:
        raise ValueError("samples must not be empty.")
    ratios = (float(train_ratio), float(val_ratio), float(test_ratio))
    if any(r < 0.0 for r in ratios):
        raise ValueError(f"Split ratios must be non-negative, got {ratios}.")
    if not math.isclose(sum(ratios), 1.0, rel_tol=1e-6, abs_tol=1e-6):
        raise ValueError(f"Split ratios must sum to 1.0, got {ratios} (sum={sum(ratios):.6f}).")

    seen_ids: set[str] = set()
    label_to_name: dict[int, str] = {}
    by_label: dict[int, list[DatasetSample]] = {}
    for sample in samples:
        if sample.sample_id in seen_ids:
            raise ValueError(f"Duplicate sample_id {sample.sample_id!r} in input samples.")
        seen_ids.add(sample.sample_id)
        existing_name = label_to_name.get(sample.label)
        if existing_name is not None and existing_name != sample.class_name:
            raise ValueError(
                f"Inconsistent class_name for label {sample.label}: "
                f"{existing_name!r} vs {sample.class_name!r}."
            )
        label_to_name[sample.label] = sample.class_name
        by_label.setdefault(sample.label, []).append(sample)

    sorted_labels = sorted(by_label)
    expected_labels = list(range(len(sorted_labels)))
    if sorted_labels != expected_labels:
        class_names = tuple(label_to_name[lbl] for lbl in sorted_labels)
    else:
        class_names = tuple(label_to_name[lbl] for lbl in expected_labels)

    rng = random.Random(seed)
    train_samples: list[DatasetSample] = []
    val_samples: list[DatasetSample] = []
    test_samples: list[DatasetSample] = []

    for lbl in sorted_labels:
        group = sorted(by_label[lbl], key=lambda s: s.sample_id)
        rng.shuffle(group)
        n_train, n_val, n_test = _apportion_split_counts(len(group), ratios)
        train_samples.extend(group[:n_train])
        val_samples.extend(group[n_train : n_train + n_val])
        test_samples.extend(group[n_train + n_val : n_train + n_val + n_test])

    rng.shuffle(train_samples)
    rng.shuffle(val_samples)
    rng.shuffle(test_samples)

    resolved_name = dataset_name if dataset_name is not None else samples[0].dataset_name
    return DatasetSplit(
        dataset_name=resolved_name,
        seed=int(seed),
        class_names=class_names,
        train=train_samples,
        val=val_samples,
        test=test_samples,
        ratios=ratios,
    )


def save_split_manifest(
    split: DatasetSplit,
    output_path: Path | str | None = None,
) -> Path:
    """Write a DatasetSplit JSON manifest to disk (defaults under gitignored data/manifests)."""
    split.verify_no_leakage()
    path = (
        Path(output_path)
        if output_path is not None
        else DEFAULT_MANIFEST_DIR / f"{split.dataset_name}_seed{split.seed}_manifest.json"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(split.to_manifest(), indent=2, sort_keys=True) + "\n"
    path.write_text(encoded, encoding="utf-8")
    return path


def load_split_manifest(manifest_path: Path | str) -> dict[str, Any]:
    """Load and validate a JSON split manifest, asserting zero partition overlap."""
    path = Path(manifest_path)
    if not path.is_file():
        raise FileNotFoundError(f"Split manifest not found: {path}")

    payload = json.loads(path.read_text(encoding="utf-8"))
    required_keys = {"dataset_name", "seed", "class_names", "ratios", "splits"}
    missing = required_keys - set(payload)
    if missing:
        raise ValueError(f"Split manifest {path} is missing required keys: {sorted(missing)}.")

    splits = payload["splits"]
    if not isinstance(splits, dict) or not {"train", "val", "test"}.issubset(splits):
        raise ValueError(f"Split manifest {path} must define 'train', 'val', and 'test' splits.")

    seen: dict[str, str] = {}
    for split_name in ("train", "val", "test"):
        for entry in splits[split_name]:
            sid = str(entry["sample_id"])
            if sid in seen:
                raise ValueError(
                    f"Manifest leakage detected in {path}: sample_id {sid!r} "
                    f"appears in both {seen[sid]!r} and {split_name!r}."
                )
            seen[sid] = split_name
    return payload


def apply_split_manifest(
    samples: Sequence[DatasetSample],
    manifest: Mapping[str, Any],
) -> DatasetSplit:
    """Reconstruct a DatasetSplit from a loaded manifest and matching sample pool."""
    by_id = {sample.sample_id: sample for sample in samples}
    if len(by_id) != len(samples):
        raise ValueError("Input samples contain duplicate sample_id values.")

    splits_map = manifest["splits"]
    rebuilt: dict[str, list[DatasetSample]] = {}
    for split_name in ("train", "val", "test"):
        entries = splits_map[split_name]
        partition: list[DatasetSample] = []
        for entry in entries:
            sid = str(entry["sample_id"])
            if sid not in by_id:
                raise ValueError(
                    f"Manifest references sample_id {sid!r} not found in provided samples."
                )
            partition.append(by_id[sid])
        rebuilt[split_name] = partition

    ratios_raw = manifest["ratios"]
    if len(ratios_raw) != 3:
        raise ValueError(f"Manifest ratios must contain 3 values, got {ratios_raw!r}.")
    return DatasetSplit(
        dataset_name=str(manifest["dataset_name"]),
        seed=int(manifest["seed"]),
        class_names=tuple(str(c) for c in manifest["class_names"]),
        train=rebuilt["train"],
        val=rebuilt["val"],
        test=rebuilt["test"],
        ratios=(float(ratios_raw[0]), float(ratios_raw[1]), float(ratios_raw[2])),
    )
