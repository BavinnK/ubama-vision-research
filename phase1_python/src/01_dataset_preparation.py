"""Dataset loaders, deterministic splitting, and synthetic perturbations for Phase 1.

Provides a unified sample/split schema, local loaders for Mendeley 2D Geometric Shapes
and MPEG-7 CE-Shape-1, a deterministic 9-class synthetic shape generator, composable
stress perturbations, and sweep builders compatible with ``metrics.py``.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import struct
import zlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, overload

try:
    import numpy as np
except ImportError:  # pragma: no cover - stdlib fallback for minimal CI environments
    np = None  # type: ignore[assignment]

try:
    import cv2
except ImportError:  # pragma: no cover - optional dependency
    cv2 = None  # type: ignore[assignment]

try:
    from PIL import Image as PILImage
except ImportError:  # pragma: no cover - optional dependency
    PILImage = None  # type: ignore[assignment]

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
    label_ids: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        if not self.dataset_name:
            raise ValueError("dataset_name must not be empty.")
        if not self.class_names:
            raise ValueError("class_names must not be empty.")
        self.verify_no_leakage()
        if self.label_ids is None:
            observed = sorted({s.label for s in self.all_samples})
            default_ids = tuple(range(len(self.class_names)))
            if observed and not set(observed).issubset(default_ids):
                self.label_ids = tuple(observed)
            else:
                self.label_ids = default_ids
        else:
            normalized_ids = tuple(int(lbl) for lbl in self.label_ids)
            if not normalized_ids:
                raise ValueError("label_ids must not be empty when explicitly provided.")
            if len(set(normalized_ids)) != len(normalized_ids):
                raise ValueError(f"label_ids must not contain duplicates, got {normalized_ids}.")
            self.label_ids = normalized_ids

    @property
    def labels(self) -> list[int]:
        """Ordered integer class labels corresponding to ``class_names``."""
        assert self.label_ids is not None
        return list(self.label_ids)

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
            "label_ids": list(self.labels),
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

    sorted_labels = tuple(sorted(by_label))
    class_names = tuple(label_to_name[lbl] for lbl in sorted_labels)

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
        label_ids=sorted_labels,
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
    label_ids_raw = manifest.get("label_ids")
    label_ids = tuple(int(v) for v in label_ids_raw) if label_ids_raw is not None else None
    return DatasetSplit(
        dataset_name=str(manifest["dataset_name"]),
        seed=int(manifest["seed"]),
        class_names=tuple(str(c) for c in manifest["class_names"]),
        train=rebuilt["train"],
        val=rebuilt["val"],
        test=rebuilt["test"],
        ratios=(float(ratios_raw[0]), float(ratios_raw[1]), float(ratios_raw[2])),
        label_ids=label_ids,
    )


def _paeth_predictor(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa = abs(p - a)
    pb = abs(p - b)
    pc = abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    if pb <= pc:
        return b
    return c


def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)


def _write_png_stdlib(image: ImageArray, path: Path) -> None:
    buf, shape = _image_to_buffer(image)
    height, width = shape[0], shape[1]
    channels = 1 if len(shape) == 2 else 3
    color_type = 0 if channels == 1 else 2
    stride = width * channels
    raw = bytearray()
    for row in range(height):
        raw.append(0)  # Filter type 0 (None)
        start = row * stride
        raw.extend(buf[start : start + stride])

    ihdr = struct.pack(">IIBBBBB", width, height, 8, color_type, 0, 0, 0)
    compressed = zlib.compress(bytes(raw), level=6)
    payload = (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", compressed)
        + _png_chunk(b"IEND", b"")
    )
    path.write_bytes(payload)


def _read_png_stdlib(raw_bytes: bytes) -> ImageArray:
    if not raw_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError("Invalid PNG file signature.")

    pos = 8
    width = 0
    height = 0
    bit_depth = 0
    color_type = -1
    idat_parts: list[bytes] = []

    while pos + 8 <= len(raw_bytes):
        length = struct.unpack(">I", raw_bytes[pos : pos + 4])[0]
        chunk_type = raw_bytes[pos + 4 : pos + 8]
        chunk_data = raw_bytes[pos + 8 : pos + 8 + length]
        pos += 12 + length
        if chunk_type == b"IHDR":
            width, height, bit_depth, color_type, comp, flt, interlace = struct.unpack(
                ">IIBBBBB", chunk_data
            )
            if bit_depth != 8 or comp != 0 or flt != 0 or interlace != 0:
                raise RuntimeError(
                    "Stdlib PNG reader supports non-interlaced 8-bit PNGs only; "
                    "install pillow or opencv-python for extended PNG formats."
                )
        elif chunk_type == b"IDAT":
            idat_parts.append(chunk_data)
        elif chunk_type == b"IEND":
            break

    channels_map = {0: 1, 2: 3, 4: 2, 6: 4}
    if color_type not in channels_map or width <= 0 or height <= 0:
        raise RuntimeError(
            f"Unsupported PNG color type {color_type} in stdlib reader; "
            "install pillow or opencv-python."
        )

    bpp = channels_map[color_type]
    stride = width * bpp
    decompressed = zlib.decompress(b"".join(idat_parts))
    expected_len = height * (stride + 1)
    if len(decompressed) < expected_len:
        raise ValueError("Corrupted PNG image data.")

    unfiltered = bytearray(height * stride)
    prev_row = bytearray(stride)
    for r in range(height):
        src_base = r * (stride + 1)
        flt_type = decompressed[src_base]
        row_out = bytearray(stride)
        for i in range(stride):
            raw_val = decompressed[src_base + 1 + i]
            left = row_out[i - bpp] if i >= bpp else 0
            up = prev_row[i]
            up_left = prev_row[i - bpp] if i >= bpp else 0
            if flt_type == 0:
                val = raw_val
            elif flt_type == 1:
                val = (raw_val + left) & 0xFF
            elif flt_type == 2:
                val = (raw_val + up) & 0xFF
            elif flt_type == 3:
                val = (raw_val + ((left + up) >> 1)) & 0xFF
            elif flt_type == 4:
                val = (raw_val + _paeth_predictor(left, up, up_left)) & 0xFF
            else:
                raise ValueError(f"Unsupported PNG scanline filter type: {flt_type}.")
            row_out[i] = val
        unfiltered[r * stride : (r + 1) * stride] = row_out
        prev_row = row_out

    if color_type == 0:
        return _image_from_buffer(unfiltered, (height, width))
    if color_type == 2:
        return _image_from_buffer(unfiltered, (height, width, 3))
    if color_type == 4:
        gray = bytearray(unfiltered[0::2])
        return _image_from_buffer(gray, (height, width))

    rgb = bytearray(height * width * 3)
    dst = 0
    for src in range(0, len(unfiltered), 4):
        rgb[dst] = unfiltered[src]
        rgb[dst + 1] = unfiltered[src + 1]
        rgb[dst + 2] = unfiltered[src + 2]
        dst += 3
    return _image_from_buffer(rgb, (height, width, 3))


def _read_pnm_stdlib(raw_bytes: bytes) -> ImageArray:
    tokens: list[bytes] = []
    pos = 0
    n = len(raw_bytes)
    while len(tokens) < 4 and pos < n:
        ch = raw_bytes[pos : pos + 1]
        if ch in b" \t\r\n":
            pos += 1
            continue
        if ch == b"#":
            nl = raw_bytes.find(b"\n", pos)
            pos = n if nl == -1 else nl + 1
            continue
        start = pos
        while pos < n and raw_bytes[pos : pos + 1] not in b" \t\r\n#":
            pos += 1
        tokens.append(raw_bytes[start:pos])

    if len(tokens) < 4:
        raise ValueError("Invalid PGM/PPM header.")
    magic = tokens[0]
    width = int(tokens[1])
    height = int(tokens[2])
    maxval = int(tokens[3])
    if maxval <= 0 or maxval > 255:
        raise ValueError(f"Unsupported PNM maxval {maxval}; expected 1..255.")
    if pos < n and raw_bytes[pos : pos + 1] in b" \t\r\n":
        pos += 1
    body = raw_bytes[pos:]
    if magic == b"P5":
        return _image_from_buffer(body[: height * width], (height, width))
    if magic == b"P6":
        return _image_from_buffer(body[: height * width * 3], (height, width, 3))
    raise ValueError(f"Unsupported PNM format {magic!r}; expected P5 or P6.")


def to_grayscale(image: ImageArray) -> ImageArray:
    """Convert an RGB or grayscale uint8 image to 2D grayscale ``(H, W)``."""
    arr = as_uint8_image(image)
    if len(arr.shape) == 2:
        return arr.copy()
    if np is not None and isinstance(arr, np.ndarray):
        lum = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
        return np.clip(np.rint(lum), 0, 255).astype(np.uint8)
    buf, shape = _image_to_buffer(arr)
    height, width = shape[0], shape[1]
    out = bytearray(height * width)
    for idx in range(height * width):
        base = idx * 3
        out[idx] = _clamp_u8(0.299 * buf[base] + 0.587 * buf[base + 1] + 0.114 * buf[base + 2])
    return _image_from_buffer(out, (height, width))


def to_rgb(image: ImageArray) -> ImageArray:
    """Convert a grayscale or RGB uint8 image to 3-channel RGB ``(H, W, 3)``."""
    arr = as_uint8_image(image)
    if len(arr.shape) == 3:
        return arr.copy()
    if np is not None and isinstance(arr, np.ndarray):
        return np.repeat(arr[:, :, np.newaxis], 3, axis=2)
    buf, shape = _image_to_buffer(arr)
    height, width = shape[0], shape[1]
    out = bytearray(height * width * 3)
    dst = 0
    for val in buf:
        out[dst] = val
        out[dst + 1] = val
        out[dst + 2] = val
        dst += 3
    return _image_from_buffer(out, (height, width, 3))


def _pil_to_image(pil_img: Any, grayscale: bool) -> ImageArray:
    """Convert an open Pillow Image into a writable uint8 ndarray or Uint8Image."""
    converted = pil_img.convert("L" if grayscale else "RGB")
    if np is not None:
        return as_uint8_image(np.array(converted, dtype=np.uint8, copy=True))
    width, height = converted.size
    shape: tuple[int, ...] = (height, width) if grayscale else (height, width, 3)
    return _image_from_buffer(converted.tobytes(), shape)


def load_image(path: Path | str, grayscale: bool = False) -> ImageArray:
    """Load an image file into a uint8 grayscale ``(H, W)`` or RGB ``(H, W, 3)`` array."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Image file not found: {file_path}")

    suffix = file_path.suffix.lower()
    if suffix == ".gif" and PILImage is not None:
        with PILImage.open(file_path) as pil_img:
            return _pil_to_image(pil_img, grayscale=grayscale)

    if cv2 is not None and np is not None:
        flag = cv2.IMREAD_GRAYSCALE if grayscale else cv2.IMREAD_COLOR
        img = cv2.imread(str(file_path), flag)
        if img is not None:
            if not grayscale and img.ndim == 3:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            return as_uint8_image(img)

    if PILImage is not None:
        with PILImage.open(file_path) as pil_img:
            return _pil_to_image(pil_img, grayscale=grayscale)

    raw_bytes = file_path.read_bytes()
    if suffix == ".png" or raw_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        img = _read_png_stdlib(raw_bytes)
    elif suffix in {".pgm", ".ppm"} or raw_bytes[:2] in {b"P5", b"P6"}:
        img = _read_pnm_stdlib(raw_bytes)
    else:
        raise RuntimeError(
            f"Cannot decode image format {suffix!r} without opencv-python or pillow installed: "
            f"{file_path}"
        )
    return to_grayscale(img) if grayscale else to_rgb(img)


def save_image(image: ImageArray, path: Path | str) -> Path:
    """Save a uint8 grayscale or RGB image to disk (PNG supported in pure stdlib)."""
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    arr = as_uint8_image(image)
    suffix = file_path.suffix.lower()

    if cv2 is not None and np is not None and isinstance(arr, np.ndarray) and suffix != ".gif":
        to_write = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR) if arr.ndim == 3 else arr
        if cv2.imwrite(str(file_path), to_write):
            return file_path

    if PILImage is not None:
        if np is not None and isinstance(arr, np.ndarray):
            PILImage.fromarray(arr).save(file_path)
            return file_path
        buf, shape = _image_to_buffer(arr)
        mode = "L" if len(shape) == 2 else "RGB"
        PILImage.frombytes(mode, (shape[1], shape[0]), buf).save(file_path)
        return file_path

    if suffix == ".png":
        _write_png_stdlib(arr, file_path)
        return file_path
    if suffix in {".pgm", ".ppm"}:
        buf, shape = _image_to_buffer(arr)
        if suffix == ".pgm":
            gray_buf, gray_shape = _image_to_buffer(to_grayscale(arr))
            header = f"P5\n{gray_shape[1]} {gray_shape[0]}\n255\n".encode("ascii")
            file_path.write_bytes(header + gray_buf)
            return file_path
        rgb_buf, rgb_shape = _image_to_buffer(to_rgb(arr))
        header = f"P6\n{rgb_shape[1]} {rgb_shape[0]}\n255\n".encode("ascii")
        file_path.write_bytes(header + rgb_buf)
        return file_path

    raise RuntimeError(
        f"Saving {suffix!r} requires opencv-python or pillow; pure-stdlib supports .png/.pgm/.ppm."
    )


def resize_image(image: ImageArray, resolution: tuple[int, int]) -> ImageArray:
    """Resize a uint8 grayscale or RGB image to exact ``(height, width)``."""
    target_h, target_w = validate_resolution(resolution)
    arr = as_uint8_image(image)
    src_h, src_w = int(arr.shape[0]), int(arr.shape[1])
    if (src_h, src_w) == (target_h, target_w):
        return arr.copy()

    if cv2 is not None and np is not None and isinstance(arr, np.ndarray):
        interp = cv2.INTER_AREA if (target_h < src_h or target_w < src_w) else cv2.INTER_LINEAR
        resized = cv2.resize(arr, (target_w, target_h), interpolation=interp)
        return as_uint8_image(resized)

    if np is not None and isinstance(arr, np.ndarray):
        ys = (np.arange(target_h, dtype=np.float64) + 0.5) * (src_h / target_h) - 0.5
        xs = (np.arange(target_w, dtype=np.float64) + 0.5) * (src_w / target_w) - 0.5
        ys = np.clip(ys, 0.0, src_h - 1.0)
        xs = np.clip(xs, 0.0, src_w - 1.0)
        y0 = np.floor(ys).astype(np.int64)
        x0 = np.floor(xs).astype(np.int64)
        y1 = np.minimum(y0 + 1, src_h - 1)
        x1 = np.minimum(x0 + 1, src_w - 1)
        wy = (ys - y0)[:, np.newaxis]
        wx = (xs - x0)[np.newaxis, :]
        src_f = arr.astype(np.float64)
        if arr.ndim == 2:
            top = (
                src_f[y0[:, None], x0[None, :]] * (1.0 - wx)
                + src_f[y0[:, None], x1[None, :]] * wx
            )
            bot = (
                src_f[y1[:, None], x0[None, :]] * (1.0 - wx)
                + src_f[y1[:, None], x1[None, :]] * wx
            )
            out = top * (1.0 - wy) + bot * wy
        else:
            wy3 = wy[:, :, np.newaxis]
            wx3 = wx[:, :, np.newaxis]
            top = (
                src_f[y0[:, None], x0[None, :], :] * (1.0 - wx3)
                + src_f[y0[:, None], x1[None, :], :] * wx3
            )
            bot = (
                src_f[y1[:, None], x0[None, :], :] * (1.0 - wx3)
                + src_f[y1[:, None], x1[None, :], :] * wx3
            )
            out = top * (1.0 - wy3) + bot * wy3
        return np.clip(np.rint(out), 0, 255).astype(np.uint8)

    buf, shape = _image_to_buffer(arr)
    channels = 1 if len(shape) == 2 else 3
    out_buf = bytearray(target_h * target_w * channels)
    scale_y = src_h / target_h
    scale_x = src_w / target_w
    dst = 0
    for ty in range(target_h):
        sy = min(max((ty + 0.5) * scale_y - 0.5, 0.0), src_h - 1.0)
        y0 = int(math.floor(sy))
        y1 = min(y0 + 1, src_h - 1)
        wy = sy - y0
        for tx in range(target_w):
            sx = min(max((tx + 0.5) * scale_x - 0.5, 0.0), src_w - 1.0)
            x0 = int(math.floor(sx))
            x1 = min(x0 + 1, src_w - 1)
            wx = sx - x0
            i00 = (y0 * src_w + x0) * channels
            i01 = (y0 * src_w + x1) * channels
            i10 = (y1 * src_w + x0) * channels
            i11 = (y1 * src_w + x1) * channels
            for ch in range(channels):
                top = buf[i00 + ch] * (1.0 - wx) + buf[i01 + ch] * wx
                bot = buf[i10 + ch] * (1.0 - wx) + buf[i11 + ch] * wx
                out_buf[dst] = _clamp_u8(top * (1.0 - wy) + bot * wy)
                dst += 1
    out_shape: tuple[int, ...] = (
        (target_h, target_w) if channels == 1 else (target_h, target_w, 3)
    )
    return _image_from_buffer(out_buf, out_shape)


def _list_image_files(root: Path) -> list[Path]:
    files = [
        p
        for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
    ]
    files.sort(key=lambda p: p.relative_to(root).as_posix().lower())
    return files


_GENERIC_WRAPPER_DIR_NAMES: frozenset[str] = frozenset(
    {"output", "images", "imgs", "data", "dataset", "shapes", "original", "gif", "png", "all"}
)


def _extract_stem_alpha_prefix(stem: str) -> str:
    """Extract a normalized alphabetic class-like prefix from a flat image filename stem."""
    cleaned = re.sub(r"[-_]\d+$", "", stem)
    prefix = re.split(r"[_-]", cleaned, maxsplit=1)[0].strip().lower()
    return prefix if any(ch.isalpha() for ch in prefix) else ""


def _unwrap_single_wrapper_dir(root: Path) -> Path:
    """Descend through non-class wrapper directories (e.g., ``archive/output/``) if present."""
    current = root
    while True:
        direct_images = [
            p
            for p in current.iterdir()
            if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
        ]
        subdirs = [p for p in current.iterdir() if p.is_dir() and not p.name.startswith(".")]
        if not direct_images and len(subdirs) == 1:
            child = subdirs[0]
            child_subdirs = [
                p for p in child.iterdir() if p.is_dir() and not p.name.startswith(".")
            ]
            child_images = [
                p
                for p in child.iterdir()
                if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
            ]
            # Unwrap pure container directories (handles 1-level, 2-level, or deeper zip roots)
            if not child_images and child_subdirs:
                current = child
                continue
            # Unwrap flat-image folders only when files encode multiple classes or live under
            # a known generic wrapper name, preserving single-class directories like ``circle/``.
            if child_images and not child_subdirs:
                alpha_prefixes = {
                    pref
                    for pref in (_extract_stem_alpha_prefix(p.stem) for p in child_images)
                    if pref
                }
                if len(alpha_prefixes) >= 2 or (
                    alpha_prefixes and child.name.strip().lower() in _GENERIC_WRAPPER_DIR_NAMES
                ):
                    current = child
                    continue
        break
    return current


def _parse_mendeley_class_name(file_path: Path, effective_root: Path) -> str:
    rel_parts = file_path.relative_to(effective_root).parts
    if len(rel_parts) >= 2:
        raw_name = rel_parts[0]
    else:
        stem = file_path.stem
        prefix = re.split(r"[_-]", stem, maxsplit=1)[0]
        raw_name = prefix if prefix else stem
    return re.sub(r"\s+", "_", raw_name.strip().lower())


def _parse_mpeg7_class_name(file_path: Path, effective_root: Path) -> str:
    rel_parts = file_path.relative_to(effective_root).parts
    if len(rel_parts) >= 2:
        raw_name = rel_parts[0]
    else:
        stem = file_path.stem
        cleaned = re.sub(r"[-_]\d+$", "", stem)
        raw_name = cleaned if cleaned else stem
    return re.sub(r"\s+", "_", raw_name.strip().lower())


def _build_disk_dataset_samples(
    files: Sequence[Path],
    root: Path,
    effective_root: Path,
    dataset_name: str,
    class_parser: Any,
    resolution: tuple[int, int],
    grayscale: bool,
    max_per_class: int | None,
    seed: int,
) -> list[DatasetSample]:
    target_res = validate_resolution(resolution)
    if max_per_class is not None and max_per_class <= 0:
        raise ValueError(f"max_per_class must be positive when set, got {max_per_class}.")

    grouped: dict[str, list[Path]] = {}
    for file_path in files:
        cls_name = class_parser(file_path, effective_root)
        grouped.setdefault(cls_name, []).append(file_path)

    rng = random.Random(seed)
    samples: list[DatasetSample] = []
    for label_idx, cls_name in enumerate(sorted(grouped)):
        cls_files = sorted(grouped[cls_name], key=lambda p: p.relative_to(root).as_posix().lower())
        if max_per_class is not None and len(cls_files) > max_per_class:
            indices = sorted(rng.sample(range(len(cls_files)), k=max_per_class))
            cls_files = [cls_files[i] for i in indices]

        for sample_idx, file_path in enumerate(cls_files):
            img = load_image(file_path, grayscale=grayscale)
            img = resize_image(img, target_res)
            rel_posix = file_path.relative_to(root).as_posix()
            samples.append(
                DatasetSample(
                    sample_id=f"{dataset_name}:{cls_name}:{sample_idx:05d}",
                    image=img,
                    label=label_idx,
                    class_name=cls_name,
                    dataset_name=dataset_name,
                    resolution=target_res,
                    perturbation=PerturbationConfig(perturbation_type="none", severity=0.0),
                    source_path=rel_posix,
                )
            )
    return samples


@overload
def load_mendeley_shapes(
    data_dir: Path | str = DEFAULT_MENDELEY_DIR,
    resolution: tuple[int, int] = DEFAULT_RESOLUTION,
    grayscale: bool = False,
    max_per_class: int | None = None,
    split: Literal[False] = False,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = DEFAULT_SEED,
) -> list[DatasetSample]: ...


@overload
def load_mendeley_shapes(
    data_dir: Path | str = DEFAULT_MENDELEY_DIR,
    resolution: tuple[int, int] = DEFAULT_RESOLUTION,
    grayscale: bool = False,
    max_per_class: int | None = None,
    split: Literal[True] = True,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = DEFAULT_SEED,
) -> DatasetSplit: ...


def load_mendeley_shapes(
    data_dir: Path | str = DEFAULT_MENDELEY_DIR,
    resolution: tuple[int, int] = DEFAULT_RESOLUTION,
    grayscale: bool = False,
    max_per_class: int | None = None,
    split: bool = False,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = DEFAULT_SEED,
) -> list[DatasetSample] | DatasetSplit:
    """Load the Mendeley 2D Geometric Shapes dataset from a local directory.

    Supports both class-subdirectory trees (``<data_dir>/<class_name>/*.png``) and
    flat filename-prefixed directories (``<data_dir>/<ClassName>_<id>.png``).
    """
    root = Path(data_dir)
    if not root.exists() or not root.is_dir():
        raise FileNotFoundError(
            f"Mendeley 2D Geometric Shapes directory not found at '{root}'. "
            f"Download the dataset locally and place class folders or shape images under "
            f"'{DEFAULT_MENDELEY_DIR}' (gitignored; never commit raw image datasets)."
        )

    files = _list_image_files(root)
    if not files:
        raise FileNotFoundError(
            f"No supported image files found under Mendeley directory '{root}'. "
            f"Place the 9 geometric shape classes under '{DEFAULT_MENDELEY_DIR}/<class_name>/' "
            f"or as '<ClassName>_<id>.png' files."
        )

    effective_root = _unwrap_single_wrapper_dir(root)
    samples = _build_disk_dataset_samples(
        files=files,
        root=root,
        effective_root=effective_root,
        dataset_name="mendeley",
        class_parser=_parse_mendeley_class_name,
        resolution=resolution,
        grayscale=grayscale,
        max_per_class=max_per_class,
        seed=seed,
    )
    if split:
        return stratified_split(
            samples,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            test_ratio=test_ratio,
            seed=seed,
            dataset_name="mendeley",
        )
    return samples


@overload
def load_mpeg7_shapes(
    data_dir: Path | str = DEFAULT_MPEG7_DIR,
    resolution: tuple[int, int] = DEFAULT_RESOLUTION,
    grayscale: bool = True,
    max_per_class: int | None = None,
    split: Literal[False] = False,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = DEFAULT_SEED,
) -> list[DatasetSample]: ...


@overload
def load_mpeg7_shapes(
    data_dir: Path | str = DEFAULT_MPEG7_DIR,
    resolution: tuple[int, int] = DEFAULT_RESOLUTION,
    grayscale: bool = True,
    max_per_class: int | None = None,
    split: Literal[True] = True,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = DEFAULT_SEED,
) -> DatasetSplit: ...


def load_mpeg7_shapes(
    data_dir: Path | str = DEFAULT_MPEG7_DIR,
    resolution: tuple[int, int] = DEFAULT_RESOLUTION,
    grayscale: bool = True,
    max_per_class: int | None = None,
    split: bool = False,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = DEFAULT_SEED,
) -> list[DatasetSample] | DatasetSplit:
    """Load the MPEG-7 CE-Shape-1 silhouette dataset from a local directory.

    Supports both flat ``<class_name>-<idx>.gif/.png`` files (standard MPEG-7
    naming) and ``<data_dir>/<class_name>/*`` subdirectory layouts.
    """
    root = Path(data_dir)
    if not root.exists() or not root.is_dir():
        raise FileNotFoundError(
            f"MPEG-7 CE-Shape-1 directory not found at '{root}'. "
            f"Place the 70-class silhouette images locally under '{DEFAULT_MPEG7_DIR}' "
            f"(gitignored; never commit raw image datasets)."
        )

    files = _list_image_files(root)
    if not files:
        raise FileNotFoundError(
            f"No supported silhouette images found under MPEG-7 directory '{root}'. "
            f"Place '<class>-<index>.gif/.png' files or class subdirectories inside "
            f"'{DEFAULT_MPEG7_DIR}'."
        )

    effective_root = _unwrap_single_wrapper_dir(root)
    samples = _build_disk_dataset_samples(
        files=files,
        root=root,
        effective_root=effective_root,
        dataset_name="mpeg7",
        class_parser=_parse_mpeg7_class_name,
        resolution=resolution,
        grayscale=grayscale,
        max_per_class=max_per_class,
        seed=seed,
    )
    if split:
        return stratified_split(
            samples,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            test_ratio=test_ratio,
            seed=seed,
            dataset_name="mpeg7",
        )
    return samples


DEFAULT_PERTURBATION_LEVELS: dict[str, tuple[float | int, ...]] = {
    "rotation": (0.0, 30.0, 60.0, 90.0, 135.0, 180.0),
    "noise": (0.0, 0.02, 0.05, 0.10, 0.15, 0.20),
    "illumination": (0.0, 0.2, 0.4, 0.6, 0.8),
    "partial_occlusion": (0.0, 0.10, 0.20, 0.30, 0.40),
    "motion_blur": (1, 3, 5, 7, 9),
}


def _normalize_color(
    color: int | Sequence[int],
    grayscale: bool,
) -> int | tuple[int, int, int]:
    if grayscale:
        if isinstance(color, (int, float)):
            return _clamp_u8(float(color))
        if len(color) == 3:
            return _clamp_u8(0.299 * color[0] + 0.587 * color[1] + 0.114 * color[2])
        raise ValueError(f"Expected int or 3-tuple color, got {color!r}.")
    if isinstance(color, (int, float)):
        v = _clamp_u8(float(color))
        return (v, v, v)
    if len(color) == 3:
        return (_clamp_u8(float(color[0])), _clamp_u8(float(color[1])), _clamp_u8(float(color[2])))
    raise ValueError(f"Expected int or 3-tuple RGB color, got {color!r}.")


def _shape_polygon_vertices(shape_name: str, radius: float) -> list[tuple[float, float]]:
    """Return local (x, y) vertices for polygonal geometric shape classes."""
    if shape_name == "triangle":
        return [
            (radius * math.cos(-math.pi / 2.0 + 2.0 * math.pi * i / 3.0),
             radius * math.sin(-math.pi / 2.0 + 2.0 * math.pi * i / 3.0))
            for i in range(3)
        ]
    if shape_name == "pentagon":
        return [
            (radius * math.cos(-math.pi / 2.0 + 2.0 * math.pi * i / 5.0),
             radius * math.sin(-math.pi / 2.0 + 2.0 * math.pi * i / 5.0))
            for i in range(5)
        ]
    if shape_name == "hexagon":
        return [
            (radius * math.cos(2.0 * math.pi * i / 6.0),
             radius * math.sin(2.0 * math.pi * i / 6.0))
            for i in range(6)
        ]
    if shape_name == "diamond":
        rx = 0.62 * radius
        ry = radius
        return [(0.0, -ry), (rx, 0.0), (0.0, ry), (-rx, 0.0)]
    if shape_name == "star":
        inner = 0.42 * radius
        verts: list[tuple[float, float]] = []
        for i in range(10):
            r = radius if i % 2 == 0 else inner
            theta = -math.pi / 2.0 + i * math.pi / 5.0
            verts.append((r * math.cos(theta), r * math.sin(theta)))
        return verts
    raise ValueError(f"Unsupported polygon shape {shape_name!r}.")


def _point_in_polygon_scalar(
    x: float,
    y: float,
    verts: Sequence[tuple[float, float]],
) -> bool:
    inside = False
    n = len(verts)
    j = n - 1
    for i in range(n):
        xi, yi = verts[i]
        xj, yj = verts[j]
        if (yi > y) != (yj > y):
            x_inter = xi + (y - yi) * (xj - xi) / (yj - yi)
            if x < x_inter:
                inside = not inside
        j = i
    return inside


def _shape_circumradius_factor(shape_key: str) -> float:
    """Return ratio of true shape circumradius (corner reach) to nominal ``radius``."""
    if shape_key == "square":
        return math.hypot(0.85, 0.85)
    if shape_key == "rectangle":
        return math.hypot(1.0, 0.52)
    return 1.0


def render_geometric_shape(
    shape_name: str,
    resolution: tuple[int, int] = DEFAULT_RESOLUTION,
    size_ratio: float = 0.30,
    center_offset: tuple[float, float] = (0.0, 0.0),
    rotation_deg: float = 0.0,
    color: int | Sequence[int] = (230, 230, 230),
    background: int | Sequence[int] = (20, 20, 20),
    grayscale: bool = False,
) -> ImageArray:
    """Deterministically rasterize a single clean geometric shape onto a uint8 canvas."""
    shape_key = shape_name.strip().lower()
    if shape_key not in GEOMETRIC_SHAPE_CLASSES:
        raise ValueError(
            f"Unsupported shape {shape_name!r}; expected one of {GEOMETRIC_SHAPE_CLASSES}."
        )
    height, width = validate_resolution(resolution)
    if not (0.05 <= size_ratio <= 0.49):
        raise ValueError(f"size_ratio must be in [0.05, 0.49], got {size_ratio}.")

    dy_frac, dx_frac = float(center_offset[0]), float(center_offset[1])
    cy = (height - 1) / 2.0 + dy_frac * height
    cx = (width - 1) / 2.0 + dx_frac * width

    circum_factor = _shape_circumradius_factor(shape_key)
    raw_radius = max(2.0, size_ratio * min(height, width))
    dist_to_border = min(cy, (height - 1.0) - cy, cx, (width - 1.0) - cx)
    max_safe_circum = dist_to_border - 0.5
    if max_safe_circum > 0.0:
        radius = min(raw_radius, max_safe_circum / circum_factor)
    else:
        radius = raw_radius

    rad = math.radians(-rotation_deg)
    cos_a = math.cos(rad)
    sin_a = math.sin(rad)

    fg = _normalize_color(color, grayscale=grayscale)
    bg = _normalize_color(background, grayscale=grayscale)

    if np is not None:
        ys, xs = np.mgrid[0:height, 0:width]
        dx = xs.astype(np.float64) - cx
        dy = ys.astype(np.float64) - cy
        lx = dx * cos_a - dy * sin_a
        ly = dx * sin_a + dy * cos_a

        if shape_key == "circle":
            mask = (lx * lx + ly * ly) <= (radius * radius)
        elif shape_key == "ellipse":
            rx = radius
            ry = 0.55 * radius
            mask = ((lx / rx) ** 2 + (ly / ry) ** 2) <= 1.0
        elif shape_key == "square":
            half = 0.85 * radius
            mask = (np.abs(lx) <= half) & (np.abs(ly) <= half)
        elif shape_key == "rectangle":
            half_w = radius
            half_h = 0.52 * radius
            mask = (np.abs(lx) <= half_w) & (np.abs(ly) <= half_h)
        else:
            verts = _shape_polygon_vertices(shape_key, radius)
            mask = np.zeros((height, width), dtype=bool)
            n_verts = len(verts)
            j = n_verts - 1
            for i in range(n_verts):
                xi, yi = verts[i]
                xj, yj = verts[j]
                cond = (yi > ly) != (yj > ly)
                if np.any(cond):
                    x_inter = xi + (ly[cond] - yi) * (xj - xi) / (yj - yi)
                    flip = np.zeros_like(mask)
                    flip[cond] = lx[cond] < x_inter
                    mask ^= flip
                j = i

        if grayscale:
            canvas = np.full((height, width), int(bg), dtype=np.uint8)
            canvas[mask] = int(fg)
            return canvas
        bg_rgb = bg if isinstance(bg, tuple) else (bg, bg, bg)
        fg_rgb = fg if isinstance(fg, tuple) else (fg, fg, fg)
        canvas = np.empty((height, width, 3), dtype=np.uint8)
        canvas[:, :, 0] = bg_rgb[0]
        canvas[:, :, 1] = bg_rgb[1]
        canvas[:, :, 2] = bg_rgb[2]
        canvas[mask] = fg_rgb
        return canvas

    # Pure-stdlib deterministic fallback
    verts_list = (
        _shape_polygon_vertices(shape_key, radius)
        if shape_key not in {"circle", "ellipse", "square", "rectangle"}
        else []
    )
    r2 = radius * radius
    ry_ell = 0.55 * radius
    half_sq = 0.85 * radius
    half_rh = 0.52 * radius

    channels = 1 if grayscale else 3
    out_buf = bytearray(height * width * channels)
    bg_rgb = bg if isinstance(bg, tuple) else (int(bg), int(bg), int(bg))
    fg_rgb = fg if isinstance(fg, tuple) else (int(fg), int(fg), int(fg))
    dst = 0

    for y in range(height):
        dy = y - cy
        for x in range(width):
            dx = x - cx
            lx = dx * cos_a - dy * sin_a
            ly = dx * sin_a + dy * cos_a
            if shape_key == "circle":
                inside = (lx * lx + ly * ly) <= r2
            elif shape_key == "ellipse":
                inside = ((lx / radius) ** 2 + (ly / ry_ell) ** 2) <= 1.0
            elif shape_key == "square":
                inside = abs(lx) <= half_sq and abs(ly) <= half_sq
            elif shape_key == "rectangle":
                inside = abs(lx) <= radius and abs(ly) <= half_rh
            else:
                inside = _point_in_polygon_scalar(lx, ly, verts_list)

            if grayscale:
                out_buf[dst] = int(fg) if inside else int(bg)
                dst += 1
            else:
                pix = fg_rgb if inside else bg_rgb
                out_buf[dst] = pix[0]
                out_buf[dst + 1] = pix[1]
                out_buf[dst + 2] = pix[2]
                dst += 3

    shape_tuple: tuple[int, ...] = (height, width) if grayscale else (height, width, 3)
    return _image_from_buffer(out_buf, shape_tuple)


def generate_synthetic_dataset(
    samples_per_class: int = 20,
    classes: Sequence[str] = GEOMETRIC_SHAPE_CLASSES,
    resolution: tuple[int, int] = DEFAULT_RESOLUTION,
    grayscale: bool = False,
    seed: int = DEFAULT_SEED,
    size_range: tuple[float, float] = (0.20, 0.36),
    rotation_range: tuple[float, float] = (0.0, 360.0),
    position_jitter: float = 0.12,
    vary_color: bool = True,
    dataset_name: str = "synthetic",
) -> list[DatasetSample]:
    """Generate a deterministic synthetic geometric shape dataset.

    Produces identical images and metadata for the same ``seed`` so M1-M4 are
    evaluated under strictly matched shape, pose, color, and resolution conditions.
    """
    if samples_per_class <= 0:
        raise ValueError(f"samples_per_class must be positive, got {samples_per_class}.")
    target_res = validate_resolution(resolution)
    if not classes:
        raise ValueError("classes must not be empty.")
    normalized_classes = tuple(c.strip().lower() for c in classes)
    for cls_name in normalized_classes:
        if cls_name not in GEOMETRIC_SHAPE_CLASSES:
            raise ValueError(
                f"Unknown synthetic shape class {cls_name!r}; "
                f"expected subset of {GEOMETRIC_SHAPE_CLASSES}."
            )
    if size_range[0] <= 0.0 or size_range[0] > size_range[1] or size_range[1] > 0.49:
        raise ValueError(f"Invalid size_range {size_range}; must satisfy 0 < lo <= hi <= 0.49.")
    if position_jitter < 0.0:
        raise ValueError(f"position_jitter must be >= 0, got {position_jitter}.")

    height, width = target_res
    rng = random.Random(seed)
    samples: list[DatasetSample] = []

    for label_idx, cls_name in enumerate(normalized_classes):
        for idx in range(samples_per_class):
            size_ratio = rng.uniform(size_range[0], size_range[1])
            rotation_deg = rng.uniform(rotation_range[0], rotation_range[1])

            radius_px = max(2.0, size_ratio * min(height, width))
            circum_px = radius_px * _shape_circumradius_factor(cls_name)
            max_dy_px = max(0.0, (height - 1.0) / 2.0 - circum_px - 1.0)
            max_dx_px = max(0.0, (width - 1.0) / 2.0 - circum_px - 1.0)
            max_dy = min(position_jitter, max_dy_px / height)
            max_dx = min(position_jitter, max_dx_px / width)
            dy_frac = rng.uniform(-max_dy, max_dy) if max_dy > 0.0 else 0.0
            dx_frac = rng.uniform(-max_dx, max_dx) if max_dx > 0.0 else 0.0

            if grayscale:
                if vary_color:
                    bg_val = rng.randint(5, 45)
                    fg_val = rng.randint(max(bg_val + 110, 155), 250)
                else:
                    bg_val = 20
                    fg_val = 230
                fg_color: int | tuple[int, int, int] = fg_val
                bg_color: int | tuple[int, int, int] = bg_val
            else:
                if vary_color:
                    bg_color = (rng.randint(5, 45), rng.randint(5, 45), rng.randint(5, 45))
                    fg_color = (rng.randint(135, 250), rng.randint(135, 250), rng.randint(135, 250))
                else:
                    bg_color = (20, 20, 20)
                    fg_color = (230, 230, 230)

            img = render_geometric_shape(
                shape_name=cls_name,
                resolution=target_res,
                size_ratio=size_ratio,
                center_offset=(dy_frac, dx_frac),
                rotation_deg=rotation_deg,
                color=fg_color,
                background=bg_color,
                grayscale=grayscale,
            )
            samples.append(
                DatasetSample(
                    sample_id=f"{dataset_name}:{cls_name}:{idx:05d}",
                    image=img,
                    label=label_idx,
                    class_name=cls_name,
                    dataset_name=dataset_name,
                    resolution=target_res,
                    perturbation=PerturbationConfig(perturbation_type="none", severity=0.0),
                    source_path=None,
                    metadata={
                        "size_ratio": size_ratio,
                        "rotation_deg": rotation_deg,
                        "center_offset": [dy_frac, dx_frac],
                        "color": list(fg_color) if isinstance(fg_color, tuple) else fg_color,
                        "background": list(bg_color) if isinstance(bg_color, tuple) else bg_color,
                        "seed": int(seed),
                    },
                )
            )
    return samples


def _derive_rngs(
    rng: Any = None,
    seed: int | None = None,
) -> tuple[random.Random, Any]:
    """Normalize caller RNG/seed into (stdlib_rng, optional_numpy_rng)."""
    if rng is None:
        resolved_seed = DEFAULT_SEED if seed is None else int(seed)
        py_rng = random.Random(resolved_seed)
        np_rng = np.random.default_rng(resolved_seed) if np is not None else None
        return py_rng, np_rng
    if isinstance(rng, int) and not isinstance(rng, bool):
        py_rng = random.Random(rng)
        np_rng = np.random.default_rng(rng) if np is not None else None
        return py_rng, np_rng
    if isinstance(rng, random.Random):
        derived_seed = rng.randrange(0, 2**32)
        np_rng = np.random.default_rng(derived_seed) if np is not None else None
        return rng, np_rng
    if np is not None and isinstance(rng, (np.random.Generator, np.random.RandomState)):
        derived_seed = (
            int(rng.integers(0, 2**31 - 1))
            if isinstance(rng, np.random.Generator)
            else int(rng.randint(0, 2**31 - 1))
        )
        return random.Random(derived_seed), rng
    raise TypeError(
        f"Unsupported rng type {type(rng).__name__!r}; "
        "expected None, int, random.Random, or numpy Generator/RandomState."
    )


def apply_rotation(
    image: ImageArray,
    angle_deg: float,
    border_value: int | Sequence[int] | None = None,
) -> ImageArray:
    """Rotate a uint8 image counter-clockwise around its center by ``angle_deg`` degrees.

    Acts as an exact identity copy when ``angle_deg % 360 == 0``.
    """
    arr = as_uint8_image(image)
    angle = float(angle_deg)
    if not math.isfinite(angle):
        raise ValueError(f"angle_deg must be finite, got {angle_deg!r}.")
    mod_angle = angle % 360.0
    if math.isclose(mod_angle, 0.0, abs_tol=1e-9) or math.isclose(mod_angle, 360.0, abs_tol=1e-9):
        return arr.copy()

    height, width = int(arr.shape[0]), int(arr.shape[1])
    is_gray = len(arr.shape) == 2

    if border_value is None:
        if is_gray:
            border_gray = int(arr[0, 0])
            border_rgb = (border_gray, border_gray, border_gray)
        else:
            px0 = arr[0, 0]
            border_rgb = (int(px0[0]), int(px0[1]), int(px0[2]))
            border_gray = border_rgb[0]
    else:
        norm = _normalize_color(border_value, grayscale=is_gray)
        if is_gray:
            border_gray = int(norm) if not isinstance(norm, tuple) else int(norm[0])
            border_rgb = (border_gray, border_gray, border_gray)
        else:
            border_rgb = norm if isinstance(norm, tuple) else (int(norm), int(norm), int(norm))
            border_gray = border_rgb[0]

    if cv2 is not None and np is not None and isinstance(arr, np.ndarray):
        center = ((width - 1) / 2.0, (height - 1) / 2.0)
        mat = cv2.getRotationMatrix2D(center, angle, 1.0)
        bval: Any = border_gray if is_gray else border_rgb
        rotated = cv2.warpAffine(
            arr,
            mat,
            (width, height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=bval,
        )
        return as_uint8_image(rotated)

    cy = (height - 1) / 2.0
    cx = (width - 1) / 2.0
    rad = math.radians(angle)
    cos_a = math.cos(rad)
    sin_a = math.sin(rad)

    if np is not None and isinstance(arr, np.ndarray):
        ys, xs = np.mgrid[0:height, 0:width]
        dx = xs.astype(np.float64) - cx
        dy = ys.astype(np.float64) - cy
        # Counter-clockwise image rotation in image coordinates (y downwards)
        src_x = cx + dx * cos_a - dy * sin_a
        src_y = cy + dx * sin_a + dy * cos_a
        valid = (src_x >= 0.0) & (src_x <= width - 1.0) & (src_y >= 0.0) & (src_y <= height - 1.0)

        sx_clamped = np.clip(src_x, 0.0, width - 1.0)
        sy_clamped = np.clip(src_y, 0.0, height - 1.0)
        x0 = np.floor(sx_clamped).astype(np.int64)
        y0 = np.floor(sy_clamped).astype(np.int64)
        x1 = np.minimum(x0 + 1, width - 1)
        y1 = np.minimum(y0 + 1, height - 1)
        wx = sx_clamped - x0
        wy = sy_clamped - y0

        src_f = arr.astype(np.float64)
        if is_gray:
            val = (
                src_f[y0, x0] * (1.0 - wx) * (1.0 - wy)
                + src_f[y0, x1] * wx * (1.0 - wy)
                + src_f[y1, x0] * (1.0 - wx) * wy
                + src_f[y1, x1] * wx * wy
            )
            out = np.where(valid, val, float(border_gray))
        else:
            wx3 = wx[:, :, np.newaxis]
            wy3 = wy[:, :, np.newaxis]
            val = (
                src_f[y0, x0, :] * (1.0 - wx3) * (1.0 - wy3)
                + src_f[y0, x1, :] * wx3 * (1.0 - wy3)
                + src_f[y1, x0, :] * (1.0 - wx3) * wy3
                + src_f[y1, x1, :] * wx3 * wy3
            )
            bg_arr = np.array(border_rgb, dtype=np.float64).reshape((1, 1, 3))
            out = np.where(valid[:, :, np.newaxis], val, bg_arr)
        return np.clip(np.rint(out), 0, 255).astype(np.uint8)

    buf, shape = _image_to_buffer(arr)
    channels = 1 if is_gray else 3
    out_buf = bytearray(height * width * channels)
    dst = 0
    for y in range(height):
        dy = y - cy
        for x in range(width):
            dx = x - cx
            sx = cx + dx * cos_a - dy * sin_a
            sy = cy + dx * sin_a + dy * cos_a
            if sx < 0.0 or sx > width - 1.0 or sy < 0.0 or sy > height - 1.0:
                if is_gray:
                    out_buf[dst] = border_gray
                    dst += 1
                else:
                    out_buf[dst] = border_rgb[0]
                    out_buf[dst + 1] = border_rgb[1]
                    out_buf[dst + 2] = border_rgb[2]
                    dst += 3
                continue
            x0 = int(math.floor(sx))
            y0 = int(math.floor(sy))
            x1 = min(x0 + 1, width - 1)
            y1 = min(y0 + 1, height - 1)
            wx = sx - x0
            wy = sy - y0
            i00 = (y0 * width + x0) * channels
            i01 = (y0 * width + x1) * channels
            i10 = (y1 * width + x0) * channels
            i11 = (y1 * width + x1) * channels
            for ch in range(channels):
                top = buf[i00 + ch] * (1.0 - wx) + buf[i01 + ch] * wx
                bot = buf[i10 + ch] * (1.0 - wx) + buf[i11 + ch] * wx
                out_buf[dst] = _clamp_u8(top * (1.0 - wy) + bot * wy)
                dst += 1
    return _image_from_buffer(out_buf, shape)


def apply_noise(
    image: ImageArray,
    level: float,
    mode: str = "gaussian",
    rng: Any = None,
    seed: int | None = None,
) -> ImageArray:
    """Apply deterministic Gaussian or salt-and-pepper noise to a uint8 image.

    For ``mode="gaussian"``, ``level`` in ``[0, 1]`` is normalized std (``sigma = level * 255``),
    and values ``> 1`` are interpreted directly as pixel-intensity standard deviation.
    For ``mode="salt_pepper"``, ``level`` in ``[0, 1]`` is the fraction of corrupted pixels.
    Acts as an exact identity copy when ``level == 0``.
    """
    arr = as_uint8_image(image)
    if mode not in {"gaussian", "salt_pepper"}:
        raise ValueError(f"Unsupported noise mode {mode!r}; use 'gaussian' or 'salt_pepper'.")
    lvl = float(level)
    if not math.isfinite(lvl) or lvl < 0.0:
        raise ValueError(f"Noise level must be finite and >= 0, got {level!r}.")
    if mode == "salt_pepper" and lvl > 1.0:
        raise ValueError(f"salt_pepper noise level must be in [0, 1], got {level!r}.")
    if lvl == 0.0:
        return arr.copy()

    py_rng, np_rng = _derive_rngs(rng=rng, seed=seed)

    if np is not None and isinstance(arr, np.ndarray) and np_rng is not None:
        if mode == "gaussian":
            sigma = lvl * 255.0 if lvl <= 1.0 else lvl
            noise = np_rng.normal(0.0, sigma, size=arr.shape)
            return np.clip(np.rint(arr.astype(np.float64) + noise), 0, 255).astype(np.uint8)

        height, width = arr.shape[0], arr.shape[1]
        u = np_rng.random((height, width))
        out = arr.copy()
        salt_mask = u < (lvl * 0.5)
        pepper_mask = (u >= (lvl * 0.5)) & (u < lvl)
        out[salt_mask] = 255
        out[pepper_mask] = 0
        return out

    buf, shape = _image_to_buffer(arr)
    out_buf = bytearray(buf)
    if mode == "gaussian":
        sigma = lvl * 255.0 if lvl <= 1.0 else lvl
        for i in range(len(out_buf)):
            out_buf[i] = _clamp_u8(out_buf[i] + py_rng.gauss(0.0, sigma))
        return _image_from_buffer(out_buf, shape)

    height, width = shape[0], shape[1]
    channels = 1 if len(shape) == 2 else 3
    half_lvl = lvl * 0.5
    for px in range(height * width):
        u = py_rng.random()
        if u < half_lvl:
            base = px * channels
            for ch in range(channels):
                out_buf[base + ch] = 255
        elif u < lvl:
            base = px * channels
            for ch in range(channels):
                out_buf[base + ch] = 0
    return _image_from_buffer(out_buf, shape)


def apply_illumination(
    image: ImageArray,
    alpha: float = 1.0,
    beta: float = 0.0,
    gradient: float = 0.0,
    gradient_angle_deg: float = 0.0,
) -> ImageArray:
    """Apply contrast (``alpha``), brightness (``beta``), and optional directional gradient shift.

    Computes ``clip(round(alpha * image + beta + gradient_field), 0, 255)`` as uint8.
    Acts as an exact identity copy when ``alpha == 1.0``, ``beta == 0.0``, and ``gradient == 0.0``.
    """
    arr = as_uint8_image(image)
    a = float(alpha)
    b = float(beta)
    g = float(gradient)
    g_angle = float(gradient_angle_deg)
    if not (math.isfinite(a) and math.isfinite(b) and math.isfinite(g) and math.isfinite(g_angle)):
        raise ValueError(
            "alpha, beta, gradient, and gradient_angle_deg must be finite numbers."
        )
    if a < 0.0:
        raise ValueError(f"alpha (contrast gain) must be >= 0, got {alpha!r}.")
    if a == 1.0 and b == 0.0 and g == 0.0:
        return arr.copy()

    height, width = int(arr.shape[0]), int(arr.shape[1])
    amp = g * 127.5 if abs(g) <= 1.0 else g
    rad = math.radians(g_angle)
    cos_g = math.cos(rad)
    sin_g = math.sin(rad)

    if np is not None and isinstance(arr, np.ndarray):
        out = arr.astype(np.float64) * a + b
        if g != 0.0:
            yn = (
                np.zeros((1, 1), dtype=np.float64)
                if height == 1
                else np.linspace(-1.0, 1.0, height, dtype=np.float64)[:, np.newaxis]
            )
            xn = (
                np.zeros((1, 1), dtype=np.float64)
                if width == 1
                else np.linspace(-1.0, 1.0, width, dtype=np.float64)[np.newaxis, :]
            )
            proj = xn * cos_g + yn * sin_g
            max_abs = float(np.max(np.abs(proj)))
            if max_abs > 1e-12:
                grad_field = (proj / max_abs) * amp
            else:
                grad_field = np.zeros_like(proj)
            if arr.ndim == 3:
                out = out + grad_field[:, :, np.newaxis]
            else:
                out = out + grad_field
        return np.clip(np.rint(out), 0, 255).astype(np.uint8)

    buf, shape = _image_to_buffer(arr)
    channels = 1 if len(shape) == 2 else 3
    out_buf = bytearray(len(buf))
    max_proj = (abs(cos_g) if width > 1 else 0.0) + (abs(sin_g) if height > 1 else 0.0)
    use_grad = g != 0.0 and max_proj > 1e-12

    dst = 0
    for y in range(height):
        yn = 0.0 if height == 1 else (2.0 * y / (height - 1) - 1.0)
        for x in range(width):
            xn = 0.0 if width == 1 else (2.0 * x / (width - 1) - 1.0)
            g_shift = ((xn * cos_g + yn * sin_g) / max_proj) * amp if use_grad else 0.0
            for _ in range(channels):
                out_buf[dst] = _clamp_u8(buf[dst] * a + b + g_shift)
                dst += 1
    return _image_from_buffer(out_buf, shape)


def apply_partial_occlusion(
    image: ImageArray,
    fraction: float,
    rng: Any = None,
    seed: int | None = None,
    fill_value: int | Sequence[int] = 0,
) -> ImageArray:
    """Apply a deterministic rectangular partial occlusion covering ``fraction`` of image area.

    Anchors the occluder so it overlaps active foreground content when present.
    Acts as an exact identity copy when ``fraction == 0``.
    """
    arr = as_uint8_image(image)
    frac = float(fraction)
    if not math.isfinite(frac) or not (0.0 <= frac <= 1.0):
        raise ValueError(f"Occlusion fraction must be in [0, 1], got {fraction!r}.")
    if frac == 0.0:
        return arr.copy()

    height, width = int(arr.shape[0]), int(arr.shape[1])
    is_gray = len(arr.shape) == 2
    fill = _normalize_color(fill_value, grayscale=is_gray)
    py_rng, _ = _derive_rngs(rng=rng, seed=seed)

    side_scale = math.sqrt(frac)
    occ_h = max(1, min(height, int(round(height * side_scale))))
    occ_w = max(1, min(width, int(round(width * side_scale))))

    # Estimate background intensity from border pixels so occlusion reliably overlaps
    # foreground content even when background != fill_value (e.g., synthetic dark-gray bg).
    if np is not None and isinstance(arr, np.ndarray):
        if height == 1 or width == 1:
            border_pixels = arr.reshape(-1) if is_gray else arr.reshape(-1, 3)
        elif is_gray:
            border_pixels = np.concatenate(
                [arr[0, :], arr[-1, :], arr[1:-1, 0], arr[1:-1, -1]]
            )
        else:
            border_pixels = np.concatenate(
                [arr[0, :, :], arr[-1, :, :], arr[1:-1, 0, :], arr[1:-1, -1, :]],
                axis=0,
            )

        arr_i16 = arr.astype(np.int16)
        if is_gray:
            bg_med = int(round(float(np.median(border_pixels))))
            diff = np.abs(arr_i16 - bg_med)
            not_fill = arr != int(fill)
        else:
            bg_med_rgb = np.rint(np.median(border_pixels, axis=0)).astype(np.int16).reshape(
                (1, 1, 3)
            )
            diff = np.max(np.abs(arr_i16 - bg_med_rgb), axis=2)
            fill_rgb = np.array(fill, dtype=np.uint8).reshape((1, 1, 3))
            not_fill = np.any(arr != fill_rgb, axis=2)

        max_diff = int(diff.max())
        if max_diff > 0:
            thresh = max(1, max_diff // 4)
            fg_mask = diff >= thresh
            eff_mask = fg_mask & not_fill
            active_ys, active_xs = np.nonzero(eff_mask if np.any(eff_mask) else fg_mask)
        else:
            active_ys, active_xs = np.nonzero(not_fill)

        if active_ys.size > 0:
            pick = py_rng.randrange(int(active_ys.size))
            anchor_y = int(active_ys[pick])
            anchor_x = int(active_xs[pick])
            y_lo = max(0, anchor_y - occ_h + 1)
            y_hi = min(height - occ_h, anchor_y)
            x_lo = max(0, anchor_x - occ_w + 1)
            x_hi = min(width - occ_w, anchor_x)
            y0 = py_rng.randint(y_lo, y_hi)
            x0 = py_rng.randint(x_lo, x_hi)
        else:
            y0 = py_rng.randint(0, height - occ_h)
            x0 = py_rng.randint(0, width - occ_w)

        out = arr.copy()
        out[y0 : y0 + occ_h, x0 : x0 + occ_w] = fill
        return out

    buf, shape = _image_to_buffer(arr)
    channels = 1 if is_gray else 3
    fill_rgb_t = fill if isinstance(fill, tuple) else (int(fill), int(fill), int(fill))

    def _median_int(vals: list[int]) -> int:
        vals.sort()
        n = len(vals)
        mid = n // 2
        if n % 2 == 1:
            return vals[mid]
        return int(round((vals[mid - 1] + vals[mid]) / 2.0))

    border_coords: list[tuple[int, int]] = []
    for x in range(width):
        border_coords.append((0, x))
        if height > 1:
            border_coords.append((height - 1, x))
    for y in range(1, height - 1):
        border_coords.append((y, 0))
        if width > 1:
            border_coords.append((y, width - 1))

    if is_gray:
        bg_med_val = _median_int([buf[y * width + x] for y, x in border_coords])
        diffs = [abs(v - bg_med_val) for v in buf]
    else:
        bg_med_c = tuple(
            _median_int([buf[(y * width + x) * 3 + ch] for y, x in border_coords])
            for ch in range(3)
        )
        diffs = [
            max(
                abs(buf[i] - bg_med_c[0]),
                abs(buf[i + 1] - bg_med_c[1]),
                abs(buf[i + 2] - bg_med_c[2]),
            )
            for i in range(0, len(buf), 3)
        ]

    max_diff = max(diffs) if diffs else 0
    fg_coords: list[tuple[int, int]] = []
    fg_not_fill_coords: list[tuple[int, int]] = []
    if max_diff > 0:
        thresh = max(1, max_diff // 4)
        for idx, d in enumerate(diffs):
            if d >= thresh:
                y, x = divmod(idx, width)
                fg_coords.append((y, x))
                base = idx * channels
                differs_fill = (
                    buf[base] != int(fill)
                    if is_gray
                    else (
                        buf[base] != fill_rgb_t[0]
                        or buf[base + 1] != fill_rgb_t[1]
                        or buf[base + 2] != fill_rgb_t[2]
                    )
                )
                if differs_fill:
                    fg_not_fill_coords.append((y, x))
    else:
        for idx in range(height * width):
            base = idx * channels
            differs_fill = (
                buf[base] != int(fill)
                if is_gray
                else (
                    buf[base] != fill_rgb_t[0]
                    or buf[base + 1] != fill_rgb_t[1]
                    or buf[base + 2] != fill_rgb_t[2]
                )
            )
            if differs_fill:
                fg_not_fill_coords.append(divmod(idx, width))

    candidates = fg_not_fill_coords if fg_not_fill_coords else fg_coords
    if candidates:
        anchor_y, anchor_x = candidates[py_rng.randrange(len(candidates))]
        y_lo = max(0, anchor_y - occ_h + 1)
        y_hi = min(height - occ_h, anchor_y)
        x_lo = max(0, anchor_x - occ_w + 1)
        x_hi = min(width - occ_w, anchor_x)
        y0 = py_rng.randint(y_lo, y_hi)
        x0 = py_rng.randint(x_lo, x_hi)
    else:
        y0 = py_rng.randint(0, height - occ_h)
        x0 = py_rng.randint(0, width - occ_w)

    out_buf = bytearray(buf)
    for y in range(y0, y0 + occ_h):
        for x in range(x0, x0 + occ_w):
            idx = (y * width + x) * channels
            if is_gray:
                out_buf[idx] = int(fill)
            else:
                out_buf[idx] = fill_rgb_t[0]
                out_buf[idx + 1] = fill_rgb_t[1]
                out_buf[idx + 2] = fill_rgb_t[2]
    return _image_from_buffer(out_buf, shape)


def _motion_blur_taps(kernel_size: int, angle_deg: float) -> list[tuple[int, int, float]]:
    """Build normalized sparse (dy, dx, weight) taps for a linear motion-blur PSF."""
    rad = math.radians(float(angle_deg))
    cos_a = math.cos(rad)
    sin_a = math.sin(rad)
    half = (kernel_size - 1) / 2.0
    weights: dict[tuple[int, int], float] = {}
    n_samples = max(kernel_size * 4, 8)
    for i in range(n_samples):
        t = -half + (kernel_size - 1) * (i / (n_samples - 1))
        fx = t * cos_a
        fy = t * sin_a
        x0 = math.floor(fx)
        y0 = math.floor(fy)
        wx = fx - x0
        wy = fy - y0
        for dy, wy_t in ((y0, 1.0 - wy), (y0 + 1, wy)):
            for dx, wx_t in ((x0, 1.0 - wx), (x0 + 1, wx)):
                w = wx_t * wy_t
                if w > 0.0:
                    weights[(dy, dx)] = weights.get((dy, dx), 0.0) + w
    total = sum(weights.values())
    return [(dy, dx, w / total) for (dy, dx), w in sorted(weights.items())]


def apply_motion_blur(
    image: ImageArray,
    kernel_size: int,
    angle_deg: float = 0.0,
) -> ImageArray:
    """Apply directional linear motion blur of length ``kernel_size`` along ``angle_deg``.

    Acts as an exact identity copy when ``kernel_size <= 1``.
    """
    arr = as_uint8_image(image)
    if not isinstance(kernel_size, int) or isinstance(kernel_size, bool):
        raise ValueError(f"kernel_size must be an integer, got {kernel_size!r}.")
    if kernel_size < 0:
        raise ValueError(f"kernel_size must be >= 0, got {kernel_size}.")
    if not math.isfinite(float(angle_deg)):
        raise ValueError(f"angle_deg must be finite, got {angle_deg!r}.")
    if kernel_size <= 1:
        return arr.copy()

    taps = _motion_blur_taps(kernel_size, angle_deg)
    height, width = int(arr.shape[0]), int(arr.shape[1])

    if np is not None and isinstance(arr, np.ndarray):
        src_f = arr.astype(np.float64)
        acc = np.zeros_like(src_f)
        ys = np.arange(height, dtype=np.int64)
        xs = np.arange(width, dtype=np.int64)
        for dy, dx, weight in taps:
            sy = np.clip(ys + dy, 0, height - 1)
            sx = np.clip(xs + dx, 0, width - 1)
            if arr.ndim == 2:
                acc += weight * src_f[sy[:, None], sx[None, :]]
            else:
                acc += weight * src_f[sy[:, None], sx[None, :], :]
        return np.clip(np.rint(acc), 0, 255).astype(np.uint8)

    buf, shape = _image_to_buffer(arr)
    channels = 1 if len(shape) == 2 else 3
    out_buf = bytearray(len(buf))
    for y in range(height):
        for x in range(width):
            dst = (y * width + x) * channels
            for ch in range(channels):
                acc_val = 0.0
                for dy, dx, weight in taps:
                    sy = min(max(y + dy, 0), height - 1)
                    sx = min(max(x + dx, 0), width - 1)
                    acc_val += weight * buf[(sy * width + sx) * channels + ch]
                out_buf[dst + ch] = _clamp_u8(acc_val)
    return _image_from_buffer(out_buf, shape)


def _illumination_params_from_severity(
    severity: float,
    beta_scale: float = -40.0,
    gradient_scale: float = 0.4,
    gradient_angle_deg: float = 0.0,
) -> dict[str, float]:
    """Map a non-negative illumination severity level to (alpha, beta, gradient) parameters."""
    sev = float(severity)
    if not math.isfinite(sev) or sev < 0.0:
        raise ValueError(f"illumination severity must be finite and >= 0, got {severity!r}.")
    alpha = 1.0 if sev == 0.0 else max(0.1, 1.0 - 0.5 * sev)
    beta = 0.0 if sev == 0.0 else float(beta_scale) * sev
    gradient = 0.0 if sev == 0.0 else float(gradient_scale) * sev
    return {
        "alpha": alpha,
        "beta": beta,
        "gradient": gradient,
        "gradient_angle_deg": float(gradient_angle_deg),
    }


def apply_perturbation(image: ImageArray, config: PerturbationConfig) -> ImageArray:
    """Apply a PerturbationConfig specification to a uint8 image."""
    ptype = config.perturbation_type
    params = config.params
    if ptype == "none":
        return as_uint8_image(image).copy()
    if ptype == "rotation":
        angle = float(params.get("angle_deg", config.severity))
        return apply_rotation(image, angle_deg=angle, border_value=params.get("border_value"))
    if ptype == "noise":
        level = float(params.get("level", config.severity))
        mode = str(params.get("mode", "gaussian"))
        return apply_noise(image, level=level, mode=mode, seed=config.seed)
    if ptype == "illumination":
        if not any(k in params for k in ("alpha", "beta", "gradient")):
            defaults = _illumination_params_from_severity(
                float(config.severity),
                beta_scale=float(params.get("beta_scale", -40.0)),
                gradient_scale=float(params.get("gradient_scale", 0.4)),
                gradient_angle_deg=float(params.get("gradient_angle_deg", 0.0)),
            )
            return apply_illumination(
                image,
                alpha=defaults["alpha"],
                beta=defaults["beta"],
                gradient=defaults["gradient"],
                gradient_angle_deg=defaults["gradient_angle_deg"],
            )
        return apply_illumination(
            image,
            alpha=float(params.get("alpha", 1.0)),
            beta=float(params.get("beta", 0.0)),
            gradient=float(params.get("gradient", 0.0)),
            gradient_angle_deg=float(params.get("gradient_angle_deg", 0.0)),
        )
    if ptype == "partial_occlusion":
        fraction = float(params.get("fraction", config.severity))
        return apply_partial_occlusion(
            image,
            fraction=fraction,
            seed=config.seed,
            fill_value=params.get("fill_value", 0),
        )
    if ptype == "motion_blur":
        ksize = int(params.get("kernel_size", config.severity))
        angle = float(params.get("angle_deg", 0.0))
        return apply_motion_blur(image, kernel_size=ksize, angle_deg=angle)
    raise ValueError(
        f"Unsupported perturbation_type {ptype!r}; expected 'none' or one of {PERTURBATION_TYPES}."
    )


def build_perturbation_sweep(
    samples: Sequence[DatasetSample],
    perturbation: str,
    levels: Sequence[float | int] | None = None,
    seed: int = DEFAULT_SEED,
    **kwargs: Any,
) -> dict[float | int, list[DatasetSample]]:
    """Generate a deterministic severity sweep matching ``metrics.evaluate_robustness_curve``.

    Returns a mapping ``{severity_level: [perturbed DatasetSample, ...]}`` so all
    algorithms (M1-M4) evaluate on identical perturbed samples per severity level.
    """
    if not samples:
        raise ValueError("samples must not be empty.")
    if perturbation not in PERTURBATION_TYPES:
        raise ValueError(
            f"Unsupported perturbation {perturbation!r}; expected one of {PERTURBATION_TYPES}."
        )
    sweep_levels = list(DEFAULT_PERTURBATION_LEVELS[perturbation] if levels is None else levels)
    if not sweep_levels:
        raise ValueError("levels must not be empty.")

    sweep: dict[float | int, list[DatasetSample]] = {}
    for lvl_idx, level in enumerate(sweep_levels):
        perturbed_samples: list[DatasetSample] = []
        for sample_idx, sample in enumerate(samples):
            item_seed = int(seed) + lvl_idx * 100_003 + sample_idx
            if perturbation == "rotation":
                cfg = PerturbationConfig(
                    perturbation_type="rotation",
                    severity=float(level),
                    params={
                        "angle_deg": float(level),
                        "border_value": kwargs.get("border_value"),
                    },
                    seed=item_seed,
                )
            elif perturbation == "noise":
                cfg = PerturbationConfig(
                    perturbation_type="noise",
                    severity=float(level),
                    params={
                        "level": float(level),
                        "mode": str(kwargs.get("mode", "gaussian")),
                    },
                    seed=item_seed,
                )
            elif perturbation == "illumination":
                sev = float(level)
                illum_params = _illumination_params_from_severity(
                    sev,
                    beta_scale=float(kwargs.get("beta_scale", -40.0)),
                    gradient_scale=float(kwargs.get("gradient_scale", 0.4)),
                    gradient_angle_deg=float(kwargs.get("gradient_angle_deg", 0.0)),
                )
                cfg = PerturbationConfig(
                    perturbation_type="illumination",
                    severity=sev,
                    params=illum_params,
                    seed=item_seed,
                )
            elif perturbation == "partial_occlusion":
                cfg = PerturbationConfig(
                    perturbation_type="partial_occlusion",
                    severity=float(level),
                    params={
                        "fraction": float(level),
                        "fill_value": kwargs.get("fill_value", 0),
                    },
                    seed=item_seed,
                )
            else:  # motion_blur
                cfg = PerturbationConfig(
                    perturbation_type="motion_blur",
                    severity=int(level),
                    params={
                        "kernel_size": int(level),
                        "angle_deg": float(kwargs.get("angle_deg", 0.0)),
                    },
                    seed=item_seed,
                )

            perturbed_img = apply_perturbation(sample.image, cfg)
            perturbed_samples.append(
                DatasetSample(
                    sample_id=sample.sample_id,
                    image=perturbed_img,
                    label=sample.label,
                    class_name=sample.class_name,
                    dataset_name=sample.dataset_name,
                    resolution=sample.resolution,
                    perturbation=cfg,
                    source_path=sample.source_path,
                    metadata=dict(sample.metadata),
                )
            )
        sweep[level] = perturbed_samples
    return sweep


def build_resolution_sweep(
    resolutions: Sequence[tuple[int, int]] = DEFAULT_RESOLUTIONS,
    samples: Sequence[DatasetSample] | None = None,
    samples_per_class: int = 10,
    classes: Sequence[str] = GEOMETRIC_SHAPE_CLASSES,
    grayscale: bool = False,
    seed: int = DEFAULT_SEED,
) -> dict[tuple[int, int], list[DatasetSample]]:
    """Build matched sample sets across ``(height, width)`` resolutions for scalability curves.

    If ``samples`` is provided, each sample is resized cleanly to every requested resolution.
    Otherwise, crisp synthetic shapes are generated natively at each resolution using ``seed``.
    """
    res_list = [validate_resolution(res) for res in resolutions]
    if not res_list:
        raise ValueError("resolutions must not be empty.")

    sweep: dict[tuple[int, int], list[DatasetSample]] = {}
    if samples is not None:
        if not samples:
            raise ValueError("samples must not be empty when explicitly provided.")
        for res in res_list:
            sweep[res] = [
                DatasetSample(
                    sample_id=s.sample_id,
                    image=resize_image(s.image, res),
                    label=s.label,
                    class_name=s.class_name,
                    dataset_name=s.dataset_name,
                    resolution=res,
                    perturbation=s.perturbation,
                    source_path=s.source_path,
                    metadata=dict(s.metadata),
                )
                for s in samples
            ]
        return sweep

    for res in res_list:
        sweep[res] = generate_synthetic_dataset(
            samples_per_class=samples_per_class,
            classes=classes,
            resolution=res,
            grayscale=grayscale,
            seed=seed,
        )
    return sweep


def build_arg_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for dataset verification and manifest export."""
    parser = argparse.ArgumentParser(
        description=(
            "Generate deterministic Phase 1 synthetic benchmark splits or verify local "
            "Mendeley / MPEG-7 dataset folders."
        )
    )
    parser.add_argument(
        "--dataset",
        choices=("synthetic", "mendeley", "mpeg7"),
        default="synthetic",
        help="Dataset to generate or inspect (default: synthetic).",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Override local directory for mendeley or mpeg7 datasets.",
    )
    parser.add_argument(
        "--samples-per-class",
        type=int,
        default=20,
        help="Samples per class for synthetic generation (default: 20).",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=128,
        help="Target image height (default: 128).",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=128,
        help="Target image width (default: 128).",
    )
    parser.add_argument("--grayscale", action="store_true", help="Use grayscale (H, W) images.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Deterministic RNG seed.")
    parser.add_argument("--train-ratio", type=float, default=0.70, help="Train split ratio.")
    parser.add_argument("--val-ratio", type=float, default=0.15, help="Validation split ratio.")
    parser.add_argument("--test-ratio", type=float, default=0.15, help="Test split ratio.")
    parser.add_argument(
        "--save-manifest",
        type=Path,
        default=None,
        help="Optional output path to save a JSON split manifest.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint to generate synthetic splits or verify local dataset directories."""
    args = build_arg_parser().parse_args(argv)
    resolution = (args.height, args.width)

    if args.dataset == "synthetic":
        samples = generate_synthetic_dataset(
            samples_per_class=args.samples_per_class,
            resolution=resolution,
            grayscale=args.grayscale,
            seed=args.seed,
        )
        split = stratified_split(
            samples,
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
            test_ratio=args.test_ratio,
            seed=args.seed,
            dataset_name="synthetic",
        )
    elif args.dataset == "mendeley":
        data_dir = args.data_dir if args.data_dir is not None else DEFAULT_MENDELEY_DIR
        split = load_mendeley_shapes(
            data_dir=data_dir,
            resolution=resolution,
            grayscale=args.grayscale,
            split=True,
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
            test_ratio=args.test_ratio,
            seed=args.seed,
        )
    else:
        data_dir = args.data_dir if args.data_dir is not None else DEFAULT_MPEG7_DIR
        split = load_mpeg7_shapes(
            data_dir=data_dir,
            resolution=resolution,
            grayscale=True,
            split=True,
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
            test_ratio=args.test_ratio,
            seed=args.seed,
        )

    manifest_path: str | None = None
    if args.save_manifest is not None:
        saved = save_split_manifest(split, output_path=args.save_manifest)
        manifest_path = str(saved)

    summary = {
        "dataset_name": split.dataset_name,
        "seed": split.seed,
        "num_classes": len(split.class_names),
        "class_names": list(split.class_names),
        "resolution": list(resolution),
        "split_sizes": split.split_sizes,
        "manifest_path": manifest_path,
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
