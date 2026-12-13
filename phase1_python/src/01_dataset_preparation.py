"""Dataset loaders, deterministic splitting, and synthetic perturbations for Phase 1.

Provides a unified sample/split schema, local loaders for Mendeley 2D Geometric Shapes
and MPEG-7 CE-Shape-1, a deterministic 9-class synthetic shape generator, composable
stress perturbations, and sweep builders compatible with ``metrics.py``.
"""

from __future__ import annotations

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


def load_image(path: Path | str, grayscale: bool = False) -> ImageArray:
    """Load an image file into a uint8 grayscale ``(H, W)`` or RGB ``(H, W, 3)`` array."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Image file not found: {file_path}")

    suffix = file_path.suffix.lower()
    if suffix == ".gif" and PILImage is not None:
        with PILImage.open(file_path) as pil_img:
            converted = pil_img.convert("L" if grayscale else "RGB")
            return as_uint8_image(np.asarray(converted) if np is not None else converted)

    if cv2 is not None and np is not None:
        flag = cv2.IMREAD_GRAYSCALE if grayscale else cv2.IMREAD_COLOR
        img = cv2.imread(str(file_path), flag)
        if img is not None:
            if not grayscale and img.ndim == 3:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            return as_uint8_image(img)

    if PILImage is not None:
        with PILImage.open(file_path) as pil_img:
            converted = pil_img.convert("L" if grayscale else "RGB")
            if np is not None:
                return as_uint8_image(np.asarray(converted, dtype=np.uint8))
            width, height = converted.size
            shape = (height, width) if grayscale else (height, width, 3)
            return _image_from_buffer(converted.tobytes(), shape)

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


def _unwrap_single_wrapper_dir(root: Path) -> Path:
    """Descend through a single non-class wrapper directory (e.g., ``output/``) if present."""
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
            # Unwrap if the single child either contains multiple class subdirs or flat images
            if len(child_subdirs) > 1 or child_images:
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
