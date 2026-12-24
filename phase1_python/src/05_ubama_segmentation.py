"""Uncertainty-aware bounded segmentation for UBAMA (Phase 1).

Implements deterministic pixel membership interval construction ``[B^-, B^+]``
conforming to ``docs/UBAMA_MATH.md`` (Section 1, Section 2.2 mass-degeneracy
guard, and Section 4.1 monotonic refinement clamping) with optional NumPy
acceleration and exact pure-stdlib parity.

Coordinate convention:
    * 2D arrays use row-major ``(H, W)`` indexing ``array[y, x]`` where ``y`` is
      the vertical row index (``0 <= y < height``) and ``x`` is the horizontal
      column index (``0 <= x < width``).
    * Coordinates in ``BoundedMask.uncertain_pixels`` and ``refine_pixels`` use
      ``(x, y)`` tuples ordered deterministically in row-major order
      (increasing ``y * width + x``).
"""

from __future__ import annotations

import array
import math
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol, runtime_checkable

try:
    import numpy as np
except ImportError:  # pragma: no cover - stdlib fallback for minimal CI environments
    np = None  # type: ignore[assignment]

EPSILON_M00: float = 1e-12

BT601_R: float = 0.299
BT601_G: float = 0.587
BT601_B: float = 0.114

_CONST_EPS: float = 1e-12
_REFINE_SNAP_EPS: float = 1e-12
_INV_SQRT2: float = 1.0 / math.sqrt(2.0)

_INTEGER_DTYPE_NAMES: frozenset[str] = frozenset(
    {
        "uint8",
        "uint16",
        "uint32",
        "uint64",
        "int8",
        "int16",
        "int32",
        "int64",
        "int",
        "ubyte",
        "byte",
        "short",
        "ushort",
        "uint",
        "long",
        "ulong",
        "longlong",
        "ulonglong",
    }
)
_BOOL_DTYPE_NAMES: frozenset[str] = frozenset({"bool", "bool_"})

SUPPORTED_MODES: tuple[str, ...] = ("binary", "continuous")
SUPPORTED_NOISE_FILTERS: tuple[str, ...] = ("none", "median_3x3", "box_3x3")
SUPPORTED_SEGMENTATION_MODES: tuple[str, ...] = ("grayscale", "color_distance")

MaskMode = Literal["binary", "continuous"]
NoiseFilter = Literal["none", "median_3x3", "box_3x3"]
SegmentationMode = Literal["grayscale", "color_distance"]
Array2D = Any


@runtime_checkable
class OpCounterLike(Protocol):
    """Lightweight protocol compatible with ``phase1_python/src/metrics.py`` OpCounter."""

    def add_flops(self, count: int = 1) -> None: ...

    def add_int_ops(self, count: int = 1) -> None: ...

    def add_comparisons(self, count: int = 1) -> None: ...

    def add_memory_reads(self, count: int = 1) -> None: ...

    def add_memory_writes(self, count: int = 1) -> None: ...


def _record_ops(
    op_counter: OpCounterLike | None,
    *,
    flops: int = 0,
    int_ops: int = 0,
    comparisons: int = 0,
    memory_reads: int = 0,
    memory_writes: int = 0,
) -> None:
    """Record executed primitive operations into an optional OpCounter hook."""
    if op_counter is None:
        return
    if flops:
        op_counter.add_flops(flops)
    if int_ops:
        op_counter.add_int_ops(int_ops)
    if comparisons:
        op_counter.add_comparisons(comparisons)
    if memory_reads:
        op_counter.add_memory_reads(memory_reads)
    if memory_writes:
        op_counter.add_memory_writes(memory_writes)


class Float2DArray:
    """Lightweight stdlib row-major float64 2D array with ndarray-compatible API.

    Backed by a compact ``array.array('d')`` buffer (8 bytes per pixel) so
    downstream modules and pure-stdlib CI runs can index uniformly with either
    ``arr[y, x]`` or ``arr[y][x]`` and inspect ``shape``, ``ndim``, ``dtype``,
    ``size``, ``tolist()``, and ``copy()``.
    """

    dtype: str = "float64"

    def __init__(self, data: array.array | Sequence[float], shape: tuple[int, int]) -> None:
        if len(shape) != 2:
            raise ValueError(f"Float2DArray requires a 2D (H, W) shape, got {shape}.")
        height, width = int(shape[0]), int(shape[1])
        if height <= 0 or width <= 0:
            raise ValueError(f"Float2DArray dimensions must be positive, got {(height, width)}.")
        buf = array.array("d", data)
        if len(buf) != height * width:
            raise ValueError(
                f"Buffer length {len(buf)} does not match shape {(height, width)} "
                f"({height * width})."
            )
        self._data: array.array = buf
        self.shape: tuple[int, int] = (height, width)

    @property
    def ndim(self) -> int:
        return 2

    @property
    def size(self) -> int:
        return len(self._data)

    def copy(self) -> Float2DArray:
        return Float2DArray(array.array("d", self._data), self.shape)

    def tolist(self) -> list[list[float]]:
        h, w = self.shape
        return [list(self._data[r * w : (r + 1) * w]) for r in range(h)]

    def __len__(self) -> int:
        return self.shape[0]

    def __iter__(self) -> Iterator[list[float]]:
        h, w = self.shape
        for r in range(h):
            yield list(self._data[r * w : (r + 1) * w])

    def __getitem__(self, key: Any) -> Any:
        h, w = self.shape
        if isinstance(key, tuple) and len(key) == 2:
            r, c = key
            if (
                isinstance(r, int)
                and not isinstance(r, bool)
                and isinstance(c, int)
                and not isinstance(c, bool)
            ):
                r_idx = r + h if r < 0 else r
                c_idx = c + w if c < 0 else c
                if 0 <= r_idx < h and 0 <= c_idx < w:
                    return self._data[r_idx * w + c_idx]
                raise IndexError(f"Index {(r, c)} out of bounds for shape {self.shape}.")
        if isinstance(key, int) and not isinstance(key, bool):
            r_idx = key + h if key < 0 else key
            if 0 <= r_idx < h:
                return list(self._data[r_idx * w : (r_idx + 1) * w])
            raise IndexError(f"Row index {key} out of bounds for shape {self.shape}.")
        raise IndexError(f"Unsupported index {key!r} for Float2DArray with shape {self.shape}.")

    def __array__(self, dtype: Any = None, copy: bool | None = None) -> Any:
        if np is None:  # pragma: no cover
            raise RuntimeError("NumPy is not installed.")
        arr = np.frombuffer(self._data, dtype=np.float64).reshape(self.shape)
        if copy is True or (copy is None and dtype is None):
            arr = arr.copy()
        if dtype is not None:
            arr = arr.astype(dtype, copy=bool(copy))
        return arr

    def __eq__(self, other: object) -> bool:
        if isinstance(other, Float2DArray):
            return self.shape == other.shape and self._data == other._data
        return NotImplemented

    def __repr__(self) -> str:
        return f"Float2DArray(shape={self.shape}, dtype='float64')"


class _FloatRGBArray:
    """Internal compact row-major float64 (H, W, 3) container for stdlib RGB processing."""

    def __init__(self, data: array.array, shape: tuple[int, int, int]) -> None:
        self._data = data
        self.shape = shape


@dataclass(frozen=True)
class SegmentationConfig:
    """Configuration for deterministic UBAMA bounded segmentation."""

    band_half_width: float = 0.05
    mode: MaskMode = "binary"
    threshold: float | None = None
    auto_polarity: bool = True
    invert: bool = False
    noise_filter: NoiseFilter = "none"
    segmentation_mode: SegmentationMode = "grayscale"
    gradient_weight: float = 0.0
    contrast_weight: float = 0.0
    epsilon_m00: float = EPSILON_M00
    otsu_bins: int = 256
    refinement_window: int = 3
    refinement_shrink_factor: float = 0.5

    def __post_init__(self) -> None:
        if not math.isfinite(float(self.band_half_width)) or self.band_half_width < 0.0:
            raise ValueError(
                f"band_half_width must be finite and >= 0, got {self.band_half_width!r}."
            )
        if self.mode not in SUPPORTED_MODES:
            raise ValueError(f"Unsupported mode {self.mode!r}; expected one of {SUPPORTED_MODES}.")
        if self.threshold is not None:
            tau = float(self.threshold)
            if not math.isfinite(tau) or not (0.0 <= tau <= 1.0):
                raise ValueError(f"threshold must be finite in [0, 1], got {self.threshold!r}.")
        if not isinstance(self.auto_polarity, bool):
            raise ValueError(f"auto_polarity must be a bool, got {self.auto_polarity!r}.")
        if not isinstance(self.invert, bool):
            raise ValueError(f"invert must be a bool, got {self.invert!r}.")
        if self.noise_filter not in SUPPORTED_NOISE_FILTERS:
            raise ValueError(
                f"Unsupported noise_filter {self.noise_filter!r}; "
                f"expected one of {SUPPORTED_NOISE_FILTERS}."
            )
        if self.segmentation_mode not in SUPPORTED_SEGMENTATION_MODES:
            raise ValueError(
                f"Unsupported segmentation_mode {self.segmentation_mode!r}; "
                f"expected one of {SUPPORTED_SEGMENTATION_MODES}."
            )
        if not math.isfinite(float(self.gradient_weight)) or self.gradient_weight < 0.0:
            raise ValueError(
                f"gradient_weight must be finite and >= 0, got {self.gradient_weight!r}."
            )
        if not math.isfinite(float(self.contrast_weight)) or self.contrast_weight < 0.0:
            raise ValueError(
                f"contrast_weight must be finite and >= 0, got {self.contrast_weight!r}."
            )
        if not math.isfinite(float(self.epsilon_m00)) or self.epsilon_m00 < 0.0:
            raise ValueError(f"epsilon_m00 must be finite and >= 0, got {self.epsilon_m00!r}.")
        if (
            not isinstance(self.otsu_bins, int)
            or isinstance(self.otsu_bins, bool)
            or self.otsu_bins < 2
        ):
            raise ValueError(f"otsu_bins must be an integer >= 2, got {self.otsu_bins!r}.")
        if (
            not isinstance(self.refinement_window, int)
            or isinstance(self.refinement_window, bool)
            or self.refinement_window < 3
            or self.refinement_window % 2 == 0
        ):
            raise ValueError(
                f"refinement_window must be an odd integer >= 3, got {self.refinement_window!r}."
            )
        if not math.isfinite(float(self.refinement_shrink_factor)) or not (
            0.0 <= self.refinement_shrink_factor < 1.0
        ):
            raise ValueError(
                "refinement_shrink_factor must be finite in [0, 1), "
                f"got {self.refinement_shrink_factor!r}."
            )


@dataclass(frozen=True)
class BoundedMask:
    """Bounded pixel foreground membership representation ``[B^-, B^+]``.

    Attributes:
        b_minus: Lower membership bound ``B^-(y, x)`` in ``[0, 1]``, shape ``(H, W)``.
        b_plus: Upper membership bound ``B^+(y, x)`` in ``[0, 1]``, shape ``(H, W)``.
        uncertain_pixels: Tuple of ``(x, y)`` coordinates with ``B^-(x, y) < B^+(x, y)``
            ordered deterministically in row-major order (increasing ``y * W + x``).
        threshold: Nominal foreground threshold ``tau`` in polarity-normalized ``[0, 1]``.
        band_half_width: Base uncertainty half-width ``Delta >= 0``.
        height: Frame height ``H > 0``.
        width: Frame width ``W > 0``.
        mode: ``"binary"`` (Three-Valued Logic ``{0, 1}``) or ``"continuous"`` (``[0, 1]``).
        m00_lower: Lower raw mass bound ``M_00^- = sum(B^-)``.
        m00_upper: Upper raw mass bound ``M_00^+ = sum(B^+)``.
        is_degenerate: True iff ``m00_lower <= epsilon_m00`` (Section 2.2 guard).
        score_map: Optional polarity-normalized foreground score field ``s(y, x)`` in ``[0, 1]``
            retained for ``O(|coords|)`` local refinement in ``refine_pixels``.
        polarity_inverted: True if grayscale intensities were inverted (dark foreground).
        segmentation_mode: ``"grayscale"`` or ``"color_distance"``.
        epsilon_m00: Mass degeneracy threshold ``epsilon_00`` (default ``1e-12``).
    """

    b_minus: Array2D
    b_plus: Array2D
    uncertain_pixels: tuple[tuple[int, int], ...]
    threshold: float
    band_half_width: float
    height: int
    width: int
    mode: MaskMode
    m00_lower: float
    m00_upper: float
    is_degenerate: bool
    score_map: Array2D | None = None
    polarity_inverted: bool = False
    segmentation_mode: SegmentationMode = "grayscale"
    epsilon_m00: float = EPSILON_M00

    def __post_init__(self) -> None:
        if self.height <= 0 or self.width <= 0:
            raise ValueError(
                f"BoundedMask dimensions must be positive, got {(self.height, self.width)}."
            )
        if self.mode not in SUPPORTED_MODES:
            raise ValueError(f"Unsupported mode {self.mode!r}; expected one of {SUPPORTED_MODES}.")
        if not math.isfinite(self.band_half_width) or self.band_half_width < 0.0:
            raise ValueError(
                f"band_half_width must be finite and >= 0, got {self.band_half_width!r}."
            )
        if not math.isfinite(self.threshold):
            raise ValueError(f"threshold must be finite, got {self.threshold!r}.")
        if not (math.isfinite(self.m00_lower) and math.isfinite(self.m00_upper)):
            raise ValueError("m00_lower and m00_upper must be finite.")
        if self.m00_lower < -1e-12 or self.m00_upper < self.m00_lower - 1e-12:
            raise ValueError(
                f"Invalid mass bounds: m00_lower={self.m00_lower}, m00_upper={self.m00_upper}."
            )

    @property
    def shape(self) -> tuple[int, int]:
        """Return ``(height, width)``."""
        return (self.height, self.width)

    @property
    def n_uncertain(self) -> int:
        """Number of uncertain pixels ``|U|``."""
        return len(self.uncertain_pixels)

    @property
    def uncertain_fraction(self) -> float:
        """Fraction of image pixels in ``U``."""
        return len(self.uncertain_pixels) / (self.height * self.width)

    @property
    def total_uncertainty_width(self) -> float:
        """Total pixel membership uncertainty ``M_00^+ - M_00^-``."""
        return max(0.0, self.m00_upper - self.m00_lower)

    def to_summary_dict(self) -> dict[str, Any]:
        """Serialize scalar segmentation summary metadata to JSON-compatible primitives."""
        return {
            "height": self.height,
            "width": self.width,
            "mode": self.mode,
            "segmentation_mode": self.segmentation_mode,
            "threshold": self.threshold,
            "band_half_width": self.band_half_width,
            "polarity_inverted": self.polarity_inverted,
            "n_uncertain": self.n_uncertain,
            "uncertain_fraction": self.uncertain_fraction,
            "m00_lower": self.m00_lower,
            "m00_upper": self.m00_upper,
            "total_uncertainty_width": self.total_uncertainty_width,
            "is_degenerate": self.is_degenerate,
            "epsilon_m00": self.epsilon_m00,
        }


# ---------------------------------------------------------------------------
# Internal helpers: deterministic sorting, median-of-9, array conversion
# ---------------------------------------------------------------------------


def _clamp01(value: float) -> float:
    if value <= 0.0:
        return 0.0
    if value >= 1.0:
        return 1.0
    return value


def _median9(
    a0: float,
    a1: float,
    a2: float,
    a3: float,
    a4: float,
    a5: float,
    a6: float,
    a7: float,
    a8: float,
) -> float:
    """Compute exact median of 9 scalars using Paeth's 19-comparison network."""
    if a1 > a2:
        a1, a2 = a2, a1
    if a4 > a5:
        a4, a5 = a5, a4
    if a7 > a8:
        a7, a8 = a8, a7
    if a0 > a1:
        a0, a1 = a1, a0
    if a3 > a4:
        a3, a4 = a4, a3
    if a6 > a7:
        a6, a7 = a7, a6
    if a1 > a2:
        a1, a2 = a2, a1
    if a4 > a5:
        a4, a5 = a5, a4
    if a7 > a8:
        a7, a8 = a8, a7
    if a0 > a3:
        a0, a3 = a3, a0
    if a5 > a8:
        a5, a8 = a8, a5
    if a4 > a7:
        a4, a7 = a7, a4
    if a3 > a6:
        a3, a6 = a6, a3
    if a1 > a4:
        a1, a4 = a4, a1
    if a2 > a5:
        a2, a5 = a5, a2
    if a4 > a7:
        a4, a7 = a7, a4
    if a4 > a2:
        a4, a2 = a2, a4
    if a6 > a4:
        a6, a4 = a4, a6
    if a4 > a2:
        a4, a2 = a2, a4
    return a4


def _mergesort_with_count(values: list[float]) -> tuple[list[float], int]:
    """Deterministically sort ``values`` via bottom-up mergesort and count comparisons."""
    n = len(values)
    if n <= 1:
        return list(values), 0

    src = list(values)
    dst = [0.0] * n
    comparisons = 0
    width = 1
    while width < n:
        for left in range(0, n, 2 * width):
            mid = min(left + width, n)
            right = min(left + 2 * width, n)
            i = left
            j = mid
            k = left
            while i < mid and j < right:
                comparisons += 1
                if src[i] <= src[j]:
                    dst[k] = src[i]
                    i += 1
                else:
                    dst[k] = src[j]
                    j += 1
                k += 1
            while i < mid:
                dst[k] = src[i]
                i += 1
                k += 1
            while j < right:
                dst[k] = src[j]
                j += 1
                k += 1
        src, dst = dst, src
        width *= 2
    return src, comparisons


def _median_with_ops(values: list[float], op_counter: OpCounterLike | None) -> float:
    """Compute exact median of a non-empty list and record actual comparisons/flops."""
    n = len(values)
    if n == 0:
        raise ValueError("Cannot compute median of an empty sequence.")
    if n == 1:
        return values[0]
    if n == 9:
        med = _median9(
            values[0],
            values[1],
            values[2],
            values[3],
            values[4],
            values[5],
            values[6],
            values[7],
            values[8],
        )
        _record_ops(op_counter, comparisons=19)
        return med
    ordered, comps = _mergesort_with_count(values)
    mid = n // 2
    if n % 2 == 1:
        _record_ops(op_counter, comparisons=comps)
        return ordered[mid]
    _record_ops(op_counter, flops=2, comparisons=comps)
    return (ordered[mid - 1] + ordered[mid]) * 0.5


def _is_sequence_container(obj: Any) -> bool:
    return isinstance(obj, Sequence) and not isinstance(obj, (str, bytes, bytearray))


def _dtype_kind_hint(image: Any) -> str | None:
    """Inspect array-like ``dtype`` attribute before any list conversion."""
    raw_dtype = getattr(image, "dtype", None)
    if raw_dtype is None:
        return None
    if np is not None and isinstance(raw_dtype, np.dtype):
        if np.issubdtype(raw_dtype, np.integer):
            return "int"
        if np.issubdtype(raw_dtype, np.bool_):
            return "bool"
        if np.issubdtype(raw_dtype, np.floating):
            return "float"
        return "other"
    dtype_str = str(raw_dtype).strip().lower()
    if dtype_str in _INTEGER_DTYPE_NAMES:
        return "int"
    if dtype_str in _BOOL_DTYPE_NAMES:
        return "bool"
    if dtype_str.startswith("float"):
        return "float"
    return "other"


def _validate_scalar_number(val: Any) -> tuple[float, bool, bool]:
    """Validate one scalar pixel value and return ``(float_val, is_int, is_bool)``."""
    if isinstance(val, bool):
        return (1.0 if val else 0.0), False, True
    if isinstance(val, int):
        return float(val), True, False
    if isinstance(val, float):
        if not math.isfinite(val):
            raise ValueError(f"Image contains non-finite pixel value: {val!r}.")
        return val, False, False
    if np is not None and isinstance(val, np.generic):
        if isinstance(val, np.bool_):
            return (1.0 if bool(val) else 0.0), False, True
        if isinstance(val, np.integer):
            return float(int(val)), True, False
        if isinstance(val, np.floating):
            fval = float(val)
            if not math.isfinite(fval):
                raise ValueError(f"Image contains non-finite pixel value: {val!r}.")
            return fval, False, False
    raise ValueError(f"Unsupported pixel value type {type(val).__name__!r}: {val!r}.")


def _is_numpy_array(obj: Any) -> bool:
    return np is not None and isinstance(obj, np.ndarray)


def _as_2d_buffer(field: Array2D) -> tuple[array.array, int, int]:
    """Extract contiguous float64 buffer and ``(H, W)`` from Float2DArray or ndarray."""
    if isinstance(field, Float2DArray):
        return field._data, field.shape[0], field.shape[1]
    if _is_numpy_array(field):
        if field.ndim != 2:
            raise ValueError(f"Expected 2D array, got shape {field.shape}.")
        contig = np.ascontiguousarray(field, dtype=np.float64)
        buf = array.array("d")
        buf.frombytes(contig.tobytes())
        return buf, int(contig.shape[0]), int(contig.shape[1])
    raise TypeError(f"Expected 2D Float2DArray or numpy.ndarray, got {type(field).__name__!r}.")


def _wrap_2d(data: array.array, height: int, width: int) -> Array2D:
    """Wrap a row-major float64 buffer as ndarray (if NumPy active) or Float2DArray."""
    if np is not None:
        return np.frombuffer(data, dtype=np.float64).reshape((height, width)).copy()
    return Float2DArray(data, (height, width))


# ---------------------------------------------------------------------------
# Stage 1: Input Validation, Normalization & BT.601 Luminance
# ---------------------------------------------------------------------------


def _normalize_image_numpy(
    image: Any,
    op_counter: OpCounterLike | None,
) -> tuple[Any, int]:
    """NumPy implementation of image validation and [0, 1] normalization."""
    assert np is not None
    dtype_hint = _dtype_kind_hint(image)

    if (
        not isinstance(image, np.ndarray)
        and dtype_hint == "int"
        and str(getattr(image, "dtype", "")).lower() == "uint8"
        and hasattr(image, "tobytes")
        and hasattr(image, "shape")
    ):
        raw_shape = tuple(int(d) for d in image.shape)
        if len(raw_shape) == 4:
            raise ValueError(
                f"4D single-image inputs are not supported; expected 2D (H, W) or "
                f"3D (H, W, 1|3|4), got shape {raw_shape}."
            )
        if len(raw_shape) not in (2, 3):
            raise ValueError(
                f"Image must be 2D (H, W) or 3D (H, W, 1|3|4), got shape {raw_shape}."
            )
        arr = np.frombuffer(image.tobytes(), dtype=np.uint8).reshape(raw_shape)
    elif isinstance(image, np.ndarray):
        arr = image
    else:
        if isinstance(image, (str, bytes, bytearray)):
            raise ValueError("Image input must be a 2D or 3D numeric array, not str/bytes.")
        raw_input = image.tolist() if hasattr(image, "tolist") else image
        if not _is_sequence_container(raw_input):
            raise ValueError(
                f"Image input must be a 2D or 3D array-like, got {type(image).__name__!r}."
            )
        try:
            arr = np.asarray(raw_input)
        except ValueError as exc:
            raise ValueError(f"Ragged or inhomogeneous image grid is not supported: {exc}") from exc

    if arr.dtype.kind not in {"b", "i", "u", "f"}:
        raise ValueError(
            f"Image must contain finite numeric/boolean pixels, got dtype {arr.dtype!r}."
        )
    if arr.ndim == 4:
        raise ValueError(
            f"4D single-image inputs are not supported; expected 2D (H, W) or "
            f"3D (H, W, 1|3|4), got shape {arr.shape}."
        )
    if arr.ndim not in (2, 3):
        raise ValueError(
            f"Image must be 2D (H, W) or 3D (H, W, 1|3|4), got shape {arr.shape}."
        )
    height, width = int(arr.shape[0]), int(arr.shape[1])
    if height <= 0 or width <= 0:
        raise ValueError(f"Image dimensions must be positive, got shape {arr.shape}.")
    if arr.ndim == 3 and int(arr.shape[2]) not in (1, 3, 4):
        raise ValueError(
            f"3D image must have 1, 3, or 4 channels, got shape {arr.shape}."
        )

    is_int = (dtype_hint == "int") or np.issubdtype(arr.dtype, np.integer)
    is_bool = (dtype_hint == "bool") or np.issubdtype(arr.dtype, np.bool_)
    n_elems_in = int(arr.size)

    if arr.dtype.kind == "f":
        if not bool(np.all(np.isfinite(arr))):
            raise ValueError("Image contains NaN or Inf pixel values.")
        _record_ops(op_counter, comparisons=n_elems_in, memory_reads=n_elems_in)
        work = arr.astype(np.float64, copy=True)
    else:
        _record_ops(op_counter, memory_reads=n_elems_in)
        work = arr.astype(np.float64, copy=True)

    # Drop alpha channel only after verifying finiteness across all channels.
    if work.ndim == 3:
        channels = int(work.shape[2])
        if channels == 1:
            work = work[:, :, 0]
            out_channels = 1
        elif channels == 4:
            work = work[:, :, :3].copy()
            out_channels = 3
        else:
            out_channels = 3
    else:
        out_channels = 1

    n_active = int(work.size)
    if is_int:
        work /= 255.0
        if arr.dtype != np.uint8:
            np.clip(work, 0.0, 1.0, out=work)
            _record_ops(
                op_counter,
                flops=n_active,
                comparisons=2 * n_active,
                memory_writes=n_active,
            )
        else:
            _record_ops(op_counter, flops=n_active, memory_writes=n_active)
    elif is_bool:
        _record_ops(op_counter, memory_writes=n_active)
    else:
        max_val = float(np.max(work))
        _record_ops(op_counter, comparisons=max(0, n_active - 1) + 1)
        if max_val > 1.0:
            work /= 255.0
            _record_ops(op_counter, flops=n_active)
        np.clip(work, 0.0, 1.0, out=work)
        _record_ops(op_counter, comparisons=2 * n_active, memory_writes=n_active)

    return work, out_channels


def _normalize_image_stdlib(
    image: Any,
    op_counter: OpCounterLike | None,
) -> tuple[Float2DArray | _FloatRGBArray, int]:
    """Pure-stdlib implementation of image validation and [0, 1] normalization."""
    dtype_hint = _dtype_kind_hint(image)

    # Fast path for Uint8Image or byte-backed uint8 image containers (detect dtype first).
    if (
        dtype_hint == "int"
        and str(getattr(image, "dtype", "")).lower() == "uint8"
        and hasattr(image, "tobytes")
        and hasattr(image, "shape")
    ):
        raw_shape = tuple(int(d) for d in image.shape)
        if len(raw_shape) == 4:
            raise ValueError(
                f"4D single-image inputs are not supported; expected 2D (H, W) or "
                f"3D (H, W, 1|3|4), got shape {raw_shape}."
            )
        if len(raw_shape) not in (2, 3):
            raise ValueError(
                f"Image must be 2D (H, W) or 3D (H, W, 1|3|4), got shape {raw_shape}."
            )
        height, width = raw_shape[0], raw_shape[1]
        if height <= 0 or width <= 0:
            raise ValueError(f"Image dimensions must be positive, got shape {raw_shape}.")
        channels = 1 if len(raw_shape) == 2 else raw_shape[2]
        if channels not in (1, 3, 4):
            raise ValueError(
                f"3D image must have 1, 3, or 4 channels, got shape {raw_shape}."
            )
        raw_bytes = image.tobytes()
        expected = height * width * channels
        if len(raw_bytes) != expected:
            raise ValueError(
                f"Image buffer length {len(raw_bytes)} does not match shape {raw_shape}."
            )
        _record_ops(op_counter, memory_reads=expected)
        if channels == 1:
            buf = array.array("d", (b / 255.0 for b in raw_bytes))
            n_active = height * width
            _record_ops(op_counter, flops=n_active, memory_writes=n_active)
            return Float2DArray(buf, (height, width)), 1
        if channels == 3:
            buf = array.array("d", (b / 255.0 for b in raw_bytes))
            n_active = height * width * 3
            _record_ops(op_counter, flops=n_active, memory_writes=n_active)
            return _FloatRGBArray(buf, (height, width, 3)), 3
        # channels == 4
        n_px = height * width
        buf = array.array("d", [0.0] * (n_px * 3))
        dst = 0
        for src in range(0, len(raw_bytes), 4):
            buf[dst] = raw_bytes[src] / 255.0
            buf[dst + 1] = raw_bytes[src + 1] / 255.0
            buf[dst + 2] = raw_bytes[src + 2] / 255.0
            dst += 3
        n_active = n_px * 3
        _record_ops(op_counter, flops=n_active, memory_writes=n_active)
        return _FloatRGBArray(buf, (height, width, 3)), 3

    # Fast path for Float2DArray inputs.
    if isinstance(image, Float2DArray):
        height, width = image.shape
        n_active = height * width
        raw_vals = list(image._data)
        for v in raw_vals:
            if not math.isfinite(v):
                raise ValueError(f"Image contains non-finite pixel value: {v!r}.")
        _record_ops(op_counter, comparisons=n_active, memory_reads=n_active)
        max_val = max(raw_vals)
        _record_ops(op_counter, comparisons=max(0, n_active - 1) + 1)
        if max_val > 1.0:
            norm = array.array("d", (_clamp01(v / 255.0) for v in raw_vals))
            _record_ops(
                op_counter,
                flops=n_active,
                comparisons=2 * n_active,
                memory_writes=n_active,
            )
        else:
            norm = array.array("d", (_clamp01(v) for v in raw_vals))
            _record_ops(op_counter, comparisons=2 * n_active, memory_writes=n_active)
        return Float2DArray(norm, (height, width)), 1

    if isinstance(image, (str, bytes, bytearray)):
        raise ValueError("Image input must be a 2D or 3D numeric array, not str/bytes.")

    raw_grid = image.tolist() if hasattr(image, "tolist") else image
    if not _is_sequence_container(raw_grid) or len(raw_grid) == 0:
        raise ValueError("Image must be a non-empty 2D (H, W) or 3D (H, W, 1|3|4) sequence.")

    height = len(raw_grid)
    first_row = raw_grid[0]
    if not _is_sequence_container(first_row) or len(first_row) == 0:
        raise ValueError("Image rows must be non-empty sequences (expected 2D or 3D grid).")
    width = len(first_row)

    first_cell = first_row[0]
    is_3d = _is_sequence_container(first_cell)
    if is_3d:
        channels = len(first_cell)
        if channels == 0:
            raise ValueError("3D image channel dimension must be non-empty.")
        if _is_sequence_container(first_cell[0]):
            raise ValueError(
                "4D single-image inputs are not supported; expected 2D (H, W) or 3D (H, W, 1|3|4)."
            )
        if channels not in (1, 3, 4):
            raise ValueError(f"3D image must have 1, 3, or 4 channels, got {channels}.")
    else:
        channels = 1

    all_int = True
    all_bool = True
    any_float = False
    out_channels = 1 if (not is_3d or channels == 1) else 3
    buf = array.array("d", [0.0] * (height * width * out_channels))
    dst = 0
    n_elems_in = height * width * channels

    for row in raw_grid:
        if not _is_sequence_container(row) or len(row) != width:
            raise ValueError("Ragged image rows are not supported.")
        if not is_3d:
            for cell in row:
                if _is_sequence_container(cell):
                    raise ValueError("Inhomogeneous pixel nesting is not supported.")
                fval, v_int, v_bool = _validate_scalar_number(cell)
                all_int = all_int and v_int
                all_bool = all_bool and v_bool
                any_float = any_float or (not v_int and not v_bool)
                buf[dst] = fval
                dst += 1
        else:
            for cell in row:
                if not _is_sequence_container(cell) or len(cell) != channels:
                    raise ValueError("Ragged pixel channels are not supported.")
                for ch_idx, ch_val in enumerate(cell):
                    if _is_sequence_container(ch_val):
                        raise ValueError(
                            "4D single-image inputs are not supported; "
                            "expected 2D (H, W) or 3D (H, W, 1|3|4)."
                        )
                    fval, v_int, v_bool = _validate_scalar_number(ch_val)
                    all_int = all_int and v_int
                    all_bool = all_bool and v_bool
                    any_float = any_float or (not v_int and not v_bool)
                    if ch_idx < out_channels:
                        buf[dst] = fval
                        dst += 1

    if dtype_hint == "other":
        raise ValueError(f"Unsupported image dtype {getattr(image, 'dtype', None)!r}.")

    is_int = (dtype_hint == "int") or (dtype_hint is None and all_int)
    is_bool = (dtype_hint == "bool") or (dtype_hint is None and all_bool)
    n_active = len(buf)

    if any_float or dtype_hint == "float":
        _record_ops(op_counter, comparisons=n_elems_in, memory_reads=n_elems_in)
    else:
        _record_ops(op_counter, memory_reads=n_elems_in)

    if is_int:
        is_u8_hint = str(getattr(image, "dtype", "")).strip().lower() == "uint8"
        if is_u8_hint:
            for i in range(n_active):
                buf[i] = buf[i] / 255.0
            _record_ops(op_counter, flops=n_active, memory_writes=n_active)
        else:
            for i in range(n_active):
                buf[i] = _clamp01(buf[i] / 255.0)
            _record_ops(
                op_counter,
                flops=n_active,
                comparisons=2 * n_active,
                memory_writes=n_active,
            )
    elif is_bool:
        _record_ops(op_counter, memory_writes=n_active)
    else:
        max_val = max(buf)
        _record_ops(op_counter, comparisons=max(0, n_active - 1) + 1)
        if max_val > 1.0:
            for i in range(n_active):
                buf[i] = _clamp01(buf[i] / 255.0)
            _record_ops(
                op_counter,
                flops=n_active,
                comparisons=2 * n_active,
                memory_writes=n_active,
            )
        else:
            for i in range(n_active):
                buf[i] = _clamp01(buf[i])
            _record_ops(op_counter, comparisons=2 * n_active, memory_writes=n_active)

    if out_channels == 1:
        return Float2DArray(buf, (height, width)), 1
    return _FloatRGBArray(buf, (height, width, 3)), 3


def normalize_image(
    image: Any,
    *,
    op_counter: OpCounterLike | None = None,
) -> tuple[Any, int]:
    """Validate and normalize an image into float64 ``[0, 1]`` with channel count (1 or 3).

    Supports 2D ``(H, W)``, 3D ``(H, W, 1|3|4)``, ``Uint8Image``, ``Float2DArray``,
    and nested Python sequences. Integer/``uint8`` inputs are always scaled by
    ``1 / 255.0`` regardless of their maximum pixel value.
    """
    if np is not None:
        return _normalize_image_numpy(image, op_counter)
    return _normalize_image_stdlib(image, op_counter)


def _rgb_to_bt601(
    rgb: Any,
    op_counter: OpCounterLike | None,
) -> Array2D:
    """Convert normalized float64 ``(H, W, 3)`` RGB array to 2D BT.601 luminance."""
    if _is_numpy_array(rgb):
        height, width = int(rgb.shape[0]), int(rgb.shape[1])
        n_px = height * width
        lum = (BT601_R * rgb[:, :, 0] + BT601_G * rgb[:, :, 1]) + BT601_B * rgb[:, :, 2]
        np.clip(lum, 0.0, 1.0, out=lum)
        _record_ops(
            op_counter,
            flops=5 * n_px,
            comparisons=2 * n_px,
            memory_reads=3 * n_px,
            memory_writes=n_px,
        )
        return lum

    assert isinstance(rgb, _FloatRGBArray)
    height, width, _ = rgb.shape
    n_px = height * width
    src = rgb._data
    out = array.array("d", [0.0] * n_px)
    for idx in range(n_px):
        base = idx * 3
        val = (BT601_R * src[base] + BT601_G * src[base + 1]) + BT601_B * src[base + 2]
        out[idx] = _clamp01(val)
    _record_ops(
        op_counter,
        flops=5 * n_px,
        comparisons=2 * n_px,
        memory_reads=3 * n_px,
        memory_writes=n_px,
    )
    return Float2DArray(out, (height, width))


def to_bt601_luminance(
    image: Any,
    *,
    op_counter: OpCounterLike | None = None,
) -> Array2D:
    """Normalize an image to ``[0, 1]`` and project RGB/RGBA to 2D BT.601 luminance."""
    norm, channels = normalize_image(image, op_counter=op_counter)
    if channels == 1:
        return norm
    return _rgb_to_bt601(norm, op_counter=op_counter)


# ---------------------------------------------------------------------------
# Stage 2: Optional 3x3 Noise Filtering (Edge-Clamped, Exact Parity)
# ---------------------------------------------------------------------------


def _filter_2d_numpy(
    field: Any,
    noise_filter: NoiseFilter,
    op_counter: OpCounterLike | None,
) -> Any:
    assert np is not None
    if noise_filter == "none":
        return field
    height, width = int(field.shape[0]), int(field.shape[1])
    n_px = height * width
    padded = np.pad(field, ((1, 1), (1, 1)), mode="edge")
    w0 = padded[0:height, 0:width]
    w1 = padded[0:height, 1 : width + 1]
    w2 = padded[0:height, 2 : width + 2]
    w3 = padded[1 : height + 1, 0:width]
    w4 = padded[1 : height + 1, 1 : width + 1]
    w5 = padded[1 : height + 1, 2 : width + 2]
    w6 = padded[2 : height + 2, 0:width]
    w7 = padded[2 : height + 2, 1 : width + 1]
    w8 = padded[2 : height + 2, 2 : width + 2]

    if noise_filter == "box_3x3":
        total = (((((((w0 + w1) + w2) + w3) + w4) + w5) + w6) + w7) + w8
        out = total / 9.0
        _record_ops(
            op_counter,
            flops=9 * n_px,
            memory_reads=9 * n_px,
            memory_writes=n_px,
        )
        return out

    if noise_filter == "median_3x3":
        stack = np.stack((w0, w1, w2, w3, w4, w5, w6, w7, w8), axis=0)
        out = np.partition(stack, 4, axis=0)[4].copy()
        _record_ops(
            op_counter,
            comparisons=19 * n_px,
            memory_reads=9 * n_px,
            memory_writes=n_px,
        )
        return out

    raise ValueError(
        f"Unsupported noise_filter {noise_filter!r}; expected one of {SUPPORTED_NOISE_FILTERS}."
    )


def _filter_2d_stdlib(
    field: Float2DArray,
    noise_filter: NoiseFilter,
    op_counter: OpCounterLike | None,
) -> Float2DArray:
    if noise_filter == "none":
        return field
    height, width = field.shape
    n_px = height * width
    src = field._data
    out = array.array("d", [0.0] * n_px)
    h_max = height - 1
    w_max = width - 1

    if noise_filter == "box_3x3":
        dst = 0
        for y in range(height):
            ym = y - 1 if y > 0 else 0
            yp = y + 1 if y < h_max else h_max
            rm = ym * width
            r0 = y * width
            rp = yp * width
            for x in range(width):
                xm = x - 1 if x > 0 else 0
                xp = x + 1 if x < w_max else w_max
                total = (
                    (
                        (
                            (
                                (((src[rm + xm] + src[rm + x]) + src[rm + xp]) + src[r0 + xm])
                                + src[r0 + x]
                            )
                            + src[r0 + xp]
                        )
                        + src[rp + xm]
                    )
                    + src[rp + x]
                ) + src[rp + xp]
                out[dst] = total / 9.0
                dst += 1
        _record_ops(
            op_counter,
            flops=9 * n_px,
            memory_reads=9 * n_px,
            memory_writes=n_px,
        )
        return Float2DArray(out, (height, width))

    if noise_filter == "median_3x3":
        dst = 0
        for y in range(height):
            ym = y - 1 if y > 0 else 0
            yp = y + 1 if y < h_max else h_max
            rm = ym * width
            r0 = y * width
            rp = yp * width
            for x in range(width):
                xm = x - 1 if x > 0 else 0
                xp = x + 1 if x < w_max else w_max
                out[dst] = _median9(
                    src[rm + xm],
                    src[rm + x],
                    src[rm + xp],
                    src[r0 + xm],
                    src[r0 + x],
                    src[r0 + xp],
                    src[rp + xm],
                    src[rp + x],
                    src[rp + xp],
                )
                dst += 1
        _record_ops(
            op_counter,
            comparisons=19 * n_px,
            memory_reads=9 * n_px,
            memory_writes=n_px,
        )
        return Float2DArray(out, (height, width))

    raise ValueError(
        f"Unsupported noise_filter {noise_filter!r}; expected one of {SUPPORTED_NOISE_FILTERS}."
    )


def apply_noise_filter(
    field: Any,
    noise_filter: NoiseFilter = "none",
    *,
    op_counter: OpCounterLike | None = None,
) -> Any:
    """Apply an optional edge-clamped 3x3 spatial filter to a normalized 2D or 3D field."""
    if noise_filter not in SUPPORTED_NOISE_FILTERS:
        raise ValueError(
            f"Unsupported noise_filter {noise_filter!r}; expected one of {SUPPORTED_NOISE_FILTERS}."
        )
    if noise_filter == "none":
        return field

    if _is_numpy_array(field):
        if field.ndim == 2:
            return _filter_2d_numpy(field, noise_filter, op_counter)
        if field.ndim == 3 and int(field.shape[2]) == 3:
            c0 = _filter_2d_numpy(field[:, :, 0], noise_filter, op_counter)
            c1 = _filter_2d_numpy(field[:, :, 1], noise_filter, op_counter)
            c2 = _filter_2d_numpy(field[:, :, 2], noise_filter, op_counter)
            return np.stack((c0, c1, c2), axis=2)
        raise ValueError(f"Expected 2D or (H, W, 3) field, got shape {field.shape}.")

    if isinstance(field, Float2DArray):
        return _filter_2d_stdlib(field, noise_filter, op_counter)

    if isinstance(field, _FloatRGBArray):
        height, width, _ = field.shape
        n_px = height * width
        src = field._data
        planes = [
            Float2DArray(array.array("d", src[ch::3]), (height, width)) for ch in range(3)
        ]
        filtered = [_filter_2d_stdlib(p, noise_filter, op_counter) for p in planes]
        out = array.array("d", [0.0] * (n_px * 3))
        d0, d1, d2 = filtered[0]._data, filtered[1]._data, filtered[2]._data
        for idx in range(n_px):
            base = idx * 3
            out[base] = d0[idx]
            out[base + 1] = d1[idx]
            out[base + 2] = d2[idx]
        return _FloatRGBArray(out, (height, width, 3))

    raise TypeError(f"Unsupported field type {type(field).__name__!r} for apply_noise_filter.")


# ---------------------------------------------------------------------------
# Stage 3: Robust All-Border Median, Color Distance & Otsu Thresholding
# ---------------------------------------------------------------------------


def _extract_border_values_2d(field: Any) -> list[float]:
    """Extract all border pixels (top/bottom rows + left/right interior cols)."""
    if _is_numpy_array(field):
        height, width = int(field.shape[0]), int(field.shape[1])
        if height == 1 or width == 1:
            return [float(v) for v in field.reshape(-1).tolist()]
        parts = [field[0, :], field[height - 1, :]]
        if height > 2:
            parts.append(field[1 : height - 1, 0])
            parts.append(field[1 : height - 1, width - 1])
        return [float(v) for v in np.concatenate(parts).tolist()]

    assert isinstance(field, Float2DArray)
    height, width = field.shape
    src = field._data
    if height == 1 or width == 1:
        return list(src)
    vals: list[float] = []
    vals.extend(src[0:width])
    last_base = (height - 1) * width
    vals.extend(src[last_base : last_base + width])
    for y in range(1, height - 1):
        vals.append(src[y * width])
    for y in range(1, height - 1):
        vals.append(src[y * width + width - 1])
    return vals


def compute_border_median(
    field: Any,
    *,
    op_counter: OpCounterLike | None = None,
) -> float | tuple[float, float, float]:
    """Compute robust median across all border pixels (never 4 single corners).

    Returns a scalar ``float`` for 2D fields or ``(med_r, med_g, med_b)`` for 3D RGB fields.
    """
    if _is_numpy_array(field):
        if field.ndim == 2:
            border = _extract_border_values_2d(field)
            _record_ops(op_counter, memory_reads=len(border))
            return _median_with_ops(border, op_counter)
        if field.ndim == 3 and int(field.shape[2]) == 3:
            meds: list[float] = []
            for ch in range(3):
                border = _extract_border_values_2d(field[:, :, ch])
                _record_ops(op_counter, memory_reads=len(border))
                meds.append(_median_with_ops(border, op_counter))
            return (meds[0], meds[1], meds[2])
        raise ValueError(f"Expected 2D or (H, W, 3) field, got shape {field.shape}.")

    if isinstance(field, Float2DArray):
        border = _extract_border_values_2d(field)
        _record_ops(op_counter, memory_reads=len(border))
        return _median_with_ops(border, op_counter)

    if isinstance(field, _FloatRGBArray):
        height, width, _ = field.shape
        src = field._data
        meds = []
        for ch in range(3):
            plane = Float2DArray(array.array("d", src[ch::3]), (height, width))
            border = _extract_border_values_2d(plane)
            _record_ops(op_counter, memory_reads=len(border))
            meds.append(_median_with_ops(border, op_counter))
        return (meds[0], meds[1], meds[2])

    raise TypeError(f"Unsupported field type {type(field).__name__!r} for compute_border_median.")


def _compute_color_distance_score(
    field: Any,
    channels: int,
    op_counter: OpCounterLike | None,
) -> Array2D:
    """Compute normalized ``[0, 1]`` color distance from border-median background color."""
    if channels == 1:
        bg_med = compute_border_median(field, op_counter=op_counter)
        assert isinstance(bg_med, float)
        if _is_numpy_array(field):
            n_px = int(field.size)
            dist = np.abs(field - bg_med)
            np.clip(dist, 0.0, 1.0, out=dist)
            _record_ops(
                op_counter,
                flops=2 * n_px,
                comparisons=2 * n_px,
                memory_reads=n_px,
                memory_writes=n_px,
            )
            return dist
        assert isinstance(field, Float2DArray)
        height, width = field.shape
        n_px = height * width
        src = field._data
        out = array.array("d", (_clamp01(abs(v - bg_med)) for v in src))
        _record_ops(
            op_counter,
            flops=2 * n_px,
            comparisons=2 * n_px,
            memory_reads=n_px,
            memory_writes=n_px,
        )
        return Float2DArray(out, (height, width))

    bg_rgb = compute_border_median(field, op_counter=op_counter)
    assert isinstance(bg_rgb, tuple)
    bg_r, bg_g, bg_b = bg_rgb
    inv_3 = 1.0 / 3.0

    if _is_numpy_array(field):
        height, width = int(field.shape[0]), int(field.shape[1])
        n_px = height * width
        dr = field[:, :, 0] - bg_r
        dg = field[:, :, 1] - bg_g
        db = field[:, :, 2] - bg_b
        sq = ((dr * dr) + (dg * dg)) + (db * db)
        dist = np.sqrt(sq * inv_3)
        np.clip(dist, 0.0, 1.0, out=dist)
        _record_ops(
            op_counter,
            flops=10 * n_px,
            comparisons=2 * n_px,
            memory_reads=3 * n_px,
            memory_writes=n_px,
        )
        return dist

    assert isinstance(field, _FloatRGBArray)
    height, width, _ = field.shape
    n_px = height * width
    src = field._data
    out = array.array("d", [0.0] * n_px)
    for idx in range(n_px):
        base = idx * 3
        dr = src[base] - bg_r
        dg = src[base + 1] - bg_g
        db = src[base + 2] - bg_b
        sq = ((dr * dr) + (dg * dg)) + (db * db)
        out[idx] = _clamp01(math.sqrt(sq * inv_3))
    _record_ops(
        op_counter,
        flops=10 * n_px,
        comparisons=2 * n_px,
        memory_reads=3 * n_px,
        memory_writes=n_px,
    )
    return Float2DArray(out, (height, width))


def _field_min_max(
    field: Array2D,
    op_counter: OpCounterLike | None,
) -> tuple[float, float]:
    """Compute ``(min_val, max_val)`` of a 2D field and record executed ops."""
    if _is_numpy_array(field):
        n_px = int(field.size)
        vmin = float(np.min(field))
        vmax = float(np.max(field))
    else:
        assert isinstance(field, Float2DArray)
        n_px = field.size
        vmin = min(field._data)
        vmax = max(field._data)
    _record_ops(op_counter, comparisons=2 * max(0, n_px - 1), memory_reads=n_px)
    return vmin, vmax


def compute_otsu_threshold(
    score_field: Array2D,
    *,
    n_bins: int = 256,
    op_counter: OpCounterLike | None = None,
) -> float:
    """Compute deterministic Otsu threshold over ``score_field`` in ``[0, 1]``.

    Bins values across ``[min, max]`` into ``n_bins`` uniform bins and resolves
    between-class variance ties by taking the midpoint of all tied maximizing
    split boundaries (ensuring clean center thresholds on bimodal/binary frames).
    """
    if not isinstance(n_bins, int) or isinstance(n_bins, bool) or n_bins < 2:
        raise ValueError(f"n_bins must be an integer >= 2, got {n_bins!r}.")

    vmin, vmax = _field_min_max(score_field, op_counter)
    span = vmax - vmin
    _record_ops(op_counter, flops=1, comparisons=1)
    if span <= _CONST_EPS:
        return vmin

    if _is_numpy_array(score_field):
        n_px = int(score_field.size)
        scaled = ((score_field - vmin) / span) * float(n_bins)
        bin_idx = np.clip(np.floor(scaled).astype(np.int64), 0, n_bins - 1)
        hist = [int(c) for c in np.bincount(bin_idx.reshape(-1), minlength=n_bins).tolist()]
    else:
        assert isinstance(score_field, Float2DArray)
        n_px = score_field.size
        hist = [0] * n_bins
        nb_f = float(n_bins)
        max_bin = n_bins - 1
        for val in score_field._data:
            idx = int(math.floor(((val - vmin) / span) * nb_f))
            if idx > max_bin:
                idx = max_bin
            elif idx < 0:
                idx = 0
            hist[idx] += 1

    _record_ops(
        op_counter,
        flops=3 * n_px,
        int_ops=n_px,
        comparisons=n_px,
        memory_reads=n_px,
        memory_writes=n_px,
    )

    total_sum = 0
    for b, count in enumerate(hist):
        total_sum += b * count
    _record_ops(op_counter, int_ops=2 * n_bins, memory_reads=n_bins)

    # Evaluate between-class variance numerator/denominator across all n_bins - 1 splits.
    var_scores: list[float] = [-1.0] * (n_bins - 1)
    max_var = -1.0
    count0 = 0
    sum0 = 0
    eval_bins = 0
    for k in range(n_bins - 1):
        c_k = hist[k]
        count0 += c_k
        sum0 += k * c_k
        count1 = n_px - count0
        if count0 > 0 and count1 > 0:
            eval_bins += 1
            num = float(count0 * total_sum - n_px * sum0)
            var_b = (num * num) / float(count0 * count1)
            var_scores[k] = var_b
            if var_b > max_var:
                max_var = var_b

    _record_ops(
        op_counter,
        flops=3 * eval_bins,
        int_ops=3 * (n_bins - 1) + 4 * eval_bins,
        comparisons=2 * (n_bins - 1) + eval_bins,
        memory_reads=n_bins - 1,
    )

    if max_var <= 0.0:
        return 0.5 * (vmin + vmax)

    tie_tol = 1e-12 * max_var
    best_indices = [k for k, v in enumerate(var_scores) if v >= max_var - tie_tol]
    _record_ops(op_counter, flops=2, comparisons=n_bins - 1)
    mean_boundary_idx = sum(k + 1 for k in best_indices) / float(len(best_indices))
    tau = vmin + (mean_boundary_idx / float(n_bins)) * span
    _record_ops(op_counter, flops=4, int_ops=len(best_indices))
    return _clamp01(tau)


# ---------------------------------------------------------------------------
# Stage 4: Local Gradient Magnitude & Interval Construction
# ---------------------------------------------------------------------------


def _compute_gradient_magnitude(
    score: Array2D,
    op_counter: OpCounterLike | None,
) -> Array2D:
    """Compute edge-clamped central-difference gradient magnitude normalized to ``[0, 1]``."""
    if _is_numpy_array(score):
        height, width = int(score.shape[0]), int(score.shape[1])
        n_px = height * width
        padded = np.pad(score, ((1, 1), (1, 1)), mode="edge")
        gx = padded[1 : height + 1, 2 : width + 2] - padded[1 : height + 1, 0:width]
        gy = padded[2 : height + 2, 1 : width + 1] - padded[0:height, 1 : width + 1]
        grad = np.sqrt((gx * gx) + (gy * gy)) * _INV_SQRT2
        np.clip(grad, 0.0, 1.0, out=grad)
        _record_ops(
            op_counter,
            flops=7 * n_px,
            comparisons=2 * n_px,
            memory_reads=4 * n_px,
            memory_writes=n_px,
        )
        return grad

    assert isinstance(score, Float2DArray)
    height, width = score.shape
    n_px = height * width
    src = score._data
    out = array.array("d", [0.0] * n_px)
    h_max = height - 1
    w_max = width - 1
    dst = 0
    for y in range(height):
        ym = y - 1 if y > 0 else 0
        yp = y + 1 if y < h_max else h_max
        rm = ym * width
        r0 = y * width
        rp = yp * width
        for x in range(width):
            xm = x - 1 if x > 0 else 0
            xp = x + 1 if x < w_max else w_max
            gx = src[r0 + xp] - src[r0 + xm]
            gy = src[rp + x] - src[rm + x]
            out[dst] = _clamp01(math.sqrt((gx * gx) + (gy * gy)) * _INV_SQRT2)
            dst += 1
    _record_ops(
        op_counter,
        flops=7 * n_px,
        comparisons=2 * n_px,
        memory_reads=4 * n_px,
        memory_writes=n_px,
    )
    return Float2DArray(out, (height, width))


def _invert_score_field(score: Array2D, op_counter: OpCounterLike | None) -> Array2D:
    """Invert normalized grayscale scores ``s -> 1.0 - s``."""
    if _is_numpy_array(score):
        n_px = int(score.size)
        out = 1.0 - score
        np.clip(out, 0.0, 1.0, out=out)
        _record_ops(
            op_counter,
            flops=n_px,
            comparisons=2 * n_px,
            memory_reads=n_px,
            memory_writes=n_px,
        )
        return out

    assert isinstance(score, Float2DArray)
    height, width = score.shape
    n_px = height * width
    out = array.array("d", (_clamp01(1.0 - v) for v in score._data))
    _record_ops(
        op_counter,
        flops=n_px,
        comparisons=2 * n_px,
        memory_reads=n_px,
        memory_writes=n_px,
    )
    return Float2DArray(out, (height, width))


def _field_mean(field: Array2D, op_counter: OpCounterLike | None) -> float:
    if _is_numpy_array(field):
        n_px = int(field.size)
        mean_val = float(np.sum(field)) / float(n_px)
    else:
        assert isinstance(field, Float2DArray)
        n_px = field.size
        mean_val = math.fsum(field._data) / float(n_px)
    _record_ops(op_counter, flops=n_px, memory_reads=n_px)
    return mean_val


def _zero_mask(
    height: int,
    width: int,
    threshold: float,
    config: SegmentationConfig,
    score_map: Array2D,
    polarity_inverted: bool,
) -> BoundedMask:
    """Build an all-zero degenerate mask (used for constant/zero-contrast frames)."""
    if np is not None:
        b_minus: Array2D = np.zeros((height, width), dtype=np.float64)
        b_plus: Array2D = np.zeros((height, width), dtype=np.float64)
    else:
        b_minus = Float2DArray(array.array("d", [0.0] * (height * width)), (height, width))
        b_plus = Float2DArray(array.array("d", [0.0] * (height * width)), (height, width))
    return BoundedMask(
        b_minus=b_minus,
        b_plus=b_plus,
        uncertain_pixels=(),
        threshold=threshold,
        band_half_width=float(config.band_half_width),
        height=height,
        width=width,
        mode=config.mode,
        m00_lower=0.0,
        m00_upper=0.0,
        is_degenerate=True,
        score_map=score_map,
        polarity_inverted=polarity_inverted,
        segmentation_mode=config.segmentation_mode,
        epsilon_m00=float(config.epsilon_m00),
    )


def _extract_uncertain_pixels(
    b_minus: Array2D,
    b_plus: Array2D,
    height: int,
    width: int,
    op_counter: OpCounterLike | None,
) -> tuple[tuple[int, int], ...]:
    """Return ``U = {(x, y) | B^-(y, x) < B^+(y, x)}`` in deterministic row-major order."""
    n_px = height * width
    if _is_numpy_array(b_minus) and _is_numpy_array(b_plus):
        ys, xs = np.nonzero(b_minus < b_plus)
        _record_ops(op_counter, comparisons=n_px, memory_reads=2 * n_px)
        return tuple((int(x), int(y)) for y, x in zip(ys.tolist(), xs.tolist(), strict=True))

    lo_buf, _, _ = _as_2d_buffer(b_minus)
    hi_buf, _, _ = _as_2d_buffer(b_plus)
    uncertain: list[tuple[int, int]] = []
    idx = 0
    for y in range(height):
        for x in range(width):
            if lo_buf[idx] < hi_buf[idx]:
                uncertain.append((x, y))
            idx += 1
    _record_ops(op_counter, comparisons=n_px, memory_reads=2 * n_px)
    return tuple(uncertain)


def _build_bounds_from_score(
    score: Array2D,
    tau: float,
    config: SegmentationConfig,
    global_range: float,
    op_counter: OpCounterLike | None,
) -> tuple[Array2D, Array2D, tuple[tuple[int, int], ...], float, float]:
    """Construct ``(b_minus, b_plus, uncertain_pixels, m00_lower, m00_upper)``."""
    height, width = int(score.shape[0]), int(score.shape[1])
    n_px = height * width
    base_delta = float(config.band_half_width)

    # Zero-uncertainty limit (UBAMA-V0): collapse identically to B^- == B^+, U == ().
    if base_delta == 0.0:
        if _is_numpy_array(score):
            hard = (score >= tau).astype(np.float64)
            b_minus = hard
            b_plus = hard.copy()
            m00 = float(np.sum(hard))
        else:
            assert isinstance(score, Float2DArray)
            buf = array.array("d", (1.0 if v >= tau else 0.0 for v in score._data))
            b_minus = Float2DArray(buf, (height, width))
            b_plus = b_minus.copy()
            m00 = math.fsum(buf)
        _record_ops(
            op_counter,
            flops=n_px,
            comparisons=n_px,
            memory_reads=2 * n_px,
            memory_writes=2 * n_px,
        )
        return b_minus, b_plus, (), m00, m00

    # Contrast-aware uniform expansion term (when contrast_weight > 0).
    contrast_bonus = 0.0
    if config.contrast_weight > 0.0:
        contrast_bonus = config.contrast_weight * (1.0 - _clamp01(global_range)) * base_delta
        _record_ops(op_counter, flops=3)
    uniform_delta = base_delta + contrast_bonus

    use_grad = config.gradient_weight > 0.0
    grad_map = _compute_gradient_magnitude(score, op_counter) if use_grad else None

    if _is_numpy_array(score):
        if grad_map is not None:
            delta_map = uniform_delta + config.gradient_weight * grad_map
        else:
            delta_map = uniform_delta

        if config.mode == "binary":
            b_minus = (score >= (tau + delta_map)).astype(np.float64)
            b_plus = (score >= (tau - delta_map)).astype(np.float64)
            _record_ops(
                op_counter,
                flops=4 * n_px if grad_map is not None else 2,
                comparisons=2 * n_px,
                memory_reads=2 * n_px if grad_map is not None else n_px,
                memory_writes=2 * n_px,
            )
        else:
            u = (score - tau) / delta_map
            b_minus = np.clip(u, 0.0, 1.0)
            b_plus = np.clip(u + 1.0, 0.0, 1.0)
            np.maximum(b_plus, b_minus, out=b_plus)
            _record_ops(
                op_counter,
                flops=5 * n_px if grad_map is not None else 3 * n_px,
                comparisons=5 * n_px,
                memory_reads=2 * n_px if grad_map is not None else n_px,
                memory_writes=2 * n_px,
            )

        m00_lower = float(np.sum(b_minus))
        m00_upper = max(m00_lower, float(np.sum(b_plus)))
        _record_ops(op_counter, flops=2 * n_px, memory_reads=2 * n_px)
        uncertain = _extract_uncertain_pixels(b_minus, b_plus, height, width, op_counter)
        return b_minus, b_plus, uncertain, m00_lower, m00_upper

    # Pure-stdlib path
    assert isinstance(score, Float2DArray)
    s_data = score._data
    g_data = grad_map._data if isinstance(grad_map, Float2DArray) else None
    gw = float(config.gradient_weight)
    lo_buf = array.array("d", [0.0] * n_px)
    hi_buf = array.array("d", [0.0] * n_px)

    if config.mode == "binary":
        if g_data is None:
            t_hi = tau + uniform_delta
            t_lo = tau - uniform_delta
            for idx in range(n_px):
                sv = s_data[idx]
                lo_buf[idx] = 1.0 if sv >= t_hi else 0.0
                hi_buf[idx] = 1.0 if sv >= t_lo else 0.0
            _record_ops(
                op_counter,
                flops=2,
                comparisons=2 * n_px,
                memory_reads=n_px,
                memory_writes=2 * n_px,
            )
        else:
            for idx in range(n_px):
                d_px = uniform_delta + gw * g_data[idx]
                sv = s_data[idx]
                lo_buf[idx] = 1.0 if sv >= (tau + d_px) else 0.0
                hi_buf[idx] = 1.0 if sv >= (tau - d_px) else 0.0
            _record_ops(
                op_counter,
                flops=4 * n_px,
                comparisons=2 * n_px,
                memory_reads=2 * n_px,
                memory_writes=2 * n_px,
            )
    else:
        if g_data is None:
            for idx in range(n_px):
                u_val = (s_data[idx] - tau) / uniform_delta
                lo_v = _clamp01(u_val)
                hi_v = _clamp01(u_val + 1.0)
                if hi_v < lo_v:
                    hi_v = lo_v
                lo_buf[idx] = lo_v
                hi_buf[idx] = hi_v
            _record_ops(
                op_counter,
                flops=3 * n_px,
                comparisons=5 * n_px,
                memory_reads=n_px,
                memory_writes=2 * n_px,
            )
        else:
            for idx in range(n_px):
                d_px = uniform_delta + gw * g_data[idx]
                u_val = (s_data[idx] - tau) / d_px
                lo_v = _clamp01(u_val)
                hi_v = _clamp01(u_val + 1.0)
                if hi_v < lo_v:
                    hi_v = lo_v
                lo_buf[idx] = lo_v
                hi_buf[idx] = hi_v
            _record_ops(
                op_counter,
                flops=5 * n_px,
                comparisons=5 * n_px,
                memory_reads=2 * n_px,
                memory_writes=2 * n_px,
            )

    b_minus = Float2DArray(lo_buf, (height, width))
    b_plus = Float2DArray(hi_buf, (height, width))
    m00_lower = math.fsum(lo_buf)
    m00_upper = max(m00_lower, math.fsum(hi_buf))
    _record_ops(op_counter, flops=2 * n_px, memory_reads=2 * n_px)
    uncertain = _extract_uncertain_pixels(b_minus, b_plus, height, width, op_counter)
    return b_minus, b_plus, uncertain, m00_lower, m00_upper


# ---------------------------------------------------------------------------
# Public Entry Point: segment_bounded
# ---------------------------------------------------------------------------


def segment_bounded(
    image: Any,
    config: SegmentationConfig | None = None,
    *,
    op_counter: OpCounterLike | None = None,
) -> BoundedMask:
    """Segment an image into UBAMA lower/upper membership bounds ``[B^-, B^+]``.

    Pipeline:
        1. Validate and normalize input image to ``[0, 1]`` float64.
        2. Project to BT.601 luminance (``grayscale`` mode) or keep RGB
           (``color_distance`` mode) and apply optional 3x3 noise filter.
        3. Compute polarity-normalized foreground score field ``s(y, x)`` using
           all-border median polarity estimation (or RGB distance from border
           median in ``color_distance`` mode) and Otsu/explicit threshold ``tau``.
        4. Construct ``[B^-, B^+]`` in ``"binary"`` or ``"continuous"`` mode,
           extract row-major ``uncertain_pixels``, and evaluate ``M_00^-, M_00^+``
           and the ``is_degenerate`` guard (``M_00^- <= epsilon_00``).
    """
    cfg = config if config is not None else SegmentationConfig()
    norm, channels = normalize_image(image, op_counter=op_counter)

    polarity_inverted = False
    if cfg.segmentation_mode == "color_distance":
        filtered = apply_noise_filter(norm, cfg.noise_filter, op_counter=op_counter)
        score = _compute_color_distance_score(filtered, channels, op_counter=op_counter)
        height, width = int(score.shape[0]), int(score.shape[1])
        vmin, vmax = _field_min_max(score, op_counter)
        global_range = vmax - vmin
        if global_range <= _CONST_EPS:
            if cfg.threshold is None or cfg.auto_polarity:
                tau = vmin if cfg.threshold is None else float(cfg.threshold)
                return _zero_mask(height, width, tau, cfg, score, polarity_inverted=False)
            tau = float(cfg.threshold)
        else:
            tau = (
                compute_otsu_threshold(score, n_bins=cfg.otsu_bins, op_counter=op_counter)
                if cfg.threshold is None
                else float(cfg.threshold)
            )
    else:
        gray = norm if channels == 1 else _rgb_to_bt601(norm, op_counter=op_counter)
        gray = apply_noise_filter(gray, cfg.noise_filter, op_counter=op_counter)
        height, width = int(gray.shape[0]), int(gray.shape[1])
        vmin, vmax = _field_min_max(gray, op_counter)
        global_range = vmax - vmin

        if global_range <= _CONST_EPS:
            # Constant / uniform image: no foreground when auto-thresholding or auto-polarity.
            if cfg.threshold is None or cfg.auto_polarity:
                tau = vmin if cfg.threshold is None else float(cfg.threshold)
                return _zero_mask(height, width, tau, cfg, gray, polarity_inverted=False)
            if cfg.invert:
                score = _invert_score_field(gray, op_counter)
                tau = 1.0 - float(cfg.threshold)
                polarity_inverted = True
            else:
                score = gray
                tau = float(cfg.threshold)
        else:
            raw_tau = (
                compute_otsu_threshold(gray, n_bins=cfg.otsu_bins, op_counter=op_counter)
                if cfg.threshold is None
                else float(cfg.threshold)
            )
            if cfg.auto_polarity:
                border_med = compute_border_median(gray, op_counter=op_counter)
                assert isinstance(border_med, float)
                _record_ops(op_counter, comparisons=1)
                if border_med > raw_tau:
                    polarity_inverted = True
                elif abs(border_med - raw_tau) <= _CONST_EPS:
                    mean_val = _field_mean(gray, op_counter)
                    _record_ops(op_counter, comparisons=1)
                    polarity_inverted = border_med > mean_val
                else:
                    polarity_inverted = False
            else:
                polarity_inverted = cfg.invert

            if polarity_inverted:
                score = _invert_score_field(gray, op_counter)
                tau = _clamp01(1.0 - raw_tau)
                _record_ops(op_counter, flops=1)
            else:
                score = gray
                tau = raw_tau

    b_minus, b_plus, uncertain, m00_lower, m00_upper = _build_bounds_from_score(
        score=score,
        tau=tau,
        config=cfg,
        global_range=global_range,
        op_counter=op_counter,
    )
    is_degenerate = m00_lower <= cfg.epsilon_m00
    _record_ops(op_counter, comparisons=1)

    return BoundedMask(
        b_minus=b_minus,
        b_plus=b_plus,
        uncertain_pixels=uncertain,
        threshold=tau,
        band_half_width=float(cfg.band_half_width),
        height=height,
        width=width,
        mode=cfg.mode,
        m00_lower=m00_lower,
        m00_upper=m00_upper,
        is_degenerate=is_degenerate,
        score_map=score,
        polarity_inverted=polarity_inverted,
        segmentation_mode=cfg.segmentation_mode,
        epsilon_m00=float(cfg.epsilon_m00),
    )


# ---------------------------------------------------------------------------
# Stage 5: Clamped Local Pixel Refinement (for Downstream Issue #10)
# ---------------------------------------------------------------------------


def clamp_pixel_interval(
    old_lower: float,
    old_upper: float,
    proposed_lower: float,
    proposed_upper: float,
) -> tuple[float, float]:
    """Clamp ``[proposed_lower, proposed_upper]`` into ``[old_lower, old_upper]``.

    Implements ``docs/UBAMA_MATH.md`` Section 4.1 exactly:
        ``B_{k+1}^- = max(B_k^-, min(hat_b^-, B_k^+))``
        ``B_{k+1}^+ = min(B_k^+, max(hat_b^+, B_{k+1}^-))``
    guaranteeing ``0 <= B_k^- <= B_{k+1}^- <= B_{k+1}^+ <= B_k^+ <= 1`` even
    for inverted or out-of-range proposals.
    """
    vals = (old_lower, old_upper, proposed_lower, proposed_upper)
    if any(not math.isfinite(float(v)) for v in vals):
        raise ValueError(f"Interval bounds must be finite, got {vals!r}.")
    lo_k = _clamp01(float(old_lower))
    hi_k = _clamp01(float(old_upper))
    if lo_k > hi_k:
        raise ValueError(f"Existing interval is inverted: [{old_lower}, {old_upper}].")
    p_lo = float(proposed_lower)
    p_hi = float(proposed_upper)
    new_lo = max(lo_k, min(p_lo, hi_k))
    new_hi = min(hi_k, max(p_hi, new_lo))
    return new_lo, new_hi


def _prepare_score_map_for_refinement(
    mask: BoundedMask,
    image: Any | None,
    config: SegmentationConfig | None,
    op_counter: OpCounterLike | None,
) -> tuple[array.array, int, int]:
    """Resolve the polarity-normalized score buffer ``(buf, height, width)``."""
    if image is not None:
        norm, channels = normalize_image(image, op_counter=op_counter)
        noise_filter: NoiseFilter = config.noise_filter if config is not None else "none"
        if mask.segmentation_mode == "color_distance":
            filtered = apply_noise_filter(norm, noise_filter, op_counter=op_counter)
            score = _compute_color_distance_score(filtered, channels, op_counter=op_counter)
        else:
            gray = norm if channels == 1 else _rgb_to_bt601(norm, op_counter=op_counter)
            gray = apply_noise_filter(gray, noise_filter, op_counter=op_counter)
            score = _invert_score_field(gray, op_counter) if mask.polarity_inverted else gray
        buf, h, w = _as_2d_buffer(score)
        if (h, w) != (mask.height, mask.width):
            raise ValueError(
                f"Image shape {(h, w)} does not match BoundedMask shape "
                f"{(mask.height, mask.width)}."
            )
        return buf, h, w

    if mask.score_map is not None:
        buf, h, w = _as_2d_buffer(mask.score_map)
        if (h, w) != (mask.height, mask.width):
            raise ValueError(
                f"mask.score_map shape {(h, w)} does not match mask shape "
                f"{(mask.height, mask.width)}."
            )
        return buf, h, w

    raise ValueError(
        "refine_pixels requires either mask.score_map, an explicit image, or proposed_bounds."
    )


def _local_refined_proposal(
    score_buf: array.array,
    height: int,
    width: int,
    x: int,
    y: int,
    old_lo: float,
    old_hi: float,
    mask: BoundedMask,
    radius: int,
    shrink_factor: float,
    op_counter: OpCounterLike | None,
) -> tuple[float, float]:
    """Compute local neighborhood/high-contrast refined proposal ``[hat_b^-, hat_b^+]``."""
    h_max = height - 1
    w_max = width - 1
    window: list[float] = []
    s_min = 1.0
    s_max = 0.0
    for dy in range(-radius, radius + 1):
        ny = y + dy
        if ny < 0:
            ny = 0
        elif ny > h_max:
            ny = h_max
        row_base = ny * width
        for dx in range(-radius, radius + 1):
            nx = x + dx
            if nx < 0:
                nx = 0
            elif nx > w_max:
                nx = w_max
            val = score_buf[row_base + nx]
            window.append(val)
            if val < s_min:
                s_min = val
            if val > s_max:
                s_max = val

    n_win = len(window)
    _record_ops(op_counter, comparisons=2 * n_win, memory_reads=n_win)

    center_s = score_buf[y * width + x]
    loc_med = _median_with_ops(window, op_counter)
    s_ref = 0.5 * (center_s + loc_med)

    loc_range = s_max - s_min
    ref_scale = max(2.0 * mask.band_half_width, 1e-6)
    c_rel = min(1.0, loc_range / ref_scale)
    loc_mid = 0.5 * (s_min + s_max)
    blend = 0.5 * c_rel
    tau_eff = (1.0 - blend) * mask.threshold + blend * loc_mid
    _record_ops(op_counter, flops=11, comparisons=2, memory_reads=1)

    if mask.mode == "binary":
        _record_ops(op_counter, comparisons=1)
        decision = 1.0 if s_ref >= tau_eff else 0.0
        return decision, decision

    delta_base = max(mask.band_half_width, 1e-6)
    p_raw = _clamp01((s_ref - (tau_eff - delta_base)) / (2.0 * delta_base))
    p_center = min(old_hi, max(old_lo, p_raw))
    w_old = old_hi - old_lo
    half_new = 0.5 * shrink_factor * w_old
    _record_ops(op_counter, flops=8, comparisons=4)
    if 2.0 * half_new <= _REFINE_SNAP_EPS:
        return p_center, p_center
    return p_center - half_new, p_center + half_new


def refine_pixels(
    mask: BoundedMask,
    coords: Iterable[tuple[int, int]],
    image: Any | None = None,
    *,
    config: SegmentationConfig | None = None,
    window_size: int | None = None,
    shrink_factor: float | None = None,
    proposed_bounds: Mapping[tuple[int, int], tuple[float, float]] | None = None,
    op_counter: OpCounterLike | None = None,
) -> BoundedMask:
    """Refine requested uncertain pixels ``(x, y)`` with strict monotonic clamping (``<=``).

    For each requested coordinate ``(x, y)`` currently in ``U`` (``B^-(x, y) < B^+(x, y)``),
    computes a local neighborhood/high-contrast refined interval (or uses
    ``proposed_bounds[(x, y)]`` when provided) and clamps it into ``[B^-(x, y), B^+(x, y)]``
    so the refinement partial order ``[B_new^-, B_new^+] <= [B_old^-, B_old^+]``
    holds unconditionally across every refinement step.

    Already-certain pixels and pixels not in ``coords`` remain strictly unchanged.
    """
    eff_window = (
        window_size
        if window_size is not None
        else (config.refinement_window if config is not None else 3)
    )
    if (
        not isinstance(eff_window, int)
        or isinstance(eff_window, bool)
        or eff_window < 3
        or eff_window % 2 == 0
    ):
        raise ValueError(f"window_size must be an odd integer >= 3, got {eff_window!r}.")

    eff_shrink = (
        shrink_factor
        if shrink_factor is not None
        else (config.refinement_shrink_factor if config is not None else 0.5)
    )
    if not math.isfinite(float(eff_shrink)) or not (0.0 <= float(eff_shrink) < 1.0):
        raise ValueError(f"shrink_factor must be finite in [0, 1), got {eff_shrink!r}.")
    eff_shrink_f = float(eff_shrink)
    radius = eff_window // 2

    height, width = mask.height, mask.width
    unique_coords: dict[tuple[int, int], None] = {}
    for item in coords:
        if not isinstance(item, tuple) or len(item) != 2:
            raise ValueError(f"Each coordinate must be an (x, y) 2-tuple, got {item!r}.")
        x, y = item
        if (
            not isinstance(x, int)
            or isinstance(x, bool)
            or not isinstance(y, int)
            or isinstance(y, bool)
        ):
            raise ValueError(f"Pixel coordinates must be integers, got {(x, y)!r}.")
        if not (0 <= x < width and 0 <= y < height):
            raise ValueError(
                f"Coordinate {(x, y)} out of bounds for mask of shape {(height, width)}."
            )
        unique_coords[(x, y)] = None

    # Sort requested coordinates in deterministic row-major order (y * W + x).
    ordered_coords = sorted(unique_coords, key=lambda pt: (pt[1], pt[0]))

    lo_buf, bh, bw = _as_2d_buffer(mask.b_minus)
    hi_buf, ph, pw = _as_2d_buffer(mask.b_plus)
    if (bh, bw) != (height, width) or (ph, pw) != (height, width):
        raise ValueError("BoundedMask array shapes do not match mask height/width.")
    new_lo_buf = array.array("d", lo_buf)
    new_hi_buf = array.array("d", hi_buf)

    if not ordered_coords:
        return BoundedMask(
            b_minus=_wrap_2d(new_lo_buf, height, width),
            b_plus=_wrap_2d(new_hi_buf, height, width),
            uncertain_pixels=mask.uncertain_pixels,
            threshold=mask.threshold,
            band_half_width=mask.band_half_width,
            height=height,
            width=width,
            mode=mask.mode,
            m00_lower=mask.m00_lower,
            m00_upper=mask.m00_upper,
            is_degenerate=mask.is_degenerate,
            score_map=mask.score_map,
            polarity_inverted=mask.polarity_inverted,
            segmentation_mode=mask.segmentation_mode,
            epsilon_m00=mask.epsilon_m00,
        )

    # Identify which requested coords actually need local score lookup.
    active_coords: list[tuple[int, int]] = []
    need_scores = False
    for x, y in ordered_coords:
        idx = y * width + x
        _record_ops(op_counter, comparisons=1, memory_reads=2)
        if new_lo_buf[idx] < new_hi_buf[idx]:
            active_coords.append((x, y))
            if proposed_bounds is None or (x, y) not in proposed_bounds:
                need_scores = True

    score_buf: array.array | None = None
    if need_scores:
        score_buf, _, _ = _prepare_score_map_for_refinement(mask, image, config, op_counter)

    delta_m00_lo = 0.0
    delta_m00_hi = 0.0
    resolved_set: set[tuple[int, int]] = set()

    for x, y in active_coords:
        idx = y * width + x
        old_lo = new_lo_buf[idx]
        old_hi = new_hi_buf[idx]
        if proposed_bounds is not None and (x, y) in proposed_bounds:
            prop_lo, prop_hi = proposed_bounds[(x, y)]
        else:
            assert score_buf is not None
            prop_lo, prop_hi = _local_refined_proposal(
                score_buf=score_buf,
                height=height,
                width=width,
                x=x,
                y=y,
                old_lo=old_lo,
                old_hi=old_hi,
                mask=mask,
                radius=radius,
                shrink_factor=eff_shrink_f,
                op_counter=op_counter,
            )

        clamped_lo, clamped_hi = clamp_pixel_interval(old_lo, old_hi, prop_lo, prop_hi)
        if clamped_hi - clamped_lo <= _REFINE_SNAP_EPS:
            clamped_hi = clamped_lo

        new_lo_buf[idx] = clamped_lo
        new_hi_buf[idx] = clamped_hi
        delta_m00_lo += clamped_lo - old_lo
        delta_m00_hi += clamped_hi - old_hi
        if clamped_lo >= clamped_hi:
            resolved_set.add((x, y))
        _record_ops(
            op_counter,
            flops=5,
            comparisons=6,
            memory_writes=2,
        )

    new_m00_lo = min(mask.m00_upper, max(mask.m00_lower, mask.m00_lower + delta_m00_lo))
    new_m00_hi = max(new_m00_lo, min(mask.m00_upper, mask.m00_upper + delta_m00_hi))
    new_uncertain = (
        tuple(pt for pt in mask.uncertain_pixels if pt not in resolved_set)
        if resolved_set
        else mask.uncertain_pixels
    )
    new_degenerate = new_m00_lo <= mask.epsilon_m00
    _record_ops(op_counter, flops=2, comparisons=3)

    return BoundedMask(
        b_minus=_wrap_2d(new_lo_buf, height, width),
        b_plus=_wrap_2d(new_hi_buf, height, width),
        uncertain_pixels=new_uncertain,
        threshold=mask.threshold,
        band_half_width=mask.band_half_width,
        height=height,
        width=width,
        mode=mask.mode,
        m00_lower=new_m00_lo,
        m00_upper=new_m00_hi,
        is_degenerate=new_degenerate,
        score_map=mask.score_map,
        polarity_inverted=mask.polarity_inverted,
        segmentation_mode=mask.segmentation_mode,
        epsilon_m00=mask.epsilon_m00,
    )
