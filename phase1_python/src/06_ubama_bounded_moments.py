"""Bounded raw/central geometric moments and O(1) incremental updates for UBAMA (Phase 1).

Implements ``docs/UBAMA_MATH.md`` Section 2 and Section 4.1 verbatim with optional
NumPy acceleration and exact pure-stdlib parity:

- Sound elementary interval arithmetic primitives (``Interval``) reusable by
  downstream invariant-feature and classifier modules.
- Exact raw geometric moment bounds ``[M_pq^-, M_pq^+]`` for ``p + q <= 3`` with
  strict mass-degeneracy guard (``M_00^- <= epsilon_m00``).
- Exact coupled fractional-programming centroid bounds (Theorem 2.2) in ``O(W + H)``
  from 1D column/row uncertainty capacities ``W_x, H_y``, plus naive decoupled bounds
  for domination verification.
- Reference-shifted central-moment enclosures ``I_ref(mu_pq)`` (locked default per
  ``ADR-0001`` and ``ADR-0005``) and direct pixel-level enclosures ``I_pix(mu_pq)``.
- Stateful ``O(1)``-per-pixel incremental updates (``BoundedMomentState``) with
  finite-precision crossover clamping, degenerate mass recovery, and ``O(1)``
  running monotonic intersection clamping.

Coordinate convention:
    * 2D mask arrays use row-major ``(H, W)`` indexing ``array[y, x]`` where ``y``
      is the vertical row index (``0 <= y < height``) and ``x`` is the horizontal
      column index (``0 <= x < width``).
    * Pixel update coordinates are ``(x, y)`` matching ``05_ubama_segmentation.py``.
"""

from __future__ import annotations

import array
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

try:
    import numpy as np
except ImportError:  # pragma: no cover - stdlib fallback for minimal CI environments
    np = None  # type: ignore[assignment]

EPSILON_M00: float = 1e-12
DEFAULT_FUZZ_TOLERANCE: float = 1e-12

RAW_MOMENT_ORDERS: tuple[tuple[int, int], ...] = (
    (0, 0),
    (1, 0),
    (0, 1),
    (2, 0),
    (1, 1),
    (0, 2),
    (3, 0),
    (2, 1),
    (1, 2),
    (0, 3),
)

CENTRAL_MOMENT_ORDERS: tuple[tuple[int, int], ...] = (
    (2, 0),
    (0, 2),
    (1, 1),
    (3, 0),
    (0, 3),
    (2, 1),
    (1, 2),
)


@runtime_checkable
class OpCounterLike(Protocol):
    """Lightweight protocol compatible with ``phase1_python/src/metrics.py`` OpCounter."""

    def add_flops(self, count: int = 1) -> None: ...

    def add_int_ops(self, count: int = 1) -> None: ...

    def add_comparisons(self, count: int = 1) -> None: ...

    def add_memory_reads(self, count: int = 1) -> None: ...

    def add_memory_writes(self, count: int = 1) -> None: ...


@runtime_checkable
class BoundedMaskLike(Protocol):
    """Structural interface compatible with ``05_ubama_segmentation.BoundedMask``."""

    b_minus: Any
    b_plus: Any
    height: int
    width: int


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


def _is_bool_scalar(value: Any) -> bool:
    if isinstance(value, bool):
        return True
    if np is not None and isinstance(value, np.bool_):
        return True
    return False


def _is_real_scalar(value: Any) -> bool:
    if _is_bool_scalar(value):
        return False
    if isinstance(value, (int, float)):
        return True
    if np is not None and isinstance(value, (np.integer, np.floating)):
        return True
    return False


def _validate_finite_float(value: Any, name: str) -> float:
    """Coerce a real non-boolean numeric scalar to a finite Python ``float``."""
    if _is_bool_scalar(value):
        raise ValueError(f"{name} must be a finite real number, not bool ({value!r}).")
    if isinstance(value, complex) or (np is not None and isinstance(value, np.complexfloating)):
        raise ValueError(f"{name} must be a finite real number, not complex ({value!r}).")
    if not _is_real_scalar(value):
        raise ValueError(f"{name} must be a finite real number, got {value!r}.")
    try:
        fval = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite real number, got {value!r}.") from exc
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {value!r}.")
    return 0.0 if fval == 0.0 else fval


def _validate_non_negative_float(value: Any, name: str) -> float:
    fval = _validate_finite_float(value, name)
    if fval < 0.0:
        raise ValueError(f"{name} must be >= 0, got {value!r}.")
    return fval


def _validate_int_coord(value: Any, limit: int, name: str) -> int:
    if _is_bool_scalar(value) or not isinstance(value, int):
        if np is not None and isinstance(value, np.integer) and not isinstance(value, np.bool_):
            ival = int(value)
        else:
            raise ValueError(f"{name} must be an integer, got {value!r}.")
    else:
        ival = value
    if not (0 <= ival < limit):
        raise ValueError(f"{name}={ival} out of bounds for range [0, {limit}).")
    return ival


# ---------------------------------------------------------------------------
# Stage 1: Exact Elementary Interval Arithmetic Primitives (Section 2.1 & 4.1)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Interval:
    """Closed, finite real interval ``[lo, hi]`` with sound arithmetic operators.

    All elementary operations follow ``docs/UBAMA_MATH.md`` Section 2.1 and are
    inclusion-isotonic, avoiding naive min/max substitution and self-multiplication
    overestimation (e.g., ``sq([-2, 3]) == [0, 9]``).
    """

    lo: float
    hi: float

    def __post_init__(self) -> None:
        lo_f = _validate_finite_float(self.lo, "lo")
        hi_f = _validate_finite_float(self.hi, "hi")
        if lo_f > hi_f:
            raise ValueError(f"Invalid inverted interval: lo={lo_f!r} > hi={hi_f!r}.")
        object.__setattr__(self, "lo", lo_f)
        object.__setattr__(self, "hi", hi_f)

    @classmethod
    def point(cls, value: float) -> Interval:
        """Create a degenerate zero-width point interval ``[value, value]``."""
        v = _validate_finite_float(value, "value")
        return cls(v, v)

    @property
    def width(self) -> float:
        """Non-negative interval width ``hi - lo``."""
        return self.hi - self.lo

    @property
    def midpoint(self) -> float:
        """Midpoint ``(lo + hi) / 2`` guaranteed to lie inside ``[lo, hi]``."""
        if self.lo == self.hi:
            return self.lo
        mid = 0.5 * (self.lo + self.hi)
        if not math.isfinite(mid):
            mid = self.lo + 0.5 * (self.hi - self.lo)
        return min(self.hi, max(self.lo, mid))

    def contains(self, value: float, tol: float = 0.0) -> bool:
        """Return True iff ``lo - tol <= value <= hi + tol``."""
        v = _validate_finite_float(value, "value")
        t = _validate_non_negative_float(tol, "tol")
        return (self.lo - t) <= v <= (self.hi + t)

    def is_point(self, tol: float = 0.0) -> bool:
        """Return True iff ``width <= tol``."""
        t = _validate_non_negative_float(tol, "tol")
        return self.width <= t

    def to_tuple(self) -> tuple[float, float]:
        """Return ``(lo, hi)`` tuple."""
        return (self.lo, self.hi)

    def to_dict(self) -> dict[str, float]:
        """Serialize to JSON-compatible dictionary."""
        return {"lo": self.lo, "hi": self.hi}

    def add(self, other: Interval, *, op_counter: OpCounterLike | None = None) -> Interval:
        """Sound interval addition ``[a-, a+] + [b-, b+]``."""
        return interval_add(self, other, op_counter=op_counter)

    def sub(self, other: Interval, *, op_counter: OpCounterLike | None = None) -> Interval:
        """Sound interval subtraction ``[a-, a+] - [b-, b+] = [a- - b+, a+ - b-]``."""
        return interval_sub(self, other, op_counter=op_counter)

    def scale(self, scalar: float, *, op_counter: OpCounterLike | None = None) -> Interval:
        """Sound scalar multiplication ``scalar * [a-, a+]``."""
        return interval_scale(scalar, self, op_counter=op_counter)

    def mul(self, other: Interval, *, op_counter: OpCounterLike | None = None) -> Interval:
        """General sound interval multiplication ``[a-, a+] * [b-, b+]``."""
        return interval_mul(self, other, op_counter=op_counter)

    def mul_nonneg(self, other: Interval, *, op_counter: OpCounterLike | None = None) -> Interval:
        """Sign-split multiplication by a non-negative interval (``0 <= other.lo``)."""
        return interval_mul_nonneg(self, other, op_counter=op_counter)

    def div_pos(self, other: Interval, *, op_counter: OpCounterLike | None = None) -> Interval:
        """Exact division by a strictly positive interval (``0 < other.lo``)."""
        return interval_div_pos(self, other, op_counter=op_counter)

    def sq(self, *, op_counter: OpCounterLike | None = None) -> Interval:
        """Exact unary squaring ``sq([a, b])`` avoiding sign-crossing overestimation."""
        return interval_sq(self, op_counter=op_counter)

    def cube(self, *, op_counter: OpCounterLike | None = None) -> Interval:
        """Exact unary cubing ``[a^3, b^3]``."""
        return interval_cube(self, op_counter=op_counter)

    def abs(self, *, op_counter: OpCounterLike | None = None) -> Interval:
        """Exact interval absolute value ``abs([a, b])``."""
        return interval_abs(self, op_counter=op_counter)

    def pow_pos(self, exponent: float, *, op_counter: OpCounterLike | None = None) -> Interval:
        """Exact monotone power ``[a^gamma, b^gamma]`` for ``a >= 0, gamma > 0``."""
        return interval_pow_pos(self, exponent, op_counter=op_counter)

    def clamp_nonneg(self, *, op_counter: OpCounterLike | None = None) -> Interval:
        """Clamp both endpoints to ``[0, inf)`` preserving ``0 <= lo <= hi``."""
        return clamp_nonneg(self, op_counter=op_counter)

    @staticmethod
    def intersect_clamp(
        prev: Interval,
        curr: Interval,
        *,
        op_counter: OpCounterLike | None = None,
    ) -> Interval:
        """Apply Section 4.1 ``O(1)`` running monotonic intersection clamping."""
        return intersect_clamp(prev, curr, op_counter=op_counter)

    def __neg__(self) -> Interval:
        return Interval(-self.hi, -self.lo)

    def __abs__(self) -> Interval:
        return interval_abs(self)

    def __add__(self, other: object) -> Interval:
        if isinstance(other, Interval):
            return interval_add(self, other)
        if _is_real_scalar(other):
            v = _validate_finite_float(other, "scalar")
            return Interval(self.lo + v, self.hi + v)
        return NotImplemented

    def __radd__(self, other: object) -> Interval:
        return self.__add__(other)

    def __sub__(self, other: object) -> Interval:
        if isinstance(other, Interval):
            return interval_sub(self, other)
        if _is_real_scalar(other):
            v = _validate_finite_float(other, "scalar")
            return Interval(self.lo - v, self.hi - v)
        return NotImplemented

    def __rsub__(self, other: object) -> Interval:
        if _is_real_scalar(other):
            v = _validate_finite_float(other, "scalar")
            return Interval(v - self.hi, v - self.lo)
        return NotImplemented

    def __mul__(self, other: object) -> Interval:
        if isinstance(other, Interval):
            return interval_mul(self, other)
        if _is_real_scalar(other):
            return interval_scale(_validate_finite_float(other, "scalar"), self)
        return NotImplemented

    def __rmul__(self, other: object) -> Interval:
        return self.__mul__(other)

    def __truediv__(self, other: object) -> Interval:
        if isinstance(other, Interval):
            return interval_div_pos(self, other)
        if _is_real_scalar(other):
            s = _validate_finite_float(other, "divisor")
            if s == 0.0:
                raise ValueError("Cannot divide an interval by zero.")
            if s > 0.0:
                lo = self.lo / s
                hi = self.hi / s
            else:
                lo = self.hi / s
                hi = self.lo / s
            return Interval(lo, max(lo, hi))
        return NotImplemented


def interval_add(
    a: Interval,
    b: Interval,
    *,
    op_counter: OpCounterLike | None = None,
) -> Interval:
    """Compute ``[a.lo + b.lo, a.hi + b.hi]``."""
    lo = a.lo + b.lo
    hi = a.hi + b.hi
    _record_ops(op_counter, flops=2)
    return Interval(lo, max(lo, hi))


def interval_sub(
    a: Interval,
    b: Interval,
    *,
    op_counter: OpCounterLike | None = None,
) -> Interval:
    """Compute ``[a.lo - b.hi, a.hi - b.lo]``."""
    lo = a.lo - b.hi
    hi = a.hi - b.lo
    _record_ops(op_counter, flops=2)
    return Interval(lo, max(lo, hi))


def interval_scale(
    scalar: float,
    a: Interval,
    *,
    op_counter: OpCounterLike | None = None,
) -> Interval:
    """Compute exact scalar-interval product ``scalar * [a.lo, a.hi]``."""
    s = _validate_finite_float(scalar, "scalar")
    _record_ops(op_counter, flops=2, comparisons=1)
    if s >= 0.0:
        lo = s * a.lo
        hi = s * a.hi
    else:
        lo = s * a.hi
        hi = s * a.lo
    return Interval(lo, max(lo, hi))


def interval_mul(
    a: Interval,
    b: Interval,
    *,
    op_counter: OpCounterLike | None = None,
) -> Interval:
    """Compute exact general interval product via 4-corner extrema."""
    p1 = a.lo * b.lo
    p2 = a.lo * b.hi
    p3 = a.hi * b.lo
    p4 = a.hi * b.hi
    lo = min(p1, p2, p3, p4)
    hi = max(p1, p2, p3, p4)
    _record_ops(op_counter, flops=4, comparisons=6)
    return Interval(lo, hi)


def interval_mul_nonneg(
    a: Interval,
    b: Interval,
    *,
    op_counter: OpCounterLike | None = None,
) -> Interval:
    """Compute sign-split product ``a * b`` for non-negative ``b`` (``0 <= b.lo <= b.hi``)."""
    if b.lo < 0.0:
        raise ValueError(
            f"interval_mul_nonneg requires non-negative right factor (b.lo >= 0), got {b!r}."
        )
    lo = a.lo * b.lo if a.lo >= 0.0 else a.lo * b.hi
    hi = a.hi * b.hi if a.hi >= 0.0 else a.hi * b.lo
    _record_ops(op_counter, flops=2, comparisons=2)
    return Interval(lo, max(lo, hi))


def interval_div_pos(
    a: Interval,
    b: Interval,
    *,
    op_counter: OpCounterLike | None = None,
) -> Interval:
    """Compute exact interval quotient ``a / b`` for strictly positive ``b`` (``0 < b.lo``)."""
    if b.lo <= 0.0:
        raise ValueError(
            f"Positive-denominator division requires b.lo > 0, got denominator {b!r}."
        )
    lo = a.lo / b.hi if a.lo >= 0.0 else a.lo / b.lo
    hi = a.hi / b.lo if a.hi >= 0.0 else a.hi / b.hi
    _record_ops(op_counter, flops=2, comparisons=2)
    return Interval(lo, max(lo, hi))


def interval_sq(
    a: Interval,
    *,
    op_counter: OpCounterLike | None = None,
) -> Interval:
    """Compute exact unary square ``sq([a.lo, a.hi])`` (Section 2.1)."""
    if a.lo >= 0.0:
        lo = a.lo * a.lo
        hi = a.hi * a.hi
        _record_ops(op_counter, flops=2, comparisons=1)
        return Interval(lo, max(lo, hi))
    if a.hi <= 0.0:
        lo = a.hi * a.hi
        hi = a.lo * a.lo
        _record_ops(op_counter, flops=2, comparisons=2)
        return Interval(lo, max(lo, hi))
    sq_lo = a.lo * a.lo
    sq_hi = a.hi * a.hi
    _record_ops(op_counter, flops=2, comparisons=3)
    return Interval(0.0, sq_lo if sq_lo >= sq_hi else sq_hi)


def interval_cube(
    a: Interval,
    *,
    op_counter: OpCounterLike | None = None,
) -> Interval:
    """Compute exact unary cube ``[a.lo^3, a.hi^3]`` (Section 2.1)."""
    lo = (a.lo * a.lo) * a.lo
    hi = (a.hi * a.hi) * a.hi
    _record_ops(op_counter, flops=4)
    return Interval(lo, max(lo, hi))


def interval_abs(
    a: Interval,
    *,
    op_counter: OpCounterLike | None = None,
) -> Interval:
    """Compute exact interval absolute value ``abs([a.lo, a.hi])`` (Section 3.2)."""
    if a.lo >= 0.0:
        _record_ops(op_counter, comparisons=1)
        return a
    if a.hi <= 0.0:
        _record_ops(op_counter, comparisons=2)
        return Interval(-a.hi, -a.lo)
    neg_lo = -a.lo
    _record_ops(op_counter, comparisons=3)
    return Interval(0.0, neg_lo if neg_lo >= a.hi else a.hi)


def interval_pow_pos(
    a: Interval,
    exponent: float,
    *,
    op_counter: OpCounterLike | None = None,
) -> Interval:
    """Compute exact monotone power ``[a.lo^gamma, a.hi^gamma]`` for ``a.lo >= 0, gamma > 0``."""
    gamma = _validate_finite_float(exponent, "exponent")
    if gamma <= 0.0:
        raise ValueError(f"exponent must be strictly positive, got {exponent!r}.")
    if a.lo < 0.0:
        raise ValueError(f"interval_pow_pos requires a.lo >= 0, got {a!r}.")
    try:
        lo = a.lo**gamma
        hi = a.hi**gamma
    except OverflowError as exc:
        raise ValueError(
            f"interval_pow_pos result must be finite, got overflow for {a!r} ** {gamma!r}."
        ) from exc
    _record_ops(op_counter, flops=2)
    return Interval(lo, max(lo, hi))


def clamp_nonneg(
    a: Interval,
    *,
    op_counter: OpCounterLike | None = None,
) -> Interval:
    """Clamp both endpoints of ``a`` to ``[0, inf)`` preventing ``[0, -eps]`` inversion."""
    lo = 0.0 if a.lo < 0.0 else a.lo
    hi = lo if a.hi < lo else a.hi
    _record_ops(op_counter, comparisons=2)
    return Interval(lo, hi)


def intersect_clamp(
    prev: Interval,
    curr: Interval,
    *,
    op_counter: OpCounterLike | None = None,
) -> Interval:
    """Apply Section 4.1 ``O(1)`` running monotonic intersection clamping.

    Computes:
        ``L_{t+1} = min(U_t, max(L_t, L_hat_{t+1}))``
        ``U_{t+1} = max(L_{t+1}, min(U_t, U_hat_{t+1}))``
    guaranteeing ``prev.lo <= L_{t+1} <= U_{t+1} <= prev.hi`` even under 1-ULP
    floating-point non-associativity.
    """
    lo_cand = prev.lo if prev.lo >= curr.lo else curr.lo
    lo = prev.hi if prev.hi <= lo_cand else lo_cand
    hi_cand = prev.hi if prev.hi <= curr.hi else curr.hi
    hi = lo if lo >= hi_cand else hi_cand
    _record_ops(op_counter, comparisons=4)
    return Interval(lo, hi)


def interval_tolerance(
    lo: float,
    hi: float,
    base_tol: float = DEFAULT_FUZZ_TOLERANCE,
) -> float:
    """Section 5.4 tolerance ``tau_eff(L, U) = base_tol * max(1, |L|, |U|)``."""
    return base_tol * max(1.0, abs(lo), abs(hi))


def central_moment_tolerance(
    lo: float,
    hi: float,
    m00_upper: float,
    height: int,
    width: int,
    order: int,
    base_tol: float = DEFAULT_FUZZ_TOLERANCE,
) -> float:
    """Section 5.4 tolerance for unnormalized central moments ``mu_pq``."""
    scale = m00_upper * (float(max(width, height)) ** order)
    return base_tol * max(1.0, abs(lo), abs(hi), scale)


# ---------------------------------------------------------------------------
# Stage 2: Input Validation & Dual-Backend Mask Extraction
# ---------------------------------------------------------------------------


def _is_sequence_container(obj: Any) -> bool:
    return isinstance(obj, Sequence) and not isinstance(obj, (str, bytes, bytearray))


def _coerce_2d_numpy(arr_like: Any, name: str) -> Any:
    assert np is not None
    if isinstance(arr_like, (str, bytes, bytearray)):
        raise ValueError(f"{name} must be a 2D numeric array, not str/bytes.")
    if isinstance(arr_like, np.ndarray):
        arr = arr_like
    elif hasattr(arr_like, "__array__"):
        arr = np.asarray(arr_like)
    else:
        raw = arr_like.tolist() if hasattr(arr_like, "tolist") else arr_like
        if not _is_sequence_container(raw):
            raise ValueError(f"{name} must be a 2D array-like, got {type(arr_like).__name__!r}.")
        try:
            arr = np.asarray(raw)
        except ValueError as exc:
            raise ValueError(f"{name} is ragged or inhomogeneous: {exc}") from exc

    if arr.ndim != 2:
        raise ValueError(f"{name} must be 2D (H, W), got shape {arr.shape}.")
    if arr.shape[0] <= 0 or arr.shape[1] <= 0:
        raise ValueError(f"{name} dimensions must be positive, got shape {arr.shape}.")
    if arr.dtype.kind not in {"b", "i", "u", "f"}:
        raise ValueError(f"{name} must be numeric/boolean, got dtype {arr.dtype!r}.")
    out = np.ascontiguousarray(arr, dtype=np.float64)
    if not bool(np.all(np.isfinite(out))):
        raise ValueError(f"{name} contains non-finite (NaN/Inf) entries.")
    return out


def _coerce_2d_stdlib(arr_like: Any, name: str) -> tuple[array.array, int, int]:
    if isinstance(arr_like, (str, bytes, bytearray)):
        raise ValueError(f"{name} must be a 2D numeric array, not str/bytes.")

    # Fast path for Float2DArray or compatible buffer-backed 2D objects.
    raw_buf = getattr(arr_like, "_data", None)
    raw_shape = getattr(arr_like, "shape", None)
    if (
        isinstance(raw_buf, array.array)
        and raw_buf.typecode == "d"
        and isinstance(raw_shape, tuple)
        and len(raw_shape) == 2
    ):
        height, width = int(raw_shape[0]), int(raw_shape[1])
        if height <= 0 or width <= 0:
            raise ValueError(f"{name} dimensions must be positive, got shape {raw_shape}.")
        if len(raw_buf) != height * width:
            raise ValueError(
                f"{name} buffer length {len(raw_buf)} does not match shape {raw_shape}."
            )
        for v in raw_buf:
            if not math.isfinite(v):
                raise ValueError(f"{name} contains non-finite value {v!r}.")
        return raw_buf, height, width

    raw_grid = arr_like.tolist() if hasattr(arr_like, "tolist") else arr_like
    if not _is_sequence_container(raw_grid) or len(raw_grid) == 0:
        raise ValueError(f"{name} must be a non-empty 2D (H, W) sequence.")

    height = len(raw_grid)
    first_row = raw_grid[0]
    if not _is_sequence_container(first_row) or len(first_row) == 0:
        raise ValueError(f"{name} rows must be non-empty sequences.")
    width = len(first_row)

    buf = array.array("d", [0.0] * (height * width))
    dst = 0
    for row in raw_grid:
        if not _is_sequence_container(row) or len(row) != width:
            raise ValueError(f"{name} has ragged rows.")
        for cell in row:
            if _is_sequence_container(cell):
                raise ValueError(f"{name} must be 2D, found nested sequence inside cell.")
            if isinstance(cell, bool):
                fval = 1.0 if cell else 0.0
            elif isinstance(cell, (int, float)):
                fval = float(cell)
                if not math.isfinite(fval):
                    raise ValueError(f"{name} contains non-finite value {cell!r}.")
            else:
                raise ValueError(
                    f"{name} contains unsupported element type {type(cell).__name__!r}: {cell!r}."
                )
            buf[dst] = fval
            dst += 1
    return buf, height, width


def _resolve_mask_or_bounds(
    mask_or_b_minus: Any,
    b_plus: Any | None = None,
) -> tuple[Any, Any, float | None]:
    """Unpack either a ``BoundedMask`` or an explicit ``(b_minus, b_plus)`` pair."""
    if b_plus is None:
        if hasattr(mask_or_b_minus, "b_minus") and hasattr(mask_or_b_minus, "b_plus"):
            eps_attr = getattr(mask_or_b_minus, "epsilon_m00", None)
            eps_val = float(eps_attr) if eps_attr is not None else None
            return mask_or_b_minus.b_minus, mask_or_b_minus.b_plus, eps_val
        raise ValueError(
            "Expected either a BoundedMask object (with b_minus and b_plus) "
            "or both b_minus and b_plus 2D arrays."
        )
    return mask_or_b_minus, b_plus, None


def _extract_bounds_pair(
    mask_or_b_minus: Any,
    b_plus: Any | None = None,
    *,
    op_counter: OpCounterLike | None = None,
) -> tuple[Any, Any, int, int, float | None]:
    """Validate and extract ``(b_minus, b_plus, height, width, mask_epsilon)``."""
    raw_lo, raw_hi, mask_eps = _resolve_mask_or_bounds(mask_or_b_minus, b_plus)

    if np is not None:
        lo_arr = _coerce_2d_numpy(raw_lo, "b_minus")
        hi_arr = _coerce_2d_numpy(raw_hi, "b_plus")
        if lo_arr.shape != hi_arr.shape:
            raise ValueError(
                f"b_minus shape {lo_arr.shape} does not match b_plus shape {hi_arr.shape}."
            )
        height, width = int(lo_arr.shape[0]), int(lo_arr.shape[1])
        n_px = height * width
        if bool(np.any(lo_arr < 0.0)) or bool(np.any(hi_arr > 1.0)):
            raise ValueError("Membership bounds must satisfy 0 <= B^- <= B^+ <= 1 everywhere.")
        if bool(np.any(lo_arr > hi_arr)):
            raise ValueError("Invalid pixel interval: found pixel with B^-(y, x) > B^+(y, x).")
        _record_ops(op_counter, comparisons=3 * n_px, memory_reads=2 * n_px)
        return lo_arr, hi_arr, height, width, mask_eps

    lo_buf, h_lo, w_lo = _coerce_2d_stdlib(raw_lo, "b_minus")
    hi_buf, h_hi, w_hi = _coerce_2d_stdlib(raw_hi, "b_plus")
    if (h_lo, w_lo) != (h_hi, w_hi):
        raise ValueError(
            f"b_minus shape {(h_lo, w_lo)} does not match b_plus shape {(h_hi, w_hi)}."
        )
    height, width = h_lo, w_lo
    n_px = height * width
    for idx in range(n_px):
        lv = lo_buf[idx]
        hv = hi_buf[idx]
        if lv < 0.0 or hv > 1.0:
            raise ValueError("Membership bounds must satisfy 0 <= B^- <= B^+ <= 1 everywhere.")
        if lv > hv:
            raise ValueError("Invalid pixel interval: found pixel with B^-(y, x) > B^+(y, x).")
    _record_ops(op_counter, comparisons=3 * n_px, memory_reads=2 * n_px)
    return lo_buf, hi_buf, height, width, mask_eps


# ---------------------------------------------------------------------------
# Stage 3: Exact Raw Moments (p + q <= 3), Marginals & Coupled Centroids
# ---------------------------------------------------------------------------


def _raw_moments_single_numpy(arr: Any) -> dict[tuple[int, int], float]:
    assert np is not None
    height, width = int(arr.shape[0]), int(arr.shape[1])
    x = np.arange(width, dtype=np.float64)
    x2 = x * x
    x3 = x2 * x
    y = np.arange(height, dtype=np.float64)
    y2 = y * y
    y3 = y2 * y

    s0 = arr.sum(axis=1)
    s1 = arr @ x
    s2 = arr @ x2
    s3 = arr @ x3

    return {
        (0, 0): float(s0.sum()),
        (1, 0): float(s1.sum()),
        (0, 1): float(s0 @ y),
        (2, 0): float(s2.sum()),
        (1, 1): float(s1 @ y),
        (0, 2): float(s0 @ y2),
        (3, 0): float(s3.sum()),
        (2, 1): float(s2 @ y),
        (1, 2): float(s1 @ y2),
        (0, 3): float(s0 @ y3),
    }


def _raw_moments_single_stdlib(
    buf: array.array,
    height: int,
    width: int,
) -> dict[tuple[int, int], float]:
    x_vals = [float(x) for x in range(width)]
    x2_vals = [xv * xv for xv in x_vals]
    x3_vals = [x2 * xv for x2, xv in zip(x2_vals, x_vals, strict=True)]

    m00 = 0.0
    m10 = 0.0
    m01 = 0.0
    m20 = 0.0
    m11 = 0.0
    m02 = 0.0
    m30 = 0.0
    m21 = 0.0
    m12 = 0.0
    m03 = 0.0

    for y in range(height):
        row_base = y * width
        s0 = 0.0
        s1 = 0.0
        s2 = 0.0
        s3 = 0.0
        for x in range(width):
            v = buf[row_base + x]
            s0 += v
            s1 += x_vals[x] * v
            s2 += x2_vals[x] * v
            s3 += x3_vals[x] * v
        yf = float(y)
        y2 = yf * yf
        y3 = y2 * yf
        m00 += s0
        m10 += s1
        m20 += s2
        m30 += s3
        m01 += yf * s0
        m11 += yf * s1
        m21 += yf * s2
        m02 += y2 * s0
        m12 += y2 * s1
        m03 += y3 * s0

    return {
        (0, 0): m00,
        (1, 0): m10,
        (0, 1): m01,
        (2, 0): m20,
        (1, 1): m11,
        (0, 2): m02,
        (3, 0): m30,
        (2, 1): m21,
        (1, 2): m12,
        (0, 3): m03,
    }


def _compute_raw_moments_from_extracted(
    lo_data: Any,
    hi_data: Any,
    height: int,
    width: int,
    op_counter: OpCounterLike | None,
) -> dict[tuple[int, int], Interval]:
    if np is not None:
        m_lo = _raw_moments_single_numpy(lo_data)
        m_hi = _raw_moments_single_numpy(hi_data)
    else:
        m_lo = _raw_moments_single_stdlib(lo_data, height, width)
        m_hi = _raw_moments_single_stdlib(hi_data, height, width)

    n_px = height * width
    _record_ops(
        op_counter,
        flops=2 * (7 * n_px + 16 * height) + 2 * width + 2 * height,
        int_ops=2 * n_px,
        comparisons=len(RAW_MOMENT_ORDERS),
        memory_reads=2 * n_px,
        memory_writes=2 * len(RAW_MOMENT_ORDERS),
    )

    out: dict[tuple[int, int], Interval] = {}
    for key in RAW_MOMENT_ORDERS:
        lv = m_lo[key]
        hv = m_hi[key]
        out[key] = Interval(lv, lv if hv < lv else hv)
    return out


def compute_raw_moments(
    mask_or_b_minus: Any,
    b_plus: Any | None = None,
    *,
    op_counter: OpCounterLike | None = None,
) -> dict[tuple[int, int], Interval]:
    """Compute exact raw moment intervals ``[M_pq^-, M_pq^+]`` for ``p + q <= 3``.

    Implements Proposition 2.1 of ``docs/UBAMA_MATH.md``. Accepts either a
    ``BoundedMask`` object or a pair of 2D arrays ``(b_minus, b_plus)``.
    """
    lo_data, hi_data, height, width, _ = _extract_bounds_pair(
        mask_or_b_minus, b_plus, op_counter=op_counter
    )
    return _compute_raw_moments_from_extracted(lo_data, hi_data, height, width, op_counter)


def _compute_marginals_from_extracted(
    lo_data: Any,
    hi_data: Any,
    height: int,
    width: int,
    op_counter: OpCounterLike | None,
) -> tuple[list[float], list[float]]:
    n_px = height * width
    if np is not None:
        diff = hi_data - lo_data
        w_x_raw = diff.sum(axis=0).tolist()
        h_y_raw = diff.sum(axis=1).tolist()
        w_x = [0.0 if v < 0.0 else float(v) for v in w_x_raw]
        h_y = [0.0 if v < 0.0 else float(v) for v in h_y_raw]
    else:
        w_x = [0.0] * width
        h_y = [0.0] * height
        for y in range(height):
            row_base = y * width
            row_acc = 0.0
            for x in range(width):
                w_val = hi_data[row_base + x] - lo_data[row_base + x]
                row_acc += w_val
                w_x[x] += w_val
            h_y[y] = 0.0 if row_acc < 0.0 else row_acc
        for x in range(width):
            if w_x[x] < 0.0:
                w_x[x] = 0.0

    _record_ops(
        op_counter,
        flops=3 * n_px,
        int_ops=n_px,
        comparisons=width + height,
        memory_reads=2 * n_px,
        memory_writes=width + height,
    )
    return w_x, h_y


def compute_uncertainty_marginals(
    mask_or_b_minus: Any,
    b_plus: Any | None = None,
    *,
    op_counter: OpCounterLike | None = None,
) -> tuple[list[float], list[float]]:
    """Compute 1D column/row uncertainty capacities ``(W_x, H_y)`` (Section 2.3)."""
    lo_data, hi_data, height, width, _ = _extract_bounds_pair(
        mask_or_b_minus, b_plus, op_counter=op_counter
    )
    return _compute_marginals_from_extracted(lo_data, hi_data, height, width, op_counter)


def compute_naive_centroid_bounds(
    raw_moments: dict[tuple[int, int], Interval],
    *,
    epsilon_m00: float = EPSILON_M00,
    op_counter: OpCounterLike | None = None,
) -> tuple[Interval, Interval]:
    """Compute decoupled (naive interval division) centroid enclosure (Section 2.3).

    Provided as an analytical baseline for verifying Theorem 2.2 strict domination.
    Raises ``ValueError`` if ``M_00^- <= epsilon_m00`` (never divides by zero).
    """
    eps = _validate_non_negative_float(epsilon_m00, "epsilon_m00")
    m00 = raw_moments[(0, 0)]
    m10 = raw_moments[(1, 0)]
    m01 = raw_moments[(0, 1)]
    _record_ops(op_counter, comparisons=1)
    if m00.lo <= eps:
        raise ValueError(
            f"Degenerate mask mass: M_00^-={m00.lo!r} <= epsilon_m00={eps!r}; "
            "centroid is undefined."
        )
    x_naive = interval_div_pos(m10, m00, op_counter=op_counter)
    y_naive = interval_div_pos(m01, m00, op_counter=op_counter)
    return x_naive, y_naive


def _coupled_1d_centroid(
    m_mass_lo: float,
    m_first_lo: float,
    slack: Sequence[float],
) -> Interval:
    """Solve exact 1D linear-fractional centroid extrema via prefix/suffix scans."""
    length = len(slack)
    if length <= 0:
        raise ValueError("Uncertainty marginal array must be non-empty.")

    # Prefix scan (t = 0 .. length): exact lower bound min_t lambda^-(t).
    num = m_first_lo
    den = m_mass_lo
    best_min = num / den
    for idx in range(length):
        w_i = slack[idx]
        num += float(idx) * w_i
        den += w_i
        ratio = num / den
        if ratio < best_min:
            best_min = ratio

    # Suffix scan (s = length .. 0): exact upper bound max_s lambda^+(s).
    num = m_first_lo
    den = m_mass_lo
    best_max = num / den
    for idx in range(length - 1, -1, -1):
        w_i = slack[idx]
        num += float(idx) * w_i
        den += w_i
        ratio = num / den
        if ratio > best_max:
            best_max = ratio

    max_coord = float(length - 1)
    lo = min(max_coord, max(0.0, best_min))
    hi = max(lo, min(max_coord, best_max))
    return Interval(lo, hi)


def _compute_coupled_centroid_unchecked(
    m00_lo: float,
    m10_lo: float,
    m01_lo: float,
    w_x: Sequence[float],
    h_y: Sequence[float],
    op_counter: OpCounterLike | None,
) -> tuple[Interval, Interval]:
    width = len(w_x)
    height = len(h_y)
    x_bar = _coupled_1d_centroid(m00_lo, m10_lo, w_x)
    y_bar = _coupled_1d_centroid(m00_lo, m01_lo, h_y)
    _record_ops(
        op_counter,
        flops=8 * (width + height) + 4,
        int_ops=2 * (width + height),
        comparisons=2 * (width + height) + 12,
        memory_reads=2 * (width + height),
        memory_writes=4,
    )
    return x_bar, y_bar


def compute_coupled_centroid_bounds(
    m00_lower: float,
    m10_lower: float,
    m01_lower: float,
    w_x: Sequence[float],
    h_y: Sequence[float],
    *,
    epsilon_m00: float = EPSILON_M00,
    op_counter: OpCounterLike | None = None,
) -> tuple[Interval, Interval]:
    """Compute exact coupled fractional-programming centroid bounds (Theorem 2.2).

    Runs in ``O(W + H)`` without sorting and strictly dominates decoupled interval
    division whenever uncertain pixels span positive coordinates. Raises
    ``ValueError`` when ``m00_lower <= epsilon_m00``.
    """
    m00_lo = _validate_finite_float(m00_lower, "m00_lower")
    m10_lo = _validate_non_negative_float(m10_lower, "m10_lower")
    m01_lo = _validate_non_negative_float(m01_lower, "m01_lower")
    eps = _validate_non_negative_float(epsilon_m00, "epsilon_m00")

    _record_ops(op_counter, comparisons=1)
    if m00_lo <= eps:
        raise ValueError(
            f"Degenerate mask mass: M_00^-={m00_lo!r} <= epsilon_m00={eps!r}; "
            "centroid is undefined."
        )

    width = len(w_x)
    height = len(h_y)
    if width <= 0 or height <= 0:
        raise ValueError(
            f"Uncertainty marginals must be non-empty, got len(W_x)={width}, len(H_y)={height}."
        )
    w_clean = [_validate_non_negative_float(v, "w_x") for v in w_x]
    h_clean = [_validate_non_negative_float(v, "h_y") for v in h_y]
    return _compute_coupled_centroid_unchecked(m00_lo, m10_lo, m01_lo, w_clean, h_clean, op_counter)


# ---------------------------------------------------------------------------
# Stage 4: Reference-Shifted (I_ref) & Pixel-Level (I_pix) Central Moments
# ---------------------------------------------------------------------------


def _shifted_moments_numpy(
    lo_arr: Any,
    hi_arr: Any,
    x_ref: float,
    y_ref: float,
) -> dict[tuple[int, int], Interval]:
    assert np is not None
    height, width = int(lo_arr.shape[0]), int(lo_arr.shape[1])

    tx = np.arange(width, dtype=np.float64) - x_ref
    tx2 = tx * tx
    tx3 = tx2 * tx
    tx_pos = np.where(tx >= 0.0, tx, 0.0)
    tx_neg = np.where(tx < 0.0, tx, 0.0)
    tx3_pos = np.where(tx >= 0.0, tx3, 0.0)
    tx3_neg = np.where(tx < 0.0, tx3, 0.0)

    ty = np.arange(height, dtype=np.float64) - y_ref
    ty2 = ty * ty
    ty3 = ty2 * ty
    ty_pos = np.where(ty >= 0.0, ty, 0.0)
    ty_neg = np.where(ty < 0.0, ty, 0.0)
    ty3_pos = np.where(ty >= 0.0, ty3, 0.0)
    ty3_neg = np.where(ty < 0.0, ty3, 0.0)

    r_lo = lo_arr.sum(axis=1)
    r_hi = hi_arr.sum(axis=1)
    c_lo = lo_arr.sum(axis=0)
    c_hi = hi_arr.sum(axis=0)

    q_lo = lo_arr @ tx2
    q_hi = hi_arr @ tx2
    p_lo = (lo_arr @ tx_pos) + (hi_arr @ tx_neg)
    p_hi = (hi_arr @ tx_pos) + (lo_arr @ tx_neg)

    raw_pairs: dict[tuple[int, int], tuple[float, float]] = {
        (2, 0): (float(q_lo.sum()), float(q_hi.sum())),
        (0, 2): (float(ty2 @ r_lo), float(ty2 @ r_hi)),
        (1, 1): (
            float((ty_pos @ p_lo) + (ty_neg @ p_hi)),
            float((ty_pos @ p_hi) + (ty_neg @ p_lo)),
        ),
        (3, 0): (
            float((tx3_pos @ c_lo) + (tx3_neg @ c_hi)),
            float((tx3_pos @ c_hi) + (tx3_neg @ c_lo)),
        ),
        (0, 3): (
            float((ty3_pos @ r_lo) + (ty3_neg @ r_hi)),
            float((ty3_pos @ r_hi) + (ty3_neg @ r_lo)),
        ),
        (2, 1): (
            float((ty_pos @ q_lo) + (ty_neg @ q_hi)),
            float((ty_pos @ q_hi) + (ty_neg @ q_lo)),
        ),
        (1, 2): (float(ty2 @ p_lo), float(ty2 @ p_hi)),
    }
    return {
        key: Interval(lv, lv if hv < lv else hv) for key, (lv, hv) in raw_pairs.items()
    }


def _shifted_moments_stdlib(
    lo_buf: array.array,
    hi_buf: array.array,
    height: int,
    width: int,
    x_ref: float,
    y_ref: float,
) -> dict[tuple[int, int], Interval]:
    tx = [float(x) - x_ref for x in range(width)]
    tx2 = [v * v for v in tx]
    tx3 = [v2 * v for v2, v in zip(tx2, tx, strict=True)]

    c_lo = [0.0] * width
    c_hi = [0.0] * width

    m20_lo = 0.0
    m20_hi = 0.0
    m02_lo = 0.0
    m02_hi = 0.0
    m11_lo = 0.0
    m11_hi = 0.0
    m03_lo = 0.0
    m03_hi = 0.0
    m21_lo = 0.0
    m21_hi = 0.0
    m12_lo = 0.0
    m12_hi = 0.0

    for y in range(height):
        row_base = y * width
        r_lo = 0.0
        r_hi = 0.0
        q_lo = 0.0
        q_hi = 0.0
        p_lo = 0.0
        p_hi = 0.0
        for x in range(width):
            bl = lo_buf[row_base + x]
            bh = hi_buf[row_base + x]
            r_lo += bl
            r_hi += bh
            c_lo[x] += bl
            c_hi[x] += bh
            t2 = tx2[x]
            q_lo += t2 * bl
            q_hi += t2 * bh
            t1 = tx[x]
            if t1 >= 0.0:
                p_lo += t1 * bl
                p_hi += t1 * bh
            else:
                p_lo += t1 * bh
                p_hi += t1 * bl

        ty = float(y) - y_ref
        ty2 = ty * ty
        ty3 = ty2 * ty

        m20_lo += q_lo
        m20_hi += q_hi
        m02_lo += ty2 * r_lo
        m02_hi += ty2 * r_hi
        m12_lo += ty2 * p_lo
        m12_hi += ty2 * p_hi
        if ty >= 0.0:
            m11_lo += ty * p_lo
            m11_hi += ty * p_hi
            m03_lo += ty3 * r_lo
            m03_hi += ty3 * r_hi
            m21_lo += ty * q_lo
            m21_hi += ty * q_hi
        else:
            m11_lo += ty * p_hi
            m11_hi += ty * p_lo
            m03_lo += ty3 * r_hi
            m03_hi += ty3 * r_lo
            m21_lo += ty * q_hi
            m21_hi += ty * q_lo

    m30_lo = 0.0
    m30_hi = 0.0
    for x in range(width):
        t3 = tx3[x]
        if tx[x] >= 0.0:
            m30_lo += t3 * c_lo[x]
            m30_hi += t3 * c_hi[x]
        else:
            m30_lo += t3 * c_hi[x]
            m30_hi += t3 * c_lo[x]

    raw_pairs: dict[tuple[int, int], tuple[float, float]] = {
        (2, 0): (m20_lo, m20_hi),
        (0, 2): (m02_lo, m02_hi),
        (1, 1): (m11_lo, m11_hi),
        (3, 0): (m30_lo, m30_hi),
        (0, 3): (m03_lo, m03_hi),
        (2, 1): (m21_lo, m21_hi),
        (1, 2): (m12_lo, m12_hi),
    }
    return {
        key: Interval(lv, lv if hv < lv else hv) for key, (lv, hv) in raw_pairs.items()
    }


def _compute_shifted_moments_from_extracted(
    lo_data: Any,
    hi_data: Any,
    height: int,
    width: int,
    x_ref: float,
    y_ref: float,
    op_counter: OpCounterLike | None,
) -> dict[tuple[int, int], Interval]:
    if np is not None:
        out = _shifted_moments_numpy(lo_data, hi_data, x_ref, y_ref)
    else:
        out = _shifted_moments_stdlib(lo_data, hi_data, height, width, x_ref, y_ref)

    n_px = height * width
    _record_ops(
        op_counter,
        flops=12 * n_px + 25 * height + 7 * width,
        int_ops=n_px + height + width,
        comparisons=n_px + height + width + len(CENTRAL_MOMENT_ORDERS),
        memory_reads=2 * n_px,
        memory_writes=2 * len(CENTRAL_MOMENT_ORDERS),
    )
    return out


def compute_shifted_moments(
    mask_or_b_minus: Any,
    b_plus: Any | None = None,
    *,
    x_ref: float,
    y_ref: float,
    op_counter: OpCounterLike | None = None,
) -> dict[tuple[int, int], Interval]:
    """Compute exact reference-shifted moments ``M_tilde_pq`` (Section 2.4).

    Evaluates ``sum(max(c_pq, 0) B^- + min(c_pq, 0) B^+)`` and its upper dual
    for ``c_pq(x, y) = (x - x_ref)^p (y - y_ref)^q`` over all 7 orders
    ``p + q in {2, 3}``.
    """
    xr = _validate_finite_float(x_ref, "x_ref")
    yr = _validate_finite_float(y_ref, "y_ref")
    lo_data, hi_data, height, width, _ = _extract_bounds_pair(
        mask_or_b_minus, b_plus, op_counter=op_counter
    )
    return _compute_shifted_moments_from_extracted(
        lo_data, hi_data, height, width, xr, yr, op_counter
    )


def compute_reference_central_moments(
    m00: Interval,
    shifted_moments: Mapping[tuple[int, int], Interval],
    centroid: tuple[Interval, Interval],
    x_ref: float,
    y_ref: float,
    *,
    op_counter: OpCounterLike | None = None,
) -> dict[tuple[int, int], Interval]:
    """Evaluate fixed-reference central-moment enclosure ``I_ref(mu_pq)`` (Section 2.4).

    Implements the locked default central-moment architecture (``ADR-0001``,
    ``ADR-0005``) using the exact binomial shift identities around ``(x_ref, y_ref)``
    and clamping both endpoints of ``mu_20`` and ``mu_02`` to ``[0, inf)``.
    """
    if m00.lo < 0.0:
        raise ValueError(f"m00 must be non-negative, got {m00!r}.")
    xr = _validate_finite_float(x_ref, "x_ref")
    yr = _validate_finite_float(y_ref, "y_ref")
    x_bar, y_bar = centroid

    dx = Interval(x_bar.lo - xr, x_bar.hi - xr)
    dy = Interval(y_bar.lo - yr, y_bar.hi - yr)
    _record_ops(op_counter, flops=4)

    dx2 = interval_sq(dx, op_counter=op_counter)
    dy2 = interval_sq(dy, op_counter=op_counter)
    dx3 = interval_cube(dx, op_counter=op_counter)
    dy3 = interval_cube(dy, op_counter=op_counter)

    sm20 = shifted_moments[(2, 0)]
    sm02 = shifted_moments[(0, 2)]
    sm11 = shifted_moments[(1, 1)]
    sm30 = shifted_moments[(3, 0)]
    sm03 = shifted_moments[(0, 3)]
    sm21 = shifted_moments[(2, 1)]
    sm12 = shifted_moments[(1, 2)]

    # mu_20 = (M_tilde_20 - sq(dx) *+ M_00) intersect [0, inf)
    mu20 = clamp_nonneg(
        interval_sub(
            sm20,
            interval_mul_nonneg(dx2, m00, op_counter=op_counter),
            op_counter=op_counter,
        ),
        op_counter=op_counter,
    )

    # mu_02 = (M_tilde_02 - sq(dy) *+ M_00) intersect [0, inf)
    mu02 = clamp_nonneg(
        interval_sub(
            sm02,
            interval_mul_nonneg(dy2, m00, op_counter=op_counter),
            op_counter=op_counter,
        ),
        op_counter=op_counter,
    )

    # mu_11 = M_tilde_11 - ((dx * dy) *+ M_00)
    dx_dy = interval_mul(dx, dy, op_counter=op_counter)
    mu11 = interval_sub(
        sm11,
        interval_mul_nonneg(dx_dy, m00, op_counter=op_counter),
        op_counter=op_counter,
    )

    # mu_30 = M_tilde_30 - 3 * (dx * M_tilde_20) + 2 * (cube(dx) *+ M_00)
    dx_sm20 = (
        interval_mul_nonneg(dx, sm20, op_counter=op_counter)
        if sm20.lo >= 0.0
        else interval_mul(dx, sm20, op_counter=op_counter)
    )
    mu30 = interval_add(
        interval_sub(
            sm30,
            interval_scale(3.0, dx_sm20, op_counter=op_counter),
            op_counter=op_counter,
        ),
        interval_scale(
            2.0,
            interval_mul_nonneg(dx3, m00, op_counter=op_counter),
            op_counter=op_counter,
        ),
        op_counter=op_counter,
    )

    # mu_03 = M_tilde_03 - 3 * (dy * M_tilde_02) + 2 * (cube(dy) *+ M_00)
    dy_sm02 = (
        interval_mul_nonneg(dy, sm02, op_counter=op_counter)
        if sm02.lo >= 0.0
        else interval_mul(dy, sm02, op_counter=op_counter)
    )
    mu03 = interval_add(
        interval_sub(
            sm03,
            interval_scale(3.0, dy_sm02, op_counter=op_counter),
            op_counter=op_counter,
        ),
        interval_scale(
            2.0,
            interval_mul_nonneg(dy3, m00, op_counter=op_counter),
            op_counter=op_counter,
        ),
        op_counter=op_counter,
    )

    # mu_21 = M_tilde_21 - 2*(dx * M_tilde_11) - (dy * M_tilde_20) + 2*((dy *+ sq(dx)) *+ M_00)
    dx_sm11 = interval_mul(dx, sm11, op_counter=op_counter)
    dy_sm20 = (
        interval_mul_nonneg(dy, sm20, op_counter=op_counter)
        if sm20.lo >= 0.0
        else interval_mul(dy, sm20, op_counter=op_counter)
    )
    dy_dx2 = interval_mul_nonneg(dy, dx2, op_counter=op_counter)
    mu21 = interval_add(
        interval_sub(
            interval_sub(
                sm21,
                interval_scale(2.0, dx_sm11, op_counter=op_counter),
                op_counter=op_counter,
            ),
            dy_sm20,
            op_counter=op_counter,
        ),
        interval_scale(
            2.0,
            interval_mul_nonneg(dy_dx2, m00, op_counter=op_counter),
            op_counter=op_counter,
        ),
        op_counter=op_counter,
    )

    # mu_12 = M_tilde_12 - 2*(dy * M_tilde_11) - (dx * M_tilde_02) + 2*((dx *+ sq(dy)) *+ M_00)
    dy_sm11 = interval_mul(dy, sm11, op_counter=op_counter)
    dx_sm02 = (
        interval_mul_nonneg(dx, sm02, op_counter=op_counter)
        if sm02.lo >= 0.0
        else interval_mul(dx, sm02, op_counter=op_counter)
    )
    dx_dy2 = interval_mul_nonneg(dx, dy2, op_counter=op_counter)
    mu12 = interval_add(
        interval_sub(
            interval_sub(
                sm12,
                interval_scale(2.0, dy_sm11, op_counter=op_counter),
                op_counter=op_counter,
            ),
            dx_sm02,
            op_counter=op_counter,
        ),
        interval_scale(
            2.0,
            interval_mul_nonneg(dx_dy2, m00, op_counter=op_counter),
            op_counter=op_counter,
        ),
        op_counter=op_counter,
    )

    _record_ops(op_counter, memory_reads=18, memory_writes=14)
    return {
        (2, 0): mu20,
        (0, 2): mu02,
        (1, 1): mu11,
        (3, 0): mu30,
        (0, 3): mu03,
        (2, 1): mu21,
        (1, 2): mu12,
    }


def _pixel_central_moments_numpy(
    lo_arr: Any,
    hi_arr: Any,
    x_bar: Interval,
    y_bar: Interval,
) -> dict[tuple[int, int], Interval]:
    assert np is not None
    height, width = int(lo_arr.shape[0]), int(lo_arr.shape[1])

    xs = np.arange(width, dtype=np.float64)
    ys = np.arange(height, dtype=np.float64)
    dx_lo = xs - x_bar.hi
    dx_hi = xs - x_bar.lo
    dy_lo = ys - y_bar.hi
    dy_hi = ys - y_bar.lo

    dx2_lo = np.where(dx_lo >= 0.0, dx_lo * dx_lo, np.where(dx_hi <= 0.0, dx_hi * dx_hi, 0.0))
    dx2_hi = np.maximum(dx_lo * dx_lo, dx_hi * dx_hi)
    dy2_lo = np.where(dy_lo >= 0.0, dy_lo * dy_lo, np.where(dy_hi <= 0.0, dy_hi * dy_hi, 0.0))
    dy2_hi = np.maximum(dy_lo * dy_lo, dy_hi * dy_hi)

    dx3_lo = (dx_lo * dx_lo) * dx_lo
    dx3_hi = (dx_hi * dx_hi) * dx_hi
    dy3_lo = (dy_lo * dy_lo) * dy_lo
    dy3_hi = (dy_hi * dy_hi) * dy_hi

    c_lo = lo_arr.sum(axis=0)
    c_hi = hi_arr.sum(axis=0)
    r_lo = lo_arr.sum(axis=1)
    r_hi = hi_arr.sum(axis=1)

    mu20_lo = float(dx2_lo @ c_lo)
    mu20_hi = float(dx2_hi @ c_hi)
    mu02_lo = float(dy2_lo @ r_lo)
    mu02_hi = float(dy2_hi @ r_hi)

    mu30_lo = float(np.sum(np.where(dx3_lo >= 0.0, dx3_lo * c_lo, dx3_lo * c_hi)))
    mu30_hi = float(np.sum(np.where(dx3_hi >= 0.0, dx3_hi * c_hi, dx3_hi * c_lo)))
    mu03_lo = float(np.sum(np.where(dy3_lo >= 0.0, dy3_lo * r_lo, dy3_lo * r_hi)))
    mu03_hi = float(np.sum(np.where(dy3_hi >= 0.0, dy3_hi * r_hi, dy3_hi * r_lo)))

    # K_21 = Delta_y *+ Delta_x^(2), then *+ [B^-, B^+]
    q_lo_min = lo_arr @ dx2_lo
    q_hi_max = hi_arr @ dx2_hi
    mu21_lo = float(np.sum(np.where(dy_lo >= 0.0, dy_lo * q_lo_min, dy_lo * q_hi_max)))
    mu21_hi = float(np.sum(np.where(dy_hi >= 0.0, dy_hi * q_hi_max, dy_hi * q_lo_min)))

    # K_12 = Delta_x *+ Delta_y^(2), then *+ [B^-, B^+]
    dx_lo_pos = np.where(dx_lo >= 0.0, dx_lo, 0.0)
    dx_lo_neg = np.where(dx_lo < 0.0, dx_lo, 0.0)
    dx_hi_pos = np.where(dx_hi >= 0.0, dx_hi, 0.0)
    dx_hi_neg = np.where(dx_hi < 0.0, dx_hi, 0.0)
    sx_lo_pos = lo_arr @ dx_lo_pos
    sx_lo_neg = hi_arr @ dx_lo_neg
    sx_hi_pos = hi_arr @ dx_hi_pos
    sx_hi_neg = lo_arr @ dx_hi_neg
    mu12_lo = float((dy2_lo @ sx_lo_pos) + (dy2_hi @ sx_lo_neg))
    mu12_hi = float((dy2_hi @ sx_hi_pos) + (dy2_lo @ sx_hi_neg))

    # K_11 = Delta_x * Delta_y, then *+ [B^-, B^+]
    p00 = dy_lo[:, None] * dx_lo[None, :]
    p01 = dy_lo[:, None] * dx_hi[None, :]
    p10 = dy_hi[:, None] * dx_lo[None, :]
    p11 = dy_hi[:, None] * dx_hi[None, :]
    k11_lo = np.minimum(np.minimum(p00, p01), np.minimum(p10, p11))
    k11_hi = np.maximum(np.maximum(p00, p01), np.maximum(p10, p11))
    mu11_lo = float(np.sum(np.where(k11_lo >= 0.0, k11_lo * lo_arr, k11_lo * hi_arr)))
    mu11_hi = float(np.sum(np.where(k11_hi >= 0.0, k11_hi * hi_arr, k11_hi * lo_arr)))

    mu20 = clamp_nonneg(Interval(mu20_lo, max(mu20_lo, mu20_hi)))
    mu02 = clamp_nonneg(Interval(mu02_lo, max(mu02_lo, mu02_hi)))
    return {
        (2, 0): mu20,
        (0, 2): mu02,
        (1, 1): Interval(mu11_lo, max(mu11_lo, mu11_hi)),
        (3, 0): Interval(mu30_lo, max(mu30_lo, mu30_hi)),
        (0, 3): Interval(mu03_lo, max(mu03_lo, mu03_hi)),
        (2, 1): Interval(mu21_lo, max(mu21_lo, mu21_hi)),
        (1, 2): Interval(mu12_lo, max(mu12_lo, mu12_hi)),
    }


def _pixel_central_moments_stdlib(
    lo_buf: array.array,
    hi_buf: array.array,
    height: int,
    width: int,
    x_bar: Interval,
    y_bar: Interval,
) -> dict[tuple[int, int], Interval]:
    dx_lo = [float(x) - x_bar.hi for x in range(width)]
    dx_hi = [float(x) - x_bar.lo for x in range(width)]
    dx2_lo = [0.0] * width
    dx2_hi = [0.0] * width
    dx3_lo = [0.0] * width
    dx3_hi = [0.0] * width
    for x in range(width):
        a = dx_lo[x]
        b = dx_hi[x]
        a2 = a * a
        b2 = b * b
        if a >= 0.0:
            dx2_lo[x], dx2_hi[x] = a2, b2
        elif b <= 0.0:
            dx2_lo[x], dx2_hi[x] = b2, a2
        else:
            dx2_lo[x], dx2_hi[x] = 0.0, (a2 if a2 >= b2 else b2)
        dx3_lo[x] = a2 * a
        dx3_hi[x] = b2 * b

    c_lo = [0.0] * width
    c_hi = [0.0] * width

    mu02_lo = 0.0
    mu02_hi = 0.0
    mu11_lo = 0.0
    mu11_hi = 0.0
    mu03_lo = 0.0
    mu03_hi = 0.0
    mu21_lo = 0.0
    mu21_hi = 0.0
    mu12_lo = 0.0
    mu12_hi = 0.0

    for y in range(height):
        dyl = float(y) - y_bar.hi
        dyh = float(y) - y_bar.lo
        dyl2 = dyl * dyl
        dyh2 = dyh * dyh
        if dyl >= 0.0:
            dy2l, dy2h = dyl2, dyh2
        elif dyh <= 0.0:
            dy2l, dy2h = dyh2, dyl2
        else:
            dy2l, dy2h = 0.0, (dyl2 if dyl2 >= dyh2 else dyh2)
        dy3l = dyl2 * dyl
        dy3h = dyh2 * dyh

        row_base = y * width
        r_lo = 0.0
        r_hi = 0.0
        q_lo_min = 0.0
        q_hi_max = 0.0
        sx_lo_pos = 0.0
        sx_lo_neg = 0.0
        sx_hi_pos = 0.0
        sx_hi_neg = 0.0

        for x in range(width):
            bl = lo_buf[row_base + x]
            bh = hi_buf[row_base + x]
            r_lo += bl
            r_hi += bh
            c_lo[x] += bl
            c_hi[x] += bh

            q_lo_min += dx2_lo[x] * bl
            q_hi_max += dx2_hi[x] * bh

            dxl = dx_lo[x]
            dxh = dx_hi[x]
            if dxl >= 0.0:
                sx_lo_pos += dxl * bl
            else:
                sx_lo_neg += dxl * bh
            if dxh >= 0.0:
                sx_hi_pos += dxh * bh
            else:
                sx_hi_neg += dxh * bl

            p00 = dyl * dxl
            p01 = dyl * dxh
            p10 = dyh * dxl
            p11 = dyh * dxh
            k_lo = min(p00, p01, p10, p11)
            k_hi = max(p00, p01, p10, p11)
            mu11_lo += k_lo * bl if k_lo >= 0.0 else k_lo * bh
            mu11_hi += k_hi * bh if k_hi >= 0.0 else k_hi * bl

        mu02_lo += dy2l * r_lo
        mu02_hi += dy2h * r_hi
        mu03_lo += dy3l * r_lo if dy3l >= 0.0 else dy3l * r_hi
        mu03_hi += dy3h * r_hi if dy3h >= 0.0 else dy3h * r_lo
        mu21_lo += dyl * q_lo_min if dyl >= 0.0 else dyl * q_hi_max
        mu21_hi += dyh * q_hi_max if dyh >= 0.0 else dyh * q_lo_min
        mu12_lo += dy2l * sx_lo_pos + dy2h * sx_lo_neg
        mu12_hi += dy2h * sx_hi_pos + dy2l * sx_hi_neg

    mu20_lo = 0.0
    mu20_hi = 0.0
    mu30_lo = 0.0
    mu30_hi = 0.0
    for x in range(width):
        mu20_lo += dx2_lo[x] * c_lo[x]
        mu20_hi += dx2_hi[x] * c_hi[x]
        d3l = dx3_lo[x]
        d3h = dx3_hi[x]
        mu30_lo += d3l * c_lo[x] if d3l >= 0.0 else d3l * c_hi[x]
        mu30_hi += d3h * c_hi[x] if d3h >= 0.0 else d3h * c_lo[x]

    mu20 = clamp_nonneg(Interval(mu20_lo, max(mu20_lo, mu20_hi)))
    mu02 = clamp_nonneg(Interval(mu02_lo, max(mu02_lo, mu02_hi)))
    return {
        (2, 0): mu20,
        (0, 2): mu02,
        (1, 1): Interval(mu11_lo, max(mu11_lo, mu11_hi)),
        (3, 0): Interval(mu30_lo, max(mu30_lo, mu30_hi)),
        (0, 3): Interval(mu03_lo, max(mu03_lo, mu03_hi)),
        (2, 1): Interval(mu21_lo, max(mu21_lo, mu21_hi)),
        (1, 2): Interval(mu12_lo, max(mu12_lo, mu12_hi)),
    }


def compute_pixel_central_moments(
    mask_or_b_minus: Any,
    b_plus: Any | None = None,
    *,
    centroid: tuple[Interval, Interval],
    op_counter: OpCounterLike | None = None,
) -> dict[tuple[int, int], Interval]:
    """Compute direct pixel-level central-moment enclosure ``I_pix(mu_pq)`` (Section 2.4).

    Optional standalone comparison/verification helper implementing Enclosure A.
    """
    lo_data, hi_data, height, width, _ = _extract_bounds_pair(
        mask_or_b_minus, b_plus, op_counter=op_counter
    )
    x_bar, y_bar = centroid
    if np is not None:
        out = _pixel_central_moments_numpy(lo_data, hi_data, x_bar, y_bar)
    else:
        out = _pixel_central_moments_stdlib(lo_data, hi_data, height, width, x_bar, y_bar)

    n_px = height * width
    _record_ops(
        op_counter,
        flops=20 * n_px + 20 * height + 16 * width,
        int_ops=n_px + height + width,
        comparisons=10 * n_px + 7 * height + 5 * width + 11,
        memory_reads=2 * n_px,
        memory_writes=2 * len(CENTRAL_MOMENT_ORDERS),
    )
    return out


def intersect_central_moments(
    enclosure_a: Mapping[tuple[int, int], Interval],
    enclosure_b: Mapping[tuple[int, int], Interval],
    *,
    op_counter: OpCounterLike | None = None,
) -> dict[tuple[int, int], Interval]:
    """Intersect two sound central-moment enclosures (e.g., ``I_ref & I_pix``)."""
    return {
        key: intersect_clamp(enclosure_a[key], enclosure_b[key], op_counter=op_counter)
        for key in CENTRAL_MOMENT_ORDERS
    }


# ---------------------------------------------------------------------------
# Stage 5: Stateful O(1) Incremental Moment Engine (Section 2.5 & 4.1)
# ---------------------------------------------------------------------------


PixelUpdate = tuple[int, int, float, float, float, float]


def diff_mask_pixels(
    old_mask: BoundedMaskLike,
    new_mask: BoundedMaskLike,
    coords: Iterable[tuple[int, int]],
) -> list[PixelUpdate]:
    """Extract unique ``(x, y, old_lo, old_hi, new_lo, new_hi)`` updates for ``coords``.

    Deduplicates validated ``(x, y)`` coordinates while preserving first-seen
    deterministic order so repeated coordinates never emit duplicate updates.
    """
    height, width = int(old_mask.height), int(old_mask.width)
    if (int(new_mask.height), int(new_mask.width)) != (height, width):
        raise ValueError(
            f"Mask shape mismatch: {(height, width)} vs {(new_mask.height, new_mask.width)}."
        )
    seen_coords: set[tuple[int, int]] = set()
    updates: list[PixelUpdate] = []
    for x_raw, y_raw in coords:
        x = _validate_int_coord(x_raw, width, "x")
        y = _validate_int_coord(y_raw, height, "y")
        coord = (x, y)
        if coord in seen_coords:
            continue
        seen_coords.add(coord)
        old_lo = float(old_mask.b_minus[y, x])
        old_hi = float(old_mask.b_plus[y, x])
        new_lo = float(new_mask.b_minus[y, x])
        new_hi = float(new_mask.b_plus[y, x])
        if new_lo != old_lo or new_hi != old_hi:
            updates.append((x, y, old_lo, old_hi, new_lo, new_hi))
    return updates


class BoundedMomentState:
    """Stateful UBAMA bounded-moment tracker with ``O(1)`` per-pixel updates.

    Maintains raw moments ``M_pq`` (all 10 orders ``p + q <= 3``), 1D uncertainty
    marginals ``W_x, H_y``, fixed reference anchor ``(x_ref, y_ref)`` and area
    ``a_ref``, reference-shifted moments ``M_tilde_pq`` (7 orders ``p + q in {2, 3}``),
    coupled centroid bounds (Theorem 2.2), ``I_ref`` central-moment enclosures,
    degeneracy state (``M_00^- <= epsilon_m00``), and refinement ``step`` counter.

    Supports automatic degenerate mass recovery: if initialized on a degenerate
    mask (``M_00^- <= epsilon_m00``), ``update_pixel`` / ``update_pixels`` keeps
    raw moments and marginals updated and automatically anchors ``(x_ref, y_ref)``,
    ``shifted_moments``, ``centroid``, and ``central_moments`` on the first step
    where ``M_00^- > epsilon_m00``.
    """

    def __init__(
        self,
        *,
        height: int,
        width: int,
        raw_moments: dict[tuple[int, int], Interval],
        W_x: list[float],
        H_y: list[float],
        x_ref: float | None,
        y_ref: float | None,
        a_ref: float | None,
        shifted_moments: dict[tuple[int, int], Interval] | None,
        centroid: tuple[Interval, Interval] | None,
        central_moments: dict[tuple[int, int], Interval] | None,
        is_degenerate: bool,
        step: int = 0,
        epsilon_m00: float = EPSILON_M00,
        _pending_b_minus: array.array | None = None,
        _pending_b_plus: array.array | None = None,
    ) -> None:
        self.height: int = height
        self.width: int = width
        self.epsilon_m00: float = epsilon_m00
        self.raw_moments: dict[tuple[int, int], Interval] = dict(raw_moments)
        self.W_x: list[float] = list(W_x)
        self.H_y: list[float] = list(H_y)
        self.x_ref: float | None = x_ref
        self.y_ref: float | None = y_ref
        self.a_ref: float | None = a_ref
        self.shifted_moments: dict[tuple[int, int], Interval] | None = (
            dict(shifted_moments) if shifted_moments is not None else None
        )
        self.centroid: tuple[Interval, Interval] | None = centroid
        self.central_moments: dict[tuple[int, int], Interval] | None = (
            dict(central_moments) if central_moments is not None else None
        )
        self.is_degenerate: bool = is_degenerate
        self.step: int = step
        self._pending_b_minus: array.array | None = _pending_b_minus
        self._pending_b_plus: array.array | None = _pending_b_plus

    @property
    def shape(self) -> tuple[int, int]:
        """Return ``(height, width)``."""
        return (self.height, self.width)

    @property
    def m00(self) -> Interval:
        """Return zeroth raw moment interval ``[M_00^-, M_00^+]``."""
        return self.raw_moments[(0, 0)]

    @property
    def x_bar(self) -> Interval | None:
        """Return bounded x-centroid interval, or ``None`` when degenerate."""
        return None if self.centroid is None else self.centroid[0]

    @property
    def y_bar(self) -> Interval | None:
        """Return bounded y-centroid interval, or ``None`` when degenerate."""
        return None if self.centroid is None else self.centroid[1]

    @classmethod
    def from_mask(
        cls,
        mask: BoundedMaskLike,
        *,
        epsilon_m00: float | None = None,
        op_counter: OpCounterLike | None = None,
    ) -> BoundedMomentState:
        """Initialize ``BoundedMomentState`` from a ``BoundedMask``."""
        return cls._from_extracted_input(mask, None, epsilon_m00=epsilon_m00, op_counter=op_counter)

    @classmethod
    def from_bounds(
        cls,
        b_minus: Any,
        b_plus: Any,
        *,
        epsilon_m00: float = EPSILON_M00,
        op_counter: OpCounterLike | None = None,
    ) -> BoundedMomentState:
        """Initialize ``BoundedMomentState`` from explicit ``(b_minus, b_plus)`` 2D grids."""
        return cls._from_extracted_input(
            b_minus, b_plus, epsilon_m00=epsilon_m00, op_counter=op_counter
        )

    @classmethod
    def _from_extracted_input(
        cls,
        mask_or_b_minus: Any,
        b_plus: Any | None,
        *,
        epsilon_m00: float | None,
        op_counter: OpCounterLike | None,
    ) -> BoundedMomentState:
        lo_data, hi_data, height, width, mask_eps = _extract_bounds_pair(
            mask_or_b_minus, b_plus, op_counter=op_counter
        )
        eff_eps = _validate_non_negative_float(
            epsilon_m00
            if epsilon_m00 is not None
            else (mask_eps if mask_eps is not None else EPSILON_M00),
            "epsilon_m00",
        )

        raw_moments = _compute_raw_moments_from_extracted(
            lo_data, hi_data, height, width, op_counter
        )
        w_x, h_y = _compute_marginals_from_extracted(lo_data, hi_data, height, width, op_counter)

        m00 = raw_moments[(0, 0)]
        _record_ops(op_counter, comparisons=1)
        if m00.lo <= eff_eps:
            # Retain compact flat buffers ONLY while degenerate so mass recovery can
            # anchor (x_ref, y_ref) and initialize shifted_moments automatically.
            if np is not None:
                pend_lo = array.array("d")
                pend_lo.frombytes(lo_data.tobytes())
                pend_hi = array.array("d")
                pend_hi.frombytes(hi_data.tobytes())
            else:
                pend_lo = array.array("d", lo_data)
                pend_hi = array.array("d", hi_data)
            return cls(
                height=height,
                width=width,
                raw_moments=raw_moments,
                W_x=w_x,
                H_y=h_y,
                x_ref=None,
                y_ref=None,
                a_ref=None,
                shifted_moments=None,
                centroid=None,
                central_moments=None,
                is_degenerate=True,
                step=0,
                epsilon_m00=eff_eps,
                _pending_b_minus=pend_lo,
                _pending_b_plus=pend_hi,
            )

        centroid = _compute_coupled_centroid_unchecked(
            m00.lo,
            raw_moments[(1, 0)].lo,
            raw_moments[(0, 1)].lo,
            w_x,
            h_y,
            op_counter,
        )
        x_ref = centroid[0].midpoint
        y_ref = centroid[1].midpoint
        a_ref = max(1.0, m00.midpoint)
        _record_ops(op_counter, flops=6, comparisons=1)

        shifted_moments = _compute_shifted_moments_from_extracted(
            lo_data, hi_data, height, width, x_ref, y_ref, op_counter
        )
        central_moments = compute_reference_central_moments(
            m00,
            shifted_moments,
            centroid,
            x_ref,
            y_ref,
            op_counter=op_counter,
        )
        return cls(
            height=height,
            width=width,
            raw_moments=raw_moments,
            W_x=w_x,
            H_y=h_y,
            x_ref=x_ref,
            y_ref=y_ref,
            a_ref=a_ref,
            shifted_moments=shifted_moments,
            centroid=centroid,
            central_moments=central_moments,
            is_degenerate=False,
            step=0,
            epsilon_m00=eff_eps,
        )

    def copy(self) -> BoundedMomentState:
        """Return an independent deep copy of this state."""
        return BoundedMomentState(
            height=self.height,
            width=self.width,
            raw_moments=self.raw_moments,
            W_x=self.W_x,
            H_y=self.H_y,
            x_ref=self.x_ref,
            y_ref=self.y_ref,
            a_ref=self.a_ref,
            shifted_moments=self.shifted_moments,
            centroid=self.centroid,
            central_moments=self.central_moments,
            is_degenerate=self.is_degenerate,
            step=self.step,
            epsilon_m00=self.epsilon_m00,
            _pending_b_minus=(
                array.array("d", self._pending_b_minus)
                if self._pending_b_minus is not None
                else None
            ),
            _pending_b_plus=(
                array.array("d", self._pending_b_plus)
                if self._pending_b_plus is not None
                else None
            ),
        )

    def _validate_pixel_update(
        self,
        x: Any,
        y: Any,
        old_lo: Any,
        old_hi: Any,
        new_lo: Any,
        new_hi: Any,
    ) -> PixelUpdate:
        xi = _validate_int_coord(x, self.width, "x")
        yi = _validate_int_coord(y, self.height, "y")
        olo = _validate_finite_float(old_lo, "old_lo")
        ohi = _validate_finite_float(old_hi, "old_hi")
        nlo = _validate_finite_float(new_lo, "new_lo")
        nhi = _validate_finite_float(new_hi, "new_hi")
        if not (0.0 <= olo <= ohi <= 1.0):
            raise ValueError(
                f"Invalid prior pixel bounds [{olo}, {ohi}] at {(xi, yi)}; must lie in [0, 1]."
            )
        if not (0.0 <= nlo <= nhi <= 1.0):
            raise ValueError(
                f"Invalid new pixel bounds [{nlo}, {nhi}] at {(xi, yi)}; must lie in [0, 1]."
            )
        if nlo < olo or nhi > ohi:
            raise ValueError(
                f"Pixel update [{nlo}, {nhi}] at {(xi, yi)} violates refinement partial order "
                f"<= prior [{olo}, {ohi}]."
            )
        return (xi, yi, olo, ohi, nlo, nhi)

    def _accumulate_validated_updates(
        self,
        validated: Sequence[PixelUpdate],
        op_counter: OpCounterLike | None,
    ) -> None:
        """Apply ``O(1)``-per-pixel Section 2.5 raw, marginal, and shifted updates."""
        rm = self.raw_moments
        m00_lo, m00_hi = rm[(0, 0)].lo, rm[(0, 0)].hi
        m10_lo, m10_hi = rm[(1, 0)].lo, rm[(1, 0)].hi
        m01_lo, m01_hi = rm[(0, 1)].lo, rm[(0, 1)].hi
        m20_lo, m20_hi = rm[(2, 0)].lo, rm[(2, 0)].hi
        m11_lo, m11_hi = rm[(1, 1)].lo, rm[(1, 1)].hi
        m02_lo, m02_hi = rm[(0, 2)].lo, rm[(0, 2)].hi
        m30_lo, m30_hi = rm[(3, 0)].lo, rm[(3, 0)].hi
        m21_lo, m21_hi = rm[(2, 1)].lo, rm[(2, 1)].hi
        m12_lo, m12_hi = rm[(1, 2)].lo, rm[(1, 2)].hi
        m03_lo, m03_hi = rm[(0, 3)].lo, rm[(0, 3)].hi

        has_shifted = self.shifted_moments is not None
        if has_shifted:
            assert self.shifted_moments is not None
            assert self.x_ref is not None and self.y_ref is not None
            sm = self.shifted_moments
            sm20_lo, sm20_hi = sm[(2, 0)].lo, sm[(2, 0)].hi
            sm02_lo, sm02_hi = sm[(0, 2)].lo, sm[(0, 2)].hi
            sm11_lo, sm11_hi = sm[(1, 1)].lo, sm[(1, 1)].hi
            sm30_lo, sm30_hi = sm[(3, 0)].lo, sm[(3, 0)].hi
            sm03_lo, sm03_hi = sm[(0, 3)].lo, sm[(0, 3)].hi
            sm21_lo, sm21_hi = sm[(2, 1)].lo, sm[(2, 1)].hi
            sm12_lo, sm12_hi = sm[(1, 2)].lo, sm[(1, 2)].hi
            x_ref = self.x_ref
            y_ref = self.y_ref
        else:
            sm20_lo = sm20_hi = sm02_lo = sm02_hi = 0.0
            sm11_lo = sm11_hi = sm30_lo = sm30_hi = 0.0
            sm03_lo = sm03_hi = sm21_lo = sm21_hi = 0.0
            sm12_lo = sm12_hi = 0.0
            x_ref = 0.0
            y_ref = 0.0

        w_x = self.W_x
        h_y = self.H_y
        pend_lo = self._pending_b_minus
        pend_hi = self._pending_b_plus
        width = self.width
        touched_x: list[int] = []
        touched_y: list[int] = []

        for x, y, old_lo, old_hi, new_lo, new_hi in validated:
            d_lo = new_lo - old_lo  # >= 0
            d_hi = new_hi - old_hi  # <= 0

            # Raw monomials (7 multiplies)
            xf = float(x)
            yf = float(y)
            x2 = xf * xf
            y2 = yf * yf
            xy = xf * yf
            x3 = x2 * xf
            y3 = y2 * yf
            x2y = x2 * yf
            xy2 = xf * y2

            # All 10 raw moment intervals (18 multiplies + 20 adds = 38 flops)
            m00_lo += d_lo
            m00_hi += d_hi
            m10_lo += xf * d_lo
            m10_hi += xf * d_hi
            m01_lo += yf * d_lo
            m01_hi += yf * d_hi
            m20_lo += x2 * d_lo
            m20_hi += x2 * d_hi
            m11_lo += xy * d_lo
            m11_hi += xy * d_hi
            m02_lo += y2 * d_lo
            m02_hi += y2 * d_hi
            m30_lo += x3 * d_lo
            m30_hi += x3 * d_hi
            m21_lo += x2y * d_lo
            m21_hi += x2y * d_hi
            m12_lo += xy2 * d_lo
            m12_hi += xy2 * d_hi
            m03_lo += y3 * d_lo
            m03_hi += y3 * d_hi

            # Marginal slack updates (3 flops)
            dw = d_hi - d_lo
            w_x[x] += dw
            h_y[y] += dw
            touched_x.append(x)
            touched_y.append(y)

            if pend_lo is not None and pend_hi is not None:
                lin = y * width + x
                pend_lo[lin] = new_lo
                pend_hi[lin] = new_hi

            if has_shifted:
                # Shifted coordinates and 7 monomials (2 subs + 7 muls = 9 flops)
                tx = xf - x_ref
                ty = yf - y_ref
                tx2 = tx * tx
                ty2 = ty * ty
                txy = tx * ty
                tx3 = tx2 * tx
                ty3 = ty2 * ty
                tx2y = tx2 * ty
                txy2 = tx * ty2

                # Non-negative shifted monomials (0 comparisons, 8 flops)
                sm20_lo += tx2 * d_lo
                sm20_hi += tx2 * d_hi
                sm02_lo += ty2 * d_lo
                sm02_hi += ty2 * d_hi

                # 5 signed shifted monomials (5 comparisons, 20 flops)
                if txy >= 0.0:
                    sm11_lo += txy * d_lo
                    sm11_hi += txy * d_hi
                else:
                    sm11_lo += txy * d_hi
                    sm11_hi += txy * d_lo

                if tx3 >= 0.0:
                    sm30_lo += tx3 * d_lo
                    sm30_hi += tx3 * d_hi
                else:
                    sm30_lo += tx3 * d_hi
                    sm30_hi += tx3 * d_lo

                if ty3 >= 0.0:
                    sm03_lo += ty3 * d_lo
                    sm03_hi += ty3 * d_hi
                else:
                    sm03_lo += ty3 * d_hi
                    sm03_hi += ty3 * d_lo

                if tx2y >= 0.0:
                    sm21_lo += tx2y * d_lo
                    sm21_hi += tx2y * d_hi
                else:
                    sm21_lo += tx2y * d_hi
                    sm21_hi += tx2y * d_lo

                if txy2 >= 0.0:
                    sm12_lo += txy2 * d_lo
                    sm12_hi += txy2 * d_hi
                else:
                    sm12_lo += txy2 * d_hi
                    sm12_hi += txy2 * d_lo

        # Finite-precision crossover clamping on touched marginals (Section 2.5)
        for x in touched_x:
            if w_x[x] < 0.0:
                w_x[x] = 0.0
        for y in touched_y:
            if h_y[y] < 0.0:
                h_y[y] = 0.0

        # Clamp crossover and apply running monotonic clamp on all 10 raw moments
        raw_updates = (
            ((0, 0), m00_lo, m00_hi),
            ((1, 0), m10_lo, m10_hi),
            ((0, 1), m01_lo, m01_hi),
            ((2, 0), m20_lo, m20_hi),
            ((1, 1), m11_lo, m11_hi),
            ((0, 2), m02_lo, m02_hi),
            ((3, 0), m30_lo, m30_hi),
            ((2, 1), m21_lo, m21_hi),
            ((1, 2), m12_lo, m12_hi),
            ((0, 3), m03_lo, m03_hi),
        )
        for key, lv, hv in raw_updates:
            cand = Interval(lv, lv if hv < lv else hv)
            rm[key] = intersect_clamp(rm[key], cand)

        if has_shifted:
            assert self.shifted_moments is not None
            sm = self.shifted_moments
            shifted_updates = (
                ((2, 0), sm20_lo, sm20_hi),
                ((0, 2), sm02_lo, sm02_hi),
                ((1, 1), sm11_lo, sm11_hi),
                ((3, 0), sm30_lo, sm30_hi),
                ((0, 3), sm03_lo, sm03_hi),
                ((2, 1), sm21_lo, sm21_hi),
                ((1, 2), sm12_lo, sm12_hi),
            )
            for key, lv, hv in shifted_updates:
                cand = Interval(lv, lv if hv < lv else hv)
                sm[key] = intersect_clamp(sm[key], cand)

        # Record exact Section 2.5 Table per-pixel ops (87 FLOPs + 5 comps when non-degenerate)
        n_upd = len(validated)
        if has_shifted:
            _record_ops(
                op_counter,
                flops=87 * n_upd,
                int_ops=2 * n_upd,
                comparisons=(
                    5 * n_upd
                    + 2 * n_upd
                    + 5 * len(RAW_MOMENT_ORDERS)
                    + 5 * len(CENTRAL_MOMENT_ORDERS)
                ),
                memory_reads=36 * n_upd,
                memory_writes=36 * n_upd,
            )
        else:
            _record_ops(
                op_counter,
                flops=50 * n_upd,
                int_ops=4 * n_upd,
                comparisons=2 * n_upd + 5 * len(RAW_MOMENT_ORDERS),
                memory_reads=22 * n_upd,
                memory_writes=24 * n_upd,
            )

    def recompute_derived(
        self,
        op_counter: OpCounterLike | None = None,
    ) -> BoundedMomentState:
        """Re-evaluate centroid and ``I_ref`` central moments from current accumulators.

        Handles automatic degenerate mass recovery on the first transition where
        ``M_00^- > epsilon_m00`` and applies ``O(1)`` running monotonic intersection
        clamping on all subsequent steps ``t > t_0``.
        """
        m00 = self.raw_moments[(0, 0)]
        _record_ops(op_counter, comparisons=1)
        if self.is_degenerate:
            if m00.lo <= self.epsilon_m00:
                return self

            # Degenerate mass recovery at anchor step t_0: M_00^- > epsilon_m00.
            assert self._pending_b_minus is not None and self._pending_b_plus is not None
            centroid = _compute_coupled_centroid_unchecked(
                m00.lo,
                self.raw_moments[(1, 0)].lo,
                self.raw_moments[(0, 1)].lo,
                self.W_x,
                self.H_y,
                op_counter,
            )
            x_ref = centroid[0].midpoint
            y_ref = centroid[1].midpoint
            a_ref = max(1.0, m00.midpoint)
            _record_ops(op_counter, flops=6, comparisons=1)

            if np is not None:
                lo_view = np.frombuffer(self._pending_b_minus, dtype=np.float64).reshape(
                    (self.height, self.width)
                )
                hi_view = np.frombuffer(self._pending_b_plus, dtype=np.float64).reshape(
                    (self.height, self.width)
                )
                shifted = _compute_shifted_moments_from_extracted(
                    lo_view, hi_view, self.height, self.width, x_ref, y_ref, op_counter
                )
            else:
                shifted = _compute_shifted_moments_from_extracted(
                    self._pending_b_minus,
                    self._pending_b_plus,
                    self.height,
                    self.width,
                    x_ref,
                    y_ref,
                    op_counter,
                )

            central = compute_reference_central_moments(
                m00, shifted, centroid, x_ref, y_ref, op_counter=op_counter
            )
            self.x_ref = x_ref
            self.y_ref = y_ref
            self.a_ref = a_ref
            self.shifted_moments = shifted
            self.centroid = centroid
            self.central_moments = central
            self.is_degenerate = False
            self._pending_b_minus = None
            self._pending_b_plus = None
            return self

        # Post-initialization step (t > t_0): O(W + H) centroid + O(1) central + running clamp.
        assert self.x_ref is not None and self.y_ref is not None
        assert self.shifted_moments is not None
        assert self.centroid is not None and self.central_moments is not None

        raw_centroid = _compute_coupled_centroid_unchecked(
            m00.lo,
            self.raw_moments[(1, 0)].lo,
            self.raw_moments[(0, 1)].lo,
            self.W_x,
            self.H_y,
            op_counter,
        )
        clamped_centroid = (
            intersect_clamp(self.centroid[0], raw_centroid[0], op_counter=op_counter),
            intersect_clamp(self.centroid[1], raw_centroid[1], op_counter=op_counter),
        )
        raw_central = compute_reference_central_moments(
            m00,
            self.shifted_moments,
            clamped_centroid,
            self.x_ref,
            self.y_ref,
            op_counter=op_counter,
        )
        clamped_central = {
            key: intersect_clamp(
                self.central_moments[key], raw_central[key], op_counter=op_counter
            )
            for key in CENTRAL_MOMENT_ORDERS
        }
        self.centroid = clamped_centroid
        self.central_moments = clamped_central
        return self

    def update_pixel(
        self,
        x: int,
        y: int,
        old_lo: float,
        old_hi: float,
        new_lo: float,
        new_hi: float,
        op_counter: OpCounterLike | None = None,
        *,
        recompute_derived: bool = True,
    ) -> BoundedMomentState:
        """Apply an ``O(1)`` incremental update for one refined pixel ``(x, y)``."""
        validated = self._validate_pixel_update(x, y, old_lo, old_hi, new_lo, new_hi)
        self._accumulate_validated_updates((validated,), op_counter)
        if recompute_derived:
            self.recompute_derived(op_counter=op_counter)
        self.step += 1
        return self

    def update_pixels(
        self,
        updates: Iterable[PixelUpdate],
        op_counter: OpCounterLike | None = None,
        *,
        recompute_derived: bool = True,
    ) -> BoundedMomentState:
        """Apply batched ``O(|updates|)`` incremental updates, recomputing derived bounds once.

        Validates every entry atomically before mutating state and rejects
        duplicate ``(x, y)`` coordinates within the same batch.
        """
        validated: list[PixelUpdate] = []
        seen_coords: set[tuple[int, int]] = set()
        for entry in updates:
            if not isinstance(entry, tuple) or len(entry) != 6:
                raise ValueError(
                    "Each update must be a 6-tuple (x, y, old_lo, old_hi, new_lo, new_hi), "
                    f"got {entry!r}."
                )
            item = self._validate_pixel_update(*entry)
            coord = (item[0], item[1])
            if coord in seen_coords:
                raise ValueError(
                    f"Duplicate pixel coordinate {coord} in update_pixels batch; "
                    "each (x, y) coordinate may appear at most once per batch."
                )
            seen_coords.add(coord)
            validated.append(item)

        if not validated:
            return self

        self._accumulate_validated_updates(validated, op_counter)
        if recompute_derived:
            self.recompute_derived(op_counter=op_counter)
        self.step += 1
        return self

    def to_summary_dict(self) -> dict[str, Any]:
        """Serialize moment state to a JSON-compatible summary dictionary."""
        return {
            "height": self.height,
            "width": self.width,
            "step": self.step,
            "is_degenerate": self.is_degenerate,
            "epsilon_m00": self.epsilon_m00,
            "x_ref": self.x_ref,
            "y_ref": self.y_ref,
            "a_ref": self.a_ref,
            "raw_moments": {f"{p}{q}": iv.to_dict() for (p, q), iv in self.raw_moments.items()},
            "centroid": (
                {"x": self.centroid[0].to_dict(), "y": self.centroid[1].to_dict()}
                if self.centroid is not None
                else None
            ),
            "central_moments": (
                {f"{p}{q}": iv.to_dict() for (p, q), iv in self.central_moments.items()}
                if self.central_moments is not None
                else None
            ),
        }


def compute_bounded_moments(
    mask_or_b_minus: Any,
    b_plus: Any | None = None,
    *,
    epsilon_m00: float | None = None,
    op_counter: OpCounterLike | None = None,
) -> BoundedMomentState:
    """Compute full UBAMA bounded moments and return an incrementally updatable state."""
    return BoundedMomentState._from_extracted_input(
        mask_or_b_minus,
        b_plus,
        epsilon_m00=epsilon_m00,
        op_counter=op_counter,
    )
