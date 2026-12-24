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
from collections.abc import Sequence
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


def _validate_finite_float(value: Any, name: str) -> float:
    """Coerce a numeric non-boolean scalar to a finite Python ``float``."""
    if _is_bool_scalar(value):
        raise ValueError(f"{name} must be a finite real number, not bool ({value!r}).")
    try:
        fval = float(value)
    except (TypeError, ValueError) as exc:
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
        if not _is_bool_scalar(other) and isinstance(other, (int, float)):
            v = _validate_finite_float(other, "scalar")
            return Interval(self.lo + v, self.hi + v)
        return NotImplemented

    def __radd__(self, other: object) -> Interval:
        return self.__add__(other)

    def __sub__(self, other: object) -> Interval:
        if isinstance(other, Interval):
            return interval_sub(self, other)
        if not _is_bool_scalar(other) and isinstance(other, (int, float)):
            v = _validate_finite_float(other, "scalar")
            return Interval(self.lo - v, self.hi - v)
        return NotImplemented

    def __rsub__(self, other: object) -> Interval:
        if not _is_bool_scalar(other) and isinstance(other, (int, float)):
            v = _validate_finite_float(other, "scalar")
            return Interval(v - self.hi, v - self.lo)
        return NotImplemented

    def __mul__(self, other: object) -> Interval:
        if isinstance(other, Interval):
            return interval_mul(self, other)
        if not _is_bool_scalar(other) and isinstance(other, (int, float)):
            return interval_scale(float(other), self)
        if np is not None and isinstance(other, np.number) and not isinstance(other, np.bool_):
            return interval_scale(float(other), self)
        return NotImplemented

    def __rmul__(self, other: object) -> Interval:
        return self.__mul__(other)

    def __truediv__(self, other: object) -> Interval:
        if isinstance(other, Interval):
            return interval_div_pos(self, other)
        if not _is_bool_scalar(other) and isinstance(other, (int, float)):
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
        if np is not None and isinstance(other, np.number) and not isinstance(other, np.bool_):
            return self.__truediv__(float(other))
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
    lo = a.lo**gamma
    hi = a.hi**gamma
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
