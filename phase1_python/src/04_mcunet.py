"""M3 Baseline: MCUNet Training and Evaluation Pipeline (Phase 1 Python Validation).

Implements a tiny STM32-sized MCUNet (depthwise-separable inverted residual
MBConv blocks + global average pooling + linear head) with exact analytical
parameter and MAC accounting. Uses PyTorch (``torch``) when installed, and
falls back cleanly to a deterministic pure-Python stdlib implementation of the
exact same layer topology in minimal CI environments without PyTorch.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import random
import sys
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

try:
    import torch
    import torch.nn as nn

    TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover - stdlib fallback for minimal CI environments
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    TORCH_AVAILABLE = False


@dataclass(frozen=True)
class MBConvSpec:
    """Architecture specification for a single MCUNet inverted-residual MBConv block."""

    out_channels: int
    stride: int = 1
    expand_ratio: int = 2
    kernel_size: int = 3

    def __post_init__(self) -> None:
        if self.out_channels <= 0:
            raise ValueError(f"out_channels must be positive, got {self.out_channels}.")
        if self.stride not in (1, 2):
            raise ValueError(f"stride must be 1 or 2, got {self.stride}.")
        if self.expand_ratio < 1:
            raise ValueError(f"expand_ratio must be >= 1, got {self.expand_ratio}.")
        if self.kernel_size <= 0 or self.kernel_size % 2 == 0:
            raise ValueError(f"kernel_size must be a positive odd integer, got {self.kernel_size}.")


DEFAULT_BLOCK_SPECS: tuple[MBConvSpec, ...] = (
    MBConvSpec(out_channels=16, stride=1, expand_ratio=1, kernel_size=3),
    MBConvSpec(out_channels=24, stride=2, expand_ratio=2, kernel_size=3),
    MBConvSpec(out_channels=32, stride=2, expand_ratio=2, kernel_size=3),
    MBConvSpec(out_channels=48, stride=2, expand_ratio=2, kernel_size=3),
)


def _scale_channels(channels: int, width_mult: float) -> int:
    return max(4, int(round(channels * width_mult)))


@dataclass(frozen=True)
class MCUNetConfig:
    """Configuration for M3 MCUNet architecture, training, and inference."""

    in_channels: int = 3
    num_classes: int = 9
    input_resolution: tuple[int, int] = (64, 64)
    width_mult: float = 0.5
    stem_channels: int = 16
    block_specs: tuple[MBConvSpec, ...] = DEFAULT_BLOCK_SPECS
    epochs: int = 5
    batch_size: int = 8
    learning_rate: float = 0.05
    weight_decay: float = 1e-4
    seed: int = 42
    reject_confidence_threshold: float | None = None
    reject_label: Any = None
    device: str = "cpu"
    backend: str = "auto"

    def __post_init__(self) -> None:
        if self.in_channels not in (1, 3):
            raise ValueError(f"in_channels must be 1 or 3, got {self.in_channels}.")
        if self.num_classes < 2:
            raise ValueError(f"num_classes must be >= 2, got {self.num_classes}.")
        if len(self.input_resolution) != 2:
            raise ValueError(f"input_resolution must be (H, W), got {self.input_resolution!r}.")
        if self.input_resolution[0] <= 0 or self.input_resolution[1] <= 0:
            raise ValueError(
                f"input_resolution dimensions must be positive, got {self.input_resolution}."
            )
        if self.width_mult <= 0.0:
            raise ValueError(f"width_mult must be positive, got {self.width_mult}.")
        if self.stem_channels <= 0:
            raise ValueError(f"stem_channels must be positive, got {self.stem_channels}.")
        if not self.block_specs:
            raise ValueError("block_specs must not be empty.")
        if self.epochs < 1:
            raise ValueError(f"epochs must be >= 1, got {self.epochs}.")
        if self.batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {self.batch_size}.")
        if self.learning_rate <= 0.0:
            raise ValueError(f"learning_rate must be positive, got {self.learning_rate}.")
        if self.weight_decay < 0.0:
            raise ValueError(f"weight_decay must be >= 0, got {self.weight_decay}.")
        if self.reject_confidence_threshold is not None and not (
            0.0 <= self.reject_confidence_threshold <= 1.0
        ):
            raise ValueError(
                "reject_confidence_threshold must lie in [0, 1], "
                f"got {self.reject_confidence_threshold}."
            )
        if self.backend not in {"auto", "torch", "stdlib"}:
            raise ValueError(
                f"backend must be 'auto', 'torch', or 'stdlib', got {self.backend!r}."
            )


@dataclass(frozen=True)
class LayerComplexity:
    """Parameter and MAC accounting for a single MCUNet layer."""

    name: str
    layer_type: str
    in_shape: tuple[int, ...]
    out_shape: tuple[int, ...]
    params: int
    macs: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize layer complexity to JSON-compatible primitives."""
        return {
            "name": self.name,
            "layer_type": self.layer_type,
            "in_shape": list(self.in_shape),
            "out_shape": list(self.out_shape),
            "params": self.params,
            "macs": self.macs,
        }


@dataclass(frozen=True)
class MCUNetComplexity:
    """Analytical parameter, MAC, FLOP, and weight-size summary for MCUNet."""

    total_params: int
    total_macs: int
    total_flops: int
    fp32_weight_bytes: int
    int8_weight_bytes: int
    peak_activation_bytes: int
    layers: tuple[LayerComplexity, ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize complexity report to JSON-compatible primitives."""
        return {
            "total_params": self.total_params,
            "total_macs": self.total_macs,
            "total_flops": self.total_flops,
            "fp32_weight_bytes": self.fp32_weight_bytes,
            "int8_weight_bytes": self.int8_weight_bytes,
            "peak_activation_bytes": self.peak_activation_bytes,
            "layers": [layer.to_dict() for layer in self.layers],
        }


def _conv2d_out_dim(size: int, kernel: int, stride: int, padding: int) -> int:
    return (size + 2 * padding - kernel) // stride + 1


def estimate_mcunet_complexity(config: MCUNetConfig) -> MCUNetComplexity:
    """Compute exact layer-by-layer parameters, MACs, FLOPs, and footprint."""
    h, w = config.input_resolution
    c_in = config.in_channels
    layers: list[LayerComplexity] = []
    peak_act_elems = c_in * h * w

    # Stem 3x3 stride=2 Conv2d (padding=1, bias=True)
    stem_c = _scale_channels(config.stem_channels, config.width_mult)
    out_h = _conv2d_out_dim(h, kernel=3, stride=2, padding=1)
    out_w = _conv2d_out_dim(w, kernel=3, stride=2, padding=1)
    stem_params = stem_c * c_in * 3 * 3 + stem_c
    stem_macs = out_h * out_w * stem_c * c_in * 3 * 3
    layers.append(
        LayerComplexity(
            name="stem",
            layer_type="Conv2d(3x3,s=2)",
            in_shape=(c_in, h, w),
            out_shape=(stem_c, out_h, out_w),
            params=stem_params,
            macs=stem_macs,
        )
    )
    peak_act_elems = max(peak_act_elems, c_in * h * w + stem_c * out_h * out_w)
    c_curr, h_curr, w_curr = stem_c, out_h, out_w

    for idx, spec in enumerate(config.block_specs):
        out_c = _scale_channels(spec.out_channels, config.width_mult)
        mid_c = c_curr * spec.expand_ratio
        if spec.expand_ratio != 1:
            exp_params = mid_c * c_curr + mid_c
            exp_macs = h_curr * w_curr * mid_c * c_curr
            layers.append(
                LayerComplexity(
                    name=f"mbconv_{idx}_expand",
                    layer_type="Conv2d(1x1)",
                    in_shape=(c_curr, h_curr, w_curr),
                    out_shape=(mid_c, h_curr, w_curr),
                    params=exp_params,
                    macs=exp_macs,
                )
            )
            peak_act_elems = max(peak_act_elems, (c_curr + mid_c) * h_curr * w_curr)
        else:
            mid_c = c_curr

        pad = spec.kernel_size // 2
        next_h = _conv2d_out_dim(h_curr, kernel=spec.kernel_size, stride=spec.stride, padding=pad)
        next_w = _conv2d_out_dim(w_curr, kernel=spec.kernel_size, stride=spec.stride, padding=pad)
        dw_params = mid_c * spec.kernel_size * spec.kernel_size + mid_c
        dw_macs = next_h * next_w * mid_c * spec.kernel_size * spec.kernel_size
        layers.append(
            LayerComplexity(
                name=f"mbconv_{idx}_dw",
                layer_type=f"DWConv2d({spec.kernel_size}x{spec.kernel_size},s={spec.stride})",
                in_shape=(mid_c, h_curr, w_curr),
                out_shape=(mid_c, next_h, next_w),
                params=dw_params,
                macs=dw_macs,
            )
        )
        peak_act_elems = max(peak_act_elems, mid_c * (h_curr * w_curr + next_h * next_w))

        proj_params = out_c * mid_c + out_c
        proj_macs = next_h * next_w * out_c * mid_c
        layers.append(
            LayerComplexity(
                name=f"mbconv_{idx}_project",
                layer_type="Conv2d(1x1)",
                in_shape=(mid_c, next_h, next_w),
                out_shape=(out_c, next_h, next_w),
                params=proj_params,
                macs=proj_macs,
            )
        )
        peak_act_elems = max(peak_act_elems, (mid_c + out_c) * next_h * next_w)
        c_curr, h_curr, w_curr = out_c, next_h, next_w

    # Global average pooling + Linear classifier head
    layers.append(
        LayerComplexity(
            name="gap",
            layer_type="AdaptiveAvgPool2d(1x1)",
            in_shape=(c_curr, h_curr, w_curr),
            out_shape=(c_curr,),
            params=0,
            macs=c_curr * h_curr * w_curr,
        )
    )
    head_params = c_curr * config.num_classes + config.num_classes
    head_macs = c_curr * config.num_classes
    layers.append(
        LayerComplexity(
            name="classifier",
            layer_type="Linear",
            in_shape=(c_curr,),
            out_shape=(config.num_classes,),
            params=head_params,
            macs=head_macs,
        )
    )

    total_params = sum(layer.params for layer in layers)
    total_macs = sum(layer.macs for layer in layers)
    return MCUNetComplexity(
        total_params=total_params,
        total_macs=total_macs,
        total_flops=2 * total_macs,
        fp32_weight_bytes=total_params * 4,
        int8_weight_bytes=total_params,
        peak_activation_bytes=peak_act_elems * 4,
        layers=tuple(layers),
    )


def _image_to_chw_float(
    image: Any,
    target_hw: tuple[int, int],
    in_channels: int,
) -> list[list[list[float]]]:
    """Normalize a 2D/3D image or DatasetSample into ``(C, H, W)`` floats in ``[0, 1]``."""
    if hasattr(image, "image") and hasattr(image, "label"):
        image = image.image
    raw = image.tolist() if hasattr(image, "tolist") else image
    if not isinstance(raw, (list, tuple)) or not raw:
        raise ValueError("image must be a non-empty 2D or 3D sequence.")
    first_row = raw[0]
    if not isinstance(first_row, (list, tuple)) or not first_row:
        raise ValueError("image rows must be non-empty sequences.")

    src_h = len(raw)
    src_w = len(first_row)
    is_3d = isinstance(first_row[0], (list, tuple))

    max_v = 0.0
    if is_3d:
        for row in raw:
            for px in row:
                for ch in px[:3]:
                    fv = float(ch)
                    if fv > max_v:
                        max_v = fv
    else:
        for row in raw:
            for val in row:
                fv = float(val)
                if fv > max_v:
                    max_v = fv

    scale = 255.0 if max_v > 1.0 else 1.0
    dst_h, dst_w = target_hw
    chw: list[list[list[float]]] = [
        [[0.0] * dst_w for _ in range(dst_h)] for _ in range(in_channels)
    ]

    for y in range(dst_h):
        sy = min(src_h - 1, int(y * src_h / dst_h)) if dst_h != src_h else y
        src_row = raw[sy]
        for x in range(dst_w):
            sx = min(src_w - 1, int(x * src_w / dst_w)) if dst_w != src_w else x
            cell = src_row[sx]
            if is_3d:
                c_len = len(cell)
                if in_channels == 1:
                    c_use = min(3, c_len)
                    val = sum(float(cell[c]) for c in range(c_use)) / (c_use * scale)
                    chw[0][y][x] = val
                else:
                    for c in range(3):
                        src_c = c if c < c_len else c_len - 1
                        chw[c][y][x] = float(cell[src_c]) / scale
            else:
                val = float(cell) / scale
                for c in range(in_channels):
                    chw[c][y][x] = val

    return chw


def _softmax(logits: list[float]) -> list[float]:
    max_val = max(logits)
    exps = [math.exp(v - max_val) for v in logits]
    total = sum(exps)
    return [e / total for e in exps]


def _relu6(x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 6.0:
        return 6.0
    return x


if TORCH_AVAILABLE:

    class _TorchMBConv(nn.Module):
        """PyTorch inverted-residual MBConv block matching MCUNetComplexity."""

        def __init__(self, in_c: int, out_c: int, spec: MBConvSpec) -> None:
            super().__init__()
            self.use_residual = spec.stride == 1 and in_c == out_c
            mid_c = in_c * spec.expand_ratio
            pad = spec.kernel_size // 2
            layers: list[nn.Module] = []
            if spec.expand_ratio != 1:
                layers.append(nn.Conv2d(in_c, mid_c, kernel_size=1, bias=True))
                layers.append(nn.ReLU6(inplace=True))
            layers.append(
                nn.Conv2d(
                    mid_c,
                    mid_c,
                    kernel_size=spec.kernel_size,
                    stride=spec.stride,
                    padding=pad,
                    groups=mid_c,
                    bias=True,
                )
            )
            layers.append(nn.ReLU6(inplace=True))
            layers.append(nn.Conv2d(mid_c, out_c, kernel_size=1, bias=True))
            self.block = nn.Sequential(*layers)

        def forward(self, x: Any) -> Any:
            out = self.block(x)
            return out + x if self.use_residual else out

    class TorchMCUNet(nn.Module):
        """PyTorch MCUNet implementation aligned layer-for-layer with MCUNetConfig."""

        def __init__(self, config: MCUNetConfig) -> None:
            super().__init__()
            self.config = config
            stem_c = _scale_channels(config.stem_channels, config.width_mult)
            self.stem = nn.Sequential(
                nn.Conv2d(
                    config.in_channels, stem_c, kernel_size=3, stride=2, padding=1, bias=True
                ),
                nn.ReLU6(inplace=True),
            )
            blocks: list[nn.Module] = []
            c_curr = stem_c
            for spec in config.block_specs:
                out_c = _scale_channels(spec.out_channels, config.width_mult)
                blocks.append(_TorchMBConv(c_curr, out_c, spec))
                c_curr = out_c
            self.blocks = nn.Sequential(*blocks)
            self.pool = nn.AdaptiveAvgPool2d(1)
            self.classifier = nn.Linear(c_curr, config.num_classes, bias=True)

        def forward(self, x: Any) -> Any:
            x = self.stem(x)
            x = self.blocks(x)
            x = self.pool(x).flatten(1)
            return self.classifier(x)

        def count_parameters(self) -> int:
            return sum(p.numel() for p in self.parameters())

        def count_macs(self) -> int:
            return estimate_mcunet_complexity(self.config).total_macs


class StdlibMCUNet:
    """Deterministic pure-Python MCUNet matching MCUNetConfig and MCUNetComplexity."""

    def __init__(self, config: MCUNetConfig) -> None:
        self.config = config
        self._complexity = estimate_mcunet_complexity(config)
        rng = random.Random(config.seed)

        stem_c = _scale_channels(config.stem_channels, config.width_mult)
        self.stem_w = self._init_conv(rng, stem_c, config.in_channels, 3)
        self.stem_b = [0.0] * stem_c

        self.blocks: list[dict[str, Any]] = []
        c_curr = stem_c
        for spec in config.block_specs:
            out_c = _scale_channels(spec.out_channels, config.width_mult)
            mid_c = c_curr * spec.expand_ratio
            block: dict[str, Any] = {
                "spec": spec,
                "in_c": c_curr,
                "mid_c": mid_c,
                "out_c": out_c,
                "use_residual": spec.stride == 1 and c_curr == out_c,
                "expand_w": (
                    self._init_conv(rng, mid_c, c_curr, 1) if spec.expand_ratio != 1 else None
                ),
                "expand_b": [0.0] * mid_c if spec.expand_ratio != 1 else None,
                "dw_w": self._init_dw_conv(rng, mid_c, spec.kernel_size),
                "dw_b": [0.0] * mid_c,
                "proj_w": self._init_conv(rng, out_c, mid_c, 1),
                "proj_b": [0.0] * out_c,
            }
            self.blocks.append(block)
            c_curr = out_c

        self.last_channels = c_curr
        std_head = math.sqrt(2.0 / max(1, c_curr))
        self.head_w: list[list[float]] = [
            [rng.gauss(0.0, std_head) for _ in range(c_curr)]
            for _ in range(config.num_classes)
        ]
        self.head_b: list[float] = [0.0] * config.num_classes

    @staticmethod
    def _init_conv(
        rng: random.Random,
        out_c: int,
        in_c: int,
        k: int,
    ) -> list[list[list[list[float]]]]:
        fan_in = max(1, in_c * k * k)
        std = math.sqrt(2.0 / fan_in)
        return [
            [
                [[rng.gauss(0.0, std) for _ in range(k)] for _ in range(k)]
                for _ in range(in_c)
            ]
            for _ in range(out_c)
        ]

    @staticmethod
    def _init_dw_conv(
        rng: random.Random,
        channels: int,
        k: int,
    ) -> list[list[list[float]]]:
        std = math.sqrt(2.0 / max(1, k * k))
        return [
            [[rng.gauss(0.0, std) for _ in range(k)] for _ in range(k)]
            for _ in range(channels)
        ]

    @staticmethod
    def _conv2d(
        x: list[list[list[float]]],
        w: list[list[list[list[float]]]],
        b: list[float],
        stride: int,
        padding: int,
        apply_relu6: bool,
    ) -> list[list[list[float]]]:
        in_c = len(x)
        h = len(x[0])
        width = len(x[0][0])
        out_c = len(w)
        k = len(w[0][0])
        out_h = _conv2d_out_dim(h, k, stride, padding)
        out_w = _conv2d_out_dim(width, k, stride, padding)
        out: list[list[list[float]]] = [
            [[0.0] * out_w for _ in range(out_h)] for _ in range(out_c)
        ]
        for oc in range(out_c):
            w_oc = w[oc]
            bias = b[oc]
            out_oc = out[oc]
            for oy in range(out_h):
                iy0 = oy * stride - padding
                out_row = out_oc[oy]
                for ox in range(out_w):
                    ix0 = ox * stride - padding
                    acc = bias
                    for ic in range(in_c):
                        x_ic = x[ic]
                        w_ic = w_oc[ic]
                        for ky in range(k):
                            iy = iy0 + ky
                            if 0 <= iy < h:
                                x_row = x_ic[iy]
                                w_row = w_ic[ky]
                                for kx in range(k):
                                    ix = ix0 + kx
                                    if 0 <= ix < width:
                                        acc += x_row[ix] * w_row[kx]
                    out_row[ox] = _relu6(acc) if apply_relu6 else acc
        return out

    @staticmethod
    def _dw_conv2d(
        x: list[list[list[float]]],
        w: list[list[list[float]]],
        b: list[float],
        stride: int,
        padding: int,
    ) -> list[list[list[float]]]:
        channels = len(x)
        h = len(x[0])
        width = len(x[0][0])
        k = len(w[0])
        out_h = _conv2d_out_dim(h, k, stride, padding)
        out_w = _conv2d_out_dim(width, k, stride, padding)
        out: list[list[list[float]]] = [
            [[0.0] * out_w for _ in range(out_h)] for _ in range(channels)
        ]
        for c in range(channels):
            x_c = x[c]
            w_c = w[c]
            bias = b[c]
            out_c = out[c]
            for oy in range(out_h):
                iy0 = oy * stride - padding
                out_row = out_c[oy]
                for ox in range(out_w):
                    ix0 = ox * stride - padding
                    acc = bias
                    for ky in range(k):
                        iy = iy0 + ky
                        if 0 <= iy < h:
                            x_row = x_c[iy]
                            w_row = w_c[ky]
                            for kx in range(k):
                                ix = ix0 + kx
                                if 0 <= ix < width:
                                    acc += x_row[ix] * w_row[kx]
                    out_row[ox] = _relu6(acc)
        return out

    def extract_embedding(
        self,
        chw: list[list[list[float]]],
        op_counter: Any = None,
    ) -> list[float]:
        """Run stem + MBConv blocks + global average pooling."""
        x = self._conv2d(chw, self.stem_w, self.stem_b, stride=2, padding=1, apply_relu6=True)
        for blk in self.blocks:
            spec: MBConvSpec = blk["spec"]
            h_in = x
            if blk["expand_w"] is not None:
                h_in = self._conv2d(
                    h_in, blk["expand_w"], blk["expand_b"], stride=1, padding=0, apply_relu6=True
                )
            pad = spec.kernel_size // 2
            h_dw = self._dw_conv2d(h_in, blk["dw_w"], blk["dw_b"], stride=spec.stride, padding=pad)
            h_out = self._conv2d(
                h_dw, blk["proj_w"], blk["proj_b"], stride=1, padding=0, apply_relu6=False
            )
            if blk["use_residual"]:
                for c in range(len(h_out)):
                    for y in range(len(h_out[c])):
                        for ix in range(len(h_out[c][y])):
                            h_out[c][y][ix] += x[c][y][ix]
            x = h_out

        # Global average pooling
        h = len(x[0])
        width = len(x[0][0])
        denom = float(h * width)
        emb = [
            sum(val for row in ch for val in row) / denom
            for ch in x
        ]
        if op_counter is not None:
            op_counter.add_flops(self._complexity.total_flops)
            op_counter.add_memory_reads(self._complexity.total_params)
        return emb

    def forward_from_embedding(self, emb: list[float]) -> list[float]:
        """Apply linear classifier head to pooled feature embedding."""
        return [
            sum(w * e for w, e in zip(w_row, emb, strict=True)) + bias
            for w_row, bias in zip(self.head_w, self.head_b, strict=True)
        ]

    def forward_logits(
        self,
        chw: list[list[list[float]]],
        op_counter: Any = None,
    ) -> list[float]:
        """Run full MCUNet forward pass returning raw class logits."""
        emb = self.extract_embedding(chw, op_counter=op_counter)
        return self.forward_from_embedding(emb)

    def predict_proba(
        self,
        chw: list[list[list[float]]],
        op_counter: Any = None,
    ) -> list[float]:
        """Run forward pass and return softmax class probabilities."""
        return _softmax(self.forward_logits(chw, op_counter=op_counter))

    def count_parameters(self) -> int:
        """Return exact total scalar parameter count."""
        def _conv_params(w: list[list[list[list[float]]]], b: list[float]) -> int:
            return len(w) * len(w[0]) * len(w[0][0]) * len(w[0][0][0]) + len(b)

        total = _conv_params(self.stem_w, self.stem_b)
        for blk in self.blocks:
            if blk["expand_w"] is not None:
                total += _conv_params(blk["expand_w"], blk["expand_b"])
            dw_w = blk["dw_w"]
            total += len(dw_w) * len(dw_w[0]) * len(dw_w[0][0]) + len(blk["dw_b"])
            total += _conv_params(blk["proj_w"], blk["proj_b"])
        total += sum(len(row) for row in self.head_w) + len(self.head_b)
        return total

    def count_macs(self) -> int:
        """Return exact analytical MAC count for this architecture."""
        return self._complexity.total_macs


def _load_metrics_module() -> Any:
    """Load sibling phase1_python/src/metrics.py without requiring package setup."""
    module_name = "ubama_metrics"
    if module_name in sys.modules:
        return sys.modules[module_name]
    metrics_path = Path(__file__).resolve().with_name("metrics.py")
    spec = importlib.util.spec_from_file_location(module_name, metrics_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load shared metrics harness from {metrics_path}.")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _load_dataset_prep_module() -> Any:
    """Load sibling phase1_python/src/01_dataset_preparation.py."""
    module_name = "ubama_dataset_preparation"
    if module_name in sys.modules:
        return sys.modules[module_name]
    ds_path = Path(__file__).resolve().with_name("01_dataset_preparation.py")
    spec = importlib.util.spec_from_file_location(module_name, ds_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load dataset preparation module from {ds_path}.")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


@dataclass(frozen=True)
class TrainingHistory:
    """Deterministic training metrics per epoch for M3 MCUNet."""

    backend: str
    seed: int
    epochs: int
    train_losses: tuple[float, ...]
    train_accuracies: tuple[float, ...]
    val_accuracies: tuple[float, ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize training history to JSON-compatible primitives."""
        return {
            "backend": self.backend,
            "seed": self.seed,
            "epochs": self.epochs,
            "train_losses": list(self.train_losses),
            "train_accuracies": list(self.train_accuracies),
            "val_accuracies": list(self.val_accuracies),
        }


class MCUNetClassifier:
    """Deterministic seeded MCUNet training and evaluation wrapper (M3 baseline)."""

    def __init__(self, config: MCUNetConfig | None = None) -> None:
        self.config = config if config is not None else MCUNetConfig()
        self.resolved_backend = self._resolve_backend(self.config.backend)
        self._is_fitted = False
        self._classes: tuple[Any, ...] = ()
        self._class_to_idx: dict[Any, int] = {}
        self._fitted_config: MCUNetConfig = self.config
        self._model: Any = None
        self.history_: TrainingHistory | None = None

    @staticmethod
    def _resolve_backend(backend: str) -> str:
        if backend == "torch":
            if not TORCH_AVAILABLE:
                raise RuntimeError(
                    "MCUNet backend='torch' requested, but PyTorch is not installed."
                )
            return "torch"
        if backend == "stdlib":
            return "stdlib"
        return "torch" if TORCH_AVAILABLE else "stdlib"

    def _fit_torch(
        self,
        train_chw: list[list[list[list[float]]]],
        train_idx: list[int],
        val_chw: list[list[list[list[float]]]] | None,
        val_idx: list[int] | None,
    ) -> TrainingHistory:
        assert torch is not None and nn is not None
        torch.manual_seed(self._fitted_config.seed)
        if hasattr(torch, "use_deterministic_algorithms"):
            torch.use_deterministic_algorithms(True, warn_only=True)

        device = torch.device(self._fitted_config.device)
        model = TorchMCUNet(self._fitted_config).to(device)
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=self._fitted_config.learning_rate,
            weight_decay=self._fitted_config.weight_decay,
        )

        x_train = torch.tensor(train_chw, dtype=torch.float32, device=device)
        y_train = torch.tensor(train_idx, dtype=torch.long, device=device)
        x_val = (
            torch.tensor(val_chw, dtype=torch.float32, device=device)
            if val_chw
            else None
        )
        y_val = (
            torch.tensor(val_idx, dtype=torch.long, device=device)
            if val_idx
            else None
        )

        rng = random.Random(self._fitted_config.seed)
        n_samples = len(train_idx)
        batch_size = min(self._fitted_config.batch_size, n_samples)
        train_losses: list[float] = []
        train_accs: list[float] = []
        val_accs: list[float] = []

        for _ in range(self._fitted_config.epochs):
            model.train()
            order = list(range(n_samples))
            rng.shuffle(order)
            epoch_loss = 0.0
            correct = 0

            for start in range(0, n_samples, batch_size):
                batch_ids = order[start : start + batch_size]
                bx = x_train[batch_ids]
                by = y_train[batch_ids]
                optimizer.zero_grad()
                logits = model(bx)
                loss = criterion(logits, by)
                loss.backward()
                optimizer.step()
                epoch_loss += float(loss.item()) * len(batch_ids)
                preds = logits.argmax(dim=1)
                correct += int((preds == by).sum().item())

            train_losses.append(epoch_loss / n_samples)
            train_accs.append(correct / n_samples)

            if x_val is not None and y_val is not None:
                model.eval()
                with torch.no_grad():
                    v_logits = model(x_val)
                    v_acc = float((v_logits.argmax(dim=1) == y_val).float().mean().item())
                val_accs.append(v_acc)

        model.eval()
        self._model = model
        return TrainingHistory(
            backend="torch",
            seed=self._fitted_config.seed,
            epochs=self._fitted_config.epochs,
            train_losses=tuple(train_losses),
            train_accuracies=tuple(train_accs),
            val_accuracies=tuple(val_accs),
        )

    def _fit_stdlib(
        self,
        train_chw: list[list[list[list[float]]]],
        train_idx: list[int],
        val_chw: list[list[list[list[float]]]] | None,
        val_idx: list[int] | None,
    ) -> TrainingHistory:
        model = StdlibMCUNet(self._fitted_config)
        # Extract pooled conv embeddings once per training image for deterministic head SGD
        train_embs = [model.extract_embedding(chw) for chw in train_chw]
        val_embs = [model.extract_embedding(chw) for chw in val_chw] if val_chw else None

        rng = random.Random(self._fitted_config.seed)
        n_samples = len(train_idx)
        batch_size = min(self._fitted_config.batch_size, n_samples)
        num_classes = self._fitted_config.num_classes
        emb_dim = model.last_channels
        lr = self._fitted_config.learning_rate
        wd = self._fitted_config.weight_decay

        train_losses: list[float] = []
        train_accs: list[float] = []
        val_accs: list[float] = []

        for _ in range(self._fitted_config.epochs):
            order = list(range(n_samples))
            rng.shuffle(order)
            epoch_loss = 0.0
            correct = 0

            for start in range(0, n_samples, batch_size):
                batch_ids = order[start : start + batch_size]
                grad_w = [[0.0] * emb_dim for _ in range(num_classes)]
                grad_b = [0.0] * num_classes
                b_len = float(len(batch_ids))

                for idx in batch_ids:
                    emb = train_embs[idx]
                    target = train_idx[idx]
                    logits = model.forward_from_embedding(emb)
                    probs = _softmax(logits)
                    p_true = max(probs[target], 1e-12)
                    epoch_loss += -math.log(p_true)
                    pred = max(range(num_classes), key=lambda c: probs[c])
                    if pred == target:
                        correct += 1
                    for c in range(num_classes):
                        diff = probs[c] - (1.0 if c == target else 0.0)
                        grad_b[c] += diff
                        gw_c = grad_w[c]
                        for d in range(emb_dim):
                            gw_c[d] += diff * emb[d]

                for c in range(num_classes):
                    model.head_b[c] -= lr * (grad_b[c] / b_len)
                    w_c = model.head_w[c]
                    gw_c = grad_w[c]
                    for d in range(emb_dim):
                        w_c[d] -= lr * (gw_c[d] / b_len + wd * w_c[d])

            train_losses.append(epoch_loss / n_samples)
            train_accs.append(correct / n_samples)

            if val_embs is not None and val_idx:
                v_correct = 0
                for emb, target in zip(val_embs, val_idx, strict=True):
                    logits = model.forward_from_embedding(emb)
                    pred = max(range(num_classes), key=lambda c: logits[c])
                    if pred == target:
                        v_correct += 1
                val_accs.append(v_correct / len(val_idx))

        self._model = model
        return TrainingHistory(
            backend="stdlib",
            seed=self._fitted_config.seed,
            epochs=self._fitted_config.epochs,
            train_losses=tuple(train_losses),
            train_accuracies=tuple(train_accs),
            val_accuracies=tuple(val_accs),
        )

    def fit(
        self,
        images: Iterable[Any],
        labels: Iterable[Any],
        val_images: Iterable[Any] | None = None,
        val_labels: Iterable[Any] | None = None,
    ) -> MCUNetClassifier:
        """Deterministically train MCUNet on training split (never writes weight files)."""
        img_list = list(images)
        lbl_list = labels.tolist() if hasattr(labels, "tolist") else list(labels)
        if not img_list:
            raise ValueError("Training images must not be empty.")
        if len(img_list) != len(lbl_list):
            raise ValueError(
                f"Training images/labels length mismatch: {len(img_list)} != {len(lbl_list)}."
            )
        if self.config.reject_label is not None and any(
            lbl == self.config.reject_label for lbl in lbl_list
        ):
            raise ValueError("Training labels must not contain reject_label.")

        classes = tuple(dict.fromkeys(lbl_list))
        if len(classes) < 2:
            raise ValueError(f"MCUNet training requires at least 2 classes, got {len(classes)}.")
        self._classes = classes
        self._class_to_idx = {cls: i for i, cls in enumerate(classes)}
        self._fitted_config = replace(self.config, num_classes=len(classes))

        target_hw = self._fitted_config.input_resolution
        in_c = self._fitted_config.in_channels
        train_chw = [_image_to_chw_float(im, target_hw, in_c) for im in img_list]
        train_idx = [self._class_to_idx[lbl] for lbl in lbl_list]

        val_chw: list[list[list[list[float]]]] | None = None
        val_idx: list[int] | None = None
        if val_images is not None and val_labels is not None:
            v_imgs = list(val_images)
            v_lbls = val_labels.tolist() if hasattr(val_labels, "tolist") else list(val_labels)
            if v_imgs and len(v_imgs) == len(v_lbls) and all(
                lbl in self._class_to_idx for lbl in v_lbls
            ):
                val_chw = [_image_to_chw_float(im, target_hw, in_c) for im in v_imgs]
                val_idx = [self._class_to_idx[lbl] for lbl in v_lbls]

        if self.resolved_backend == "torch":
            self.history_ = self._fit_torch(train_chw, train_idx, val_chw, val_idx)
        else:
            self.history_ = self._fit_stdlib(train_chw, train_idx, val_chw, val_idx)
        self._is_fitted = True
        return self

    def predict_proba_one(self, image: Any, op_counter: Any = None) -> dict[Any, float]:
        """Return class probability mapping for a single image."""
        if not self._is_fitted or self._model is None:
            raise RuntimeError("MCUNetClassifier must be fitted before calling predict_proba_one.")

        chw = _image_to_chw_float(
            image,
            self._fitted_config.input_resolution,
            self._fitted_config.in_channels,
        )
        if self.resolved_backend == "torch":
            assert torch is not None
            device = torch.device(self._fitted_config.device)
            with torch.no_grad():
                tensor = torch.tensor([chw], dtype=torch.float32, device=device)
                logits = self._model(tensor)[0].cpu().tolist()
            probs = _softmax([float(v) for v in logits])
            if op_counter is not None:
                comp = self.complexity()
                op_counter.add_flops(comp.total_flops)
                op_counter.add_memory_reads(comp.total_params)
        else:
            probs = self._model.predict_proba(chw, op_counter=op_counter)

        return {
            cls: prob for cls, prob in zip(self._classes, probs, strict=True)
        }

    def predict_one(self, image: Any, op_counter: Any = None) -> Any:
        """Predict class label (or reject_label when confidence is below threshold)."""
        proba = self.predict_proba_one(image, op_counter=op_counter)
        best_cls = max(self._classes, key=lambda c: proba[c])
        best_prob = proba[best_cls]
        if op_counter is not None:
            op_counter.add_comparisons(len(self._classes))
        if self._fitted_config.reject_confidence_threshold is not None:
            if op_counter is not None:
                op_counter.add_comparisons(1)
            if best_prob < self._fitted_config.reject_confidence_threshold:
                return self._fitted_config.reject_label
        return best_cls

    def predict(self, images: Iterable[Any], op_counter: Any = None) -> list[Any]:
        """Predict class labels for an iterable of images."""
        return [self.predict_one(img, op_counter=op_counter) for img in images]

    def complexity(self) -> MCUNetComplexity:
        """Return analytical parameter, MAC, FLOP, and weight footprint summary."""
        return estimate_mcunet_complexity(self._fitted_config)

    def estimate_static_bytes(self) -> int:
        """Return FP32 weight footprint in bytes for MemoryReport."""
        return self.complexity().fp32_weight_bytes


def _unpack_samples_or_pair(payload: Any) -> tuple[list[Any], list[Any]]:
    """Unpack either a ``(images, labels)`` pair or a sequence of ``DatasetSample``."""
    if (
        isinstance(payload, Sequence)
        and not isinstance(payload, (str, bytes))
        and len(payload) == 2
        and not (hasattr(payload[0], "image") and hasattr(payload[0], "label"))
    ):
        imgs, lbls = payload[0], payload[1]
        img_list = list(imgs)
        lbl_list = lbls.tolist() if hasattr(lbls, "tolist") else list(lbls)
        return img_list, lbl_list

    samples = list(payload)
    if samples and all(hasattr(s, "image") and hasattr(s, "label") for s in samples):
        return [s.image for s in samples], [s.label for s in samples]
    raise ValueError(
        "Expected (images, labels) pair or non-empty sequence of DatasetSample objects."
    )


def evaluate_mcunet_baseline(
    model: MCUNetClassifier,
    test_images: Sequence[Any],
    test_labels: Iterable[Any],
    *,
    dataset_name: str = "synthetic",
    labels: Iterable[Any] | None = None,
    resolution_splits: Mapping[tuple[int, int], Any] | None = None,
    robustness_splits: Mapping[str, Mapping[Any, Any]] | None = None,
    warmup: int = 1,
    repeats: int = 1,
    confidence: float = 0.95,
    n_resamples: int = 1000,
    seed: int = 42,
) -> Any:
    """Evaluate a fitted MCUNetClassifier using the shared 13-metric harness."""
    metrics_mod = _load_metrics_module()
    test_img_list = list(test_images)
    test_lbl_list = (
        test_labels.tolist() if hasattr(test_labels, "tolist") else list(test_labels)
    )
    if not test_img_list:
        raise ValueError("test_images must not be empty.")
    if len(test_img_list) != len(test_lbl_list):
        raise ValueError(
            "test_images/test_labels length mismatch: "
            f"{len(test_img_list)} != {len(test_lbl_list)}."
        )

    comp_info = model.complexity()
    y_pred, latency_rep = metrics_mod.measure_latency(
        model.predict_one,
        test_img_list,
        warmup=warmup,
        repeats=repeats,
        confidence=confidence,
        seed=seed,
    )
    _, complexity_rep = metrics_mod.measure_ops(
        lambda img, counter: model.predict_one(img, op_counter=counter),
        test_img_list,
        big_o="O(MACs)",
        notes=(
            f"M3 MCUNet ({model.resolved_backend}, params={comp_info.total_params}, "
            f"macs={comp_info.total_macs})"
        ),
    )
    _, memory_rep = metrics_mod.measure_memory(
        lambda: model.predict(test_img_list),
        static_bytes=model.estimate_static_bytes(),
    )

    res_scalability = None
    if resolution_splits:
        res_points: list[Any] = []
        for (height, width), res_payload in resolution_splits.items():
            res_img_list, res_lbl_list = _unpack_samples_or_pair(res_payload)
            res_pred, res_lat = metrics_mod.measure_latency(
                model.predict_one,
                res_img_list,
                warmup=0,
                repeats=1,
                confidence=confidence,
                seed=seed,
            )
            _, res_ops = metrics_mod.measure_ops(
                lambda img, counter: model.predict_one(img, op_counter=counter),
                res_img_list,
                big_o="O(MACs)",
            )
            _, res_mem = metrics_mod.measure_memory(
                lambda imgs=res_img_list: model.predict(imgs),
                static_bytes=model.estimate_static_bytes(),
            )
            cls_rep = metrics_mod.compute_classification_metrics(
                res_lbl_list,
                res_pred,
                labels=labels,
                reject_label=model.config.reject_label,
            )
            res_points.append(
                metrics_mod.ResolutionPoint(
                    height=height,
                    width=width,
                    pixel_count=height * width,
                    accuracy=cls_rep.accuracy,
                    macro_f1=cls_rep.macro_f1,
                    rejection_rate=cls_rep.rejection_rate,
                    mean_ms_per_image=res_lat.mean_ms_per_image,
                    ops_per_image=res_ops.ops_per_image,
                    total_peak_mb=res_mem.total_peak_mb,
                )
            )
        res_scalability = metrics_mod.evaluate_resolution_scalability(
            res_points,
            timing_metadata=latency_rep.timing_metadata,
        )

    rob_curves: dict[str, Any] = {}
    if robustness_splits:
        for pert, level_map in robustness_splits.items():
            level_preds: dict[Any, tuple[list[Any], list[Any]]] = {}
            for lvl, lvl_payload in level_map.items():
                lvl_img_list, lvl_lbl_list = _unpack_samples_or_pair(lvl_payload)
                lvl_pred = model.predict(lvl_img_list)
                level_preds[lvl] = (lvl_lbl_list, lvl_pred)
            rob_curves[pert] = metrics_mod.evaluate_robustness_curve(
                pert,
                level_preds,
                labels=labels,
                reject_label=model.config.reject_label,
                confidence=confidence,
                n_resamples=n_resamples,
                seed=seed,
            )

    return metrics_mod.build_evaluation_report(
        method_id="M3_MCUNET",
        dataset_name=dataset_name,
        y_true=test_lbl_list,
        y_pred=y_pred,
        labels=labels,
        reject_label=model.config.reject_label,
        latency=latency_rep,
        complexity=complexity_rep,
        memory=memory_rep,
        resolution_scalability=res_scalability,
        robustness_curves=rob_curves,
        confidence=confidence,
        n_resamples=n_resamples,
        seed=seed,
    )


def _get_bundle_field(bundle: Any, name: str, default: Any = None) -> Any:
    if isinstance(bundle, Mapping):
        return bundle.get(name, default)
    return getattr(bundle, name, default)


def evaluate_dataset_split(
    split_bundle: Any,
    config: MCUNetConfig | None = None,
    *,
    resolution_splits: Mapping[tuple[int, int], Any] | None = None,
    robustness_splits: Mapping[str, Mapping[Any, Any]] | None = None,
    warmup: int = 1,
    repeats: int = 1,
    confidence: float = 0.95,
    n_resamples: int = 1000,
    seed: int = 42,
) -> tuple[MCUNetClassifier, Any]:
    """Fit and evaluate M3 MCUNet on a ``DatasetSplit`` or split bundle."""
    val_images = None
    val_labels = None
    if hasattr(split_bundle, "get_images_and_labels"):
        train_images, train_labels = split_bundle.get_images_and_labels("train")
        test_images, test_labels = split_bundle.get_images_and_labels("test")
        if getattr(split_bundle, "val", None):
            val_images, val_labels = split_bundle.get_images_and_labels("val")
        dataset_name = getattr(split_bundle, "dataset_name", "synthetic")
        labels = getattr(split_bundle, "labels", None)
    else:
        train_images = _get_bundle_field(split_bundle, "train_images")
        train_labels = _get_bundle_field(split_bundle, "train_labels")
        val_images = _get_bundle_field(split_bundle, "val_images")
        val_labels = _get_bundle_field(split_bundle, "val_labels")
        test_images = _get_bundle_field(split_bundle, "test_images")
        test_labels = _get_bundle_field(split_bundle, "test_labels")
        dataset_name = _get_bundle_field(split_bundle, "dataset_name", "synthetic")
        labels = _get_bundle_field(split_bundle, "labels")
        if (
            train_images is None
            or train_labels is None
            or test_images is None
            or test_labels is None
        ):
            raise ValueError(
                "split_bundle must provide train_images, train_labels, "
                "test_images, and test_labels."
            )

    res_splits = (
        resolution_splits
        if resolution_splits is not None
        else _get_bundle_field(split_bundle, "resolution_splits")
    )
    rob_splits = (
        robustness_splits
        if robustness_splits is not None
        else _get_bundle_field(split_bundle, "robustness_splits")
    )

    classifier = MCUNetClassifier(config=config).fit(
        train_images,
        train_labels,
        val_images=val_images,
        val_labels=val_labels,
    )
    report = evaluate_mcunet_baseline(
        classifier,
        test_images,
        test_labels,
        dataset_name=dataset_name,
        labels=labels,
        resolution_splits=res_splits,
        robustness_splits=rob_splits,
        warmup=warmup,
        repeats=repeats,
        confidence=confidence,
        n_resamples=n_resamples,
        seed=seed,
    )
    return classifier, report


def main(argv: Sequence[str] | None = None) -> int:
    """Run a quick M3 MCUNet baseline benchmark on synthetic dataset splits."""
    parser = argparse.ArgumentParser(
        description="Evaluate M3 MCUNet baseline on synthetic shapes."
    )
    parser.add_argument("--samples-per-class", type=int, default=6)
    parser.add_argument("--height", type=int, default=32)
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--width-mult", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--backend",
        choices=("auto", "torch", "stdlib"),
        default="auto",
    )
    args = parser.parse_args(argv)

    ds_mod = _load_dataset_prep_module()
    samples = ds_mod.generate_synthetic_dataset(
        samples_per_class=args.samples_per_class,
        classes=("circle", "rectangle", "triangle", "star"),
        resolution=(args.height, args.width),
        grayscale=False,
        seed=args.seed,
    )
    split = ds_mod.stratified_split(samples, seed=args.seed, dataset_name="synthetic")
    cfg = MCUNetConfig(
        in_channels=3,
        num_classes=len(split.class_names),
        input_resolution=(args.height, args.width),
        width_mult=args.width_mult,
        epochs=args.epochs,
        seed=args.seed,
        backend=args.backend,
    )
    clf, report = evaluate_dataset_split(
        split,
        config=cfg,
        warmup=0,
        repeats=1,
        n_resamples=60,
        seed=args.seed,
    )
    comp = clf.complexity()
    summary = {
        "method_id": report.method_id,
        "dataset_name": report.dataset_name,
        "backend": clf.resolved_backend,
        "total_params": comp.total_params,
        "total_macs": comp.total_macs,
        "fp32_weight_kb": comp.fp32_weight_bytes / 1024.0,
        "accuracy": report.classification.accuracy,
        "macro_f1": report.classification.macro_f1,
        "mean_ms_per_image": report.latency.mean_ms_per_image,
        "ops_per_image": report.complexity.ops_per_image,
        "is_embedded_timing": report.timing_metadata.is_embedded_timing,
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
