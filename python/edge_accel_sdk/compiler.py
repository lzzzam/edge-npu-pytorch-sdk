"""[PLUMBING] Lower trained PyTorch layers to int8 weights and packed register values.

Quantization is symmetric per-tensor: ``w ≈ w_q * s_w`` and ``x ≈ x_q * s_x``, so the
integer synaptic current is ``I / (s_w * s_x)`` and the firing threshold is rescaled by
the same factor. The membrane decay ``beta`` becomes a Q0.7 ``DECAY_ALPHA``.
"""

from __future__ import annotations

import itertools
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import torch

from .device import AcceleratorDevice, LayerConfig
from .exceptions import CompilationError, ConfigurationError
from .kernels import NeuronKernel

INT8_LIMIT = 127
_I32_MAX = 2**31 - 1


@runtime_checkable
class CompilableLinear(Protocol):
    """Anything with an ``[out, in]`` weight and a neuron kernel, e.g. ``layers.SpikingLinear``."""

    weight: torch.Tensor
    kernel: NeuronKernel


@dataclass(frozen=True)
class QuantizedTensor:
    values: torch.Tensor  # int8, contiguous
    scale: float

    def dequantize(self) -> torch.Tensor:
        return self.values.to(torch.float32) * self.scale


def quantize_symmetric(tensor: torch.Tensor, *, scale: float | None = None) -> QuantizedTensor:
    """Quantize to int8 in [-127, 127]. If ``scale`` is None it is derived from max |tensor|."""
    tensor = tensor.detach().to(torch.float32)
    if scale is None:
        max_abs = float(tensor.abs().max()) if tensor.numel() else 0.0
        scale = max_abs / INT8_LIMIT if max_abs > 0 else 1.0
    if not scale > 0:
        raise CompilationError(f"quantization scale must be positive, got {scale}")
    values = torch.clamp(torch.round(tensor / scale), -INT8_LIMIT, INT8_LIMIT).to(torch.int8)
    return QuantizedTensor(values=values.contiguous(), scale=scale)


def input_scale_for(inputs: torch.Tensor) -> float:
    """Spike trains ({0, 1}) pass through unscaled; analog inputs use max-abs calibration."""
    inputs = inputs.detach()
    if bool(((inputs == 0) | (inputs == 1)).all()):
        return 1.0
    return quantize_symmetric(inputs).scale


@dataclass(frozen=True)
class CompiledLayer:
    config: LayerConfig
    weights: torch.Tensor  # int8 [out, in]
    weight_scale: float
    input_scale: float
    kernel_name: str

    def run(self, device: AcceleratorDevice, inputs: torch.Tensor) -> torch.Tensor:
        if device.kernel_name != self.kernel_name:
            raise CompilationError(
                f"layer was compiled for kernel '{self.kernel_name}' but the device runs "
                f"'{device.kernel_name}'"
            )
        device.configure(self.config)
        return device.run_kernel(inputs, self.weights)


@dataclass(frozen=True)
class CompiledModel:
    layers: tuple[CompiledLayer, ...]

    @property
    def input_scale(self) -> float:
        return self.layers[0].input_scale

    def quantize_input(self, inputs: torch.Tensor) -> torch.Tensor:
        return quantize_symmetric(inputs, scale=self.input_scale).values

    def run(self, device: AcceleratorDevice, inputs: torch.Tensor) -> torch.Tensor:
        """Float or int8 inputs [B, T, in] -> int8 output spikes [B, T, out] of the last layer."""
        hidden = inputs if inputs.dtype == torch.int8 else self.quantize_input(inputs)
        for layer in self.layers:
            hidden = layer.run(device, hidden)
        return hidden


def compile_linear(weight: torch.Tensor, kernel: NeuronKernel, *, input_scale: float) -> CompiledLayer:
    if weight.dim() != 2:
        raise CompilationError(f"expected a 2-D weight, got shape {tuple(weight.shape)}")
    quantized = quantize_symmetric(weight)
    current_scale = quantized.scale * input_scale
    threshold = round(kernel.threshold / current_scale)
    if not 1 <= threshold <= _I32_MAX:
        raise CompilationError(
            f"threshold {kernel.threshold} maps to {threshold} in fixed point, outside [1, 2**31-1]; "
            "rescale the weights or inputs"
        )
    out_features, in_features = weight.shape
    try:
        config = LayerConfig(
            in_features=in_features,
            out_features=out_features,
            threshold=threshold,
            decay_alpha=round(kernel.beta * 128),
        )
    except ConfigurationError as exc:
        raise CompilationError(str(exc)) from exc
    return CompiledLayer(
        config=config,
        weights=quantized.values,
        weight_scale=quantized.scale,
        input_scale=input_scale,
        kernel_name=kernel.name,
    )


def compile_model(model: torch.nn.Module, calibration_inputs: torch.Tensor) -> CompiledModel:
    """Compile a single spiking layer or an ``nn.Sequential`` of them.

    ``calibration_inputs`` (representative float data [B, T, in]) fixes the input scale of the
    first layer; deeper layers consume spikes and need no scaling.
    """
    modules: Iterable[torch.nn.Module] = list(model) if isinstance(model, torch.nn.Sequential) else [model]
    layers: list[CompiledLayer] = []
    input_scale = input_scale_for(calibration_inputs)
    for index, module in enumerate(modules):
        if not isinstance(module, CompilableLinear):
            raise CompilationError(
                f"layer {index} ({type(module).__name__}) is not supported by the accelerator"
            )
        layers.append(compile_linear(module.weight, module.kernel, input_scale=input_scale))
        input_scale = 1.0
    if not layers:
        raise CompilationError("model has no layers to compile")
    for previous, current in itertools.pairwise(layers):
        if previous.config.out_features != current.config.in_features:
            raise CompilationError("consecutive layers have mismatched feature sizes")
    return CompiledModel(layers=tuple(layers))
