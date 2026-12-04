"""[PLUGGABLE MATH] Python reference of the neuron model and its surrogate gradient.

Everything neuron-specific on the Python side lives here, mirroring cpp/src/lif_snn_kernel.c.
``layers.py`` only calls the ``NeuronKernel`` interface, so swapping the math (e.g. to a
quantized Linear+ReLU) means editing this file and the C kernel — nothing else.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import torch

from .exceptions import ConfigurationError

_I32_MIN = -(2**31)
_I32_MAX = 2**31 - 1


@dataclass(frozen=True)
class KernelTrace:
    """Forward-pass state saved for the backward pass."""

    spikes: torch.Tensor  # [B, T, N] in {0, 1}
    membrane: torch.Tensor  # [B, T, N] pre-reset membrane potential


class NeuronKernel(Protocol):
    """Strategy interface implemented by every neuron model."""

    @property
    def name(self) -> str:
        """Must equal the ``kernel_ops_t.name`` of the matching C kernel."""
        ...

    @property
    def threshold(self) -> float: ...

    @property
    def beta(self) -> float:
        """Per-step membrane retention factor in [0, 1]."""
        ...

    def forward(self, current: torch.Tensor) -> KernelTrace:
        """Float forward pass. ``current``: synaptic input [B, T, N]."""
        ...

    def backward(self, grad_spikes: torch.Tensor, trace: KernelTrace) -> torch.Tensor:
        """Gradient of the loss w.r.t. ``current`` given the gradient w.r.t. the spikes."""
        ...

    def reference_int(
        self, inputs: torch.Tensor, weights: torch.Tensor, *, threshold: int, decay_alpha: int
    ) -> torch.Tensor:
        """Bit-exact model of the C kernel: int8 [B, T, in] x int8 [out, in] -> int8 [B, T, out]."""
        ...


@dataclass(frozen=True)
class LIFKernel:
    """Leaky Integrate-and-Fire neuron with a fast-sigmoid surrogate gradient.

    v[t] = beta * v[t-1] + I[t];  s[t] = H(v[t] - threshold);  v[t] <- 0 if s[t]
    """

    threshold: float = 1.0
    beta: float = 0.9
    surrogate_slope: float = 10.0

    def __post_init__(self) -> None:
        if self.threshold <= 0:
            raise ConfigurationError("threshold must be positive")
        if not 0.0 <= self.beta <= 1.0:
            raise ConfigurationError("beta must be in [0, 1]")
        if self.surrogate_slope <= 0:
            raise ConfigurationError("surrogate_slope must be positive")

    @property
    def name(self) -> str:
        return "lif_snn"

    def forward(self, current: torch.Tensor) -> KernelTrace:
        v = torch.zeros_like(current[:, 0])
        spikes, membrane = [], []
        for t in range(current.shape[1]):
            v = self.beta * v + current[:, t]
            s = (v >= self.threshold).to(current.dtype)
            membrane.append(v)
            spikes.append(s)
            v = v * (1.0 - s)
        return KernelTrace(spikes=torch.stack(spikes, dim=1), membrane=torch.stack(membrane, dim=1))

    def surrogate_grad(self, membrane: torch.Tensor) -> torch.Tensor:
        """d spike / d v, replacing the Heaviside's Dirac delta with a fast sigmoid derivative."""
        return 1.0 / (self.surrogate_slope * (membrane - self.threshold).abs() + 1.0) ** 2

    def backward(self, grad_spikes: torch.Tensor, trace: KernelTrace) -> torch.Tensor:
        # BPTT through v[t+1] = beta * (1 - s[t]) * v[t] + I[t+1], treating the reset as constant.
        surrogate = self.surrogate_grad(trace.membrane)
        grad_current = torch.empty_like(grad_spikes)
        grad_carry = torch.zeros_like(grad_spikes[:, 0])
        for t in reversed(range(grad_spikes.shape[1])):
            grad_v = grad_spikes[:, t] * surrogate[:, t] + grad_carry * (1.0 - trace.spikes[:, t])
            grad_current[:, t] = grad_v
            grad_carry = self.beta * grad_v
        return grad_current

    def reference_int(
        self, inputs: torch.Tensor, weights: torch.Tensor, *, threshold: int, decay_alpha: int
    ) -> torch.Tensor:
        current = torch.matmul(inputs.to(torch.int64), weights.to(torch.int64).t())
        v = torch.zeros_like(current[:, 0])
        out = torch.empty(current.shape, dtype=torch.int8)
        for t in range(current.shape[1]):
            leaked = torch.div(decay_alpha * v, 128, rounding_mode="floor")
            v = torch.clamp(leaked + current[:, t], _I32_MIN, _I32_MAX)
            fire = v >= threshold
            out[:, t] = fire.to(torch.int8)
            v = torch.where(fire, torch.zeros_like(v), v)
        return out


DEFAULT_KERNEL = LIFKernel()
