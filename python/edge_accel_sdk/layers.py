"""[PYTORCH BRIDGE] ``torch.autograd.Function`` + ``nn.Module`` glue.

No neuron math lives here: the forward/backward equations come from a ``NeuronKernel``
(kernels.py). When an accelerator is attached, the forward pass runs on the C/C++
runtime and the backward pass uses the kernel's surrogate gradient on a float shadow
trace (straight-through estimator) — i.e. hardware-in-the-loop training.
"""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn

from .compiler import compile_linear, input_scale_for, quantize_symmetric
from .device import AcceleratorDevice
from .exceptions import ShapeMismatchError
from .kernels import DEFAULT_KERNEL, KernelTrace, NeuronKernel


class SpikingLinearFunction(torch.autograd.Function):
    """Fused ``inputs @ weight.T`` + neuron dynamics with a custom backward."""

    @staticmethod
    def forward(
        ctx: Any,
        inputs: torch.Tensor,
        weight: torch.Tensor,
        kernel: NeuronKernel,
        accelerator: AcceleratorDevice | None,
    ) -> torch.Tensor:
        trace = kernel.forward(torch.matmul(inputs, weight.t()))
        if accelerator is None:
            spikes = trace.spikes
        else:
            spikes = _run_on_accelerator(inputs, weight, kernel, accelerator).to(inputs.dtype)
        ctx.kernel = kernel
        ctx.save_for_backward(inputs, weight, trace.spikes, trace.membrane)
        return spikes

    @staticmethod
    def backward(
        ctx: Any, grad_spikes: torch.Tensor
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, None, None]:
        inputs, weight, spikes, membrane = ctx.saved_tensors
        kernel: NeuronKernel = ctx.kernel
        grad_current = kernel.backward(grad_spikes, KernelTrace(spikes=spikes, membrane=membrane))

        grad_inputs = grad_weight = None
        if ctx.needs_input_grad[0]:
            grad_inputs = torch.matmul(grad_current, weight)
        if ctx.needs_input_grad[1]:
            grad_weight = grad_current.flatten(0, -2).t() @ inputs.flatten(0, -2)
        return grad_inputs, grad_weight, None, None


class SpikingLinear(nn.Module):
    """Bias-free linear layer followed by a neuron model. Input/output: [B, T, features]."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        kernel: NeuronKernel = DEFAULT_KERNEL,
        init_gain: float = 1.0,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.kernel = kernel
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.accelerator: AcceleratorDevice | None = None
        bound = init_gain * math.sqrt(3.0 / in_features)
        nn.init.uniform_(self.weight, -bound, bound)

    def attach_accelerator(self, accelerator: AcceleratorDevice | None) -> SpikingLinear:
        """Run the forward pass on ``accelerator`` (None reverts to the PyTorch reference)."""
        self.accelerator = accelerator
        return self

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if inputs.dim() != 3 or inputs.shape[-1] != self.in_features:
            raise ShapeMismatchError(
                f"expected input [batch, time, {self.in_features}], got {tuple(inputs.shape)}"
            )
        out = SpikingLinearFunction.apply(inputs, self.weight, self.kernel, self.accelerator)
        assert isinstance(out, torch.Tensor)
        return out

    def extra_repr(self) -> str:
        return f"in_features={self.in_features}, out_features={self.out_features}, kernel={self.kernel}"


def _run_on_accelerator(
    inputs: torch.Tensor, weight: torch.Tensor, kernel: NeuronKernel, accelerator: AcceleratorDevice
) -> torch.Tensor:
    compiled = compile_linear(weight, kernel, input_scale=input_scale_for(inputs))
    inputs_q = quantize_symmetric(inputs, scale=compiled.input_scale).values
    return compiled.run(accelerator, inputs_q)
