"""C backend vs. Python reference equivalence, surrogate-gradient correctness and HIL gradient flow."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import pytest
import torch

from edge_accel_sdk import (
    CompilationError,
    LayerConfig,
    LIFKernel,
    SimulatedAccelerator,
    SpikingLinear,
    compile_linear,
    compile_model,
    quantize_symmetric,
)


@pytest.fixture
def device() -> Iterator[SimulatedAccelerator]:
    with SimulatedAccelerator(sram_bytes=1 << 20) as dev:
        yield dev


@pytest.mark.parametrize("decay_alpha", [0, 64, 115, 127, 128])
@pytest.mark.parametrize(("batch", "steps", "n_in", "n_out"), [(1, 1, 1, 1), (3, 17, 33, 5), (8, 32, 64, 16)])
def test_c_kernel_matches_python_reference_exactly(
    device: SimulatedAccelerator, batch: int, steps: int, n_in: int, n_out: int, decay_alpha: int
) -> None:
    gen = torch.Generator().manual_seed(batch * 1000 + steps + decay_alpha)
    inputs = torch.randint(-128, 128, (batch, steps, n_in), generator=gen, dtype=torch.int8)
    weights = torch.randint(-128, 128, (n_out, n_in), generator=gen, dtype=torch.int8)
    threshold = int(torch.randint(1, 40 * n_in * 64, (1,), generator=gen))
    config = LayerConfig(in_features=n_in, out_features=n_out, threshold=threshold, decay_alpha=decay_alpha)

    device.configure(config)
    hardware = device.run_kernel(inputs, weights)
    reference = LIFKernel().reference_int(inputs, weights, threshold=threshold, decay_alpha=decay_alpha)
    assert torch.equal(hardware, reference)


@pytest.mark.parametrize(("sign", "decay_alpha"), [(1, 128), (-1, 127)])
def test_c_kernel_matches_reference_under_int32_saturation(
    device: SimulatedAccelerator, sign: int, decay_alpha: int
) -> None:
    # 512 * 127 * 127 per step drives the membrane past +/- 2**31 within ~300 steps.
    n_in, steps = 512, 300
    inputs = torch.full((1, steps, n_in), 127, dtype=torch.int8)
    weights = torch.full((2, n_in), 127 * sign, dtype=torch.int8)
    config = LayerConfig(in_features=n_in, out_features=2, threshold=2**31 - 1, decay_alpha=decay_alpha)

    device.configure(config)
    hardware = device.run_kernel(inputs, weights)
    reference = LIFKernel().reference_int(
        inputs, weights, threshold=config.threshold, decay_alpha=decay_alpha
    )
    assert torch.equal(hardware, reference)
    assert bool(hardware.any()) == (sign > 0)


def _autograd_lif(current: torch.Tensor, kernel: LIFKernel) -> torch.Tensor:
    """Independent formulation: Heaviside forward, fast-sigmoid backward via the STE trick."""

    def fast_sigmoid(x: torch.Tensor) -> torch.Tensor:  # d/dx = 1 / (k|x| + 1)^2
        return x / (kernel.surrogate_slope * x.abs() + 1.0)

    v = torch.zeros_like(current[:, 0])
    spikes = []
    for t in range(current.shape[1]):
        v = kernel.beta * v + current[:, t]
        x = v - kernel.threshold
        s = (x >= 0).to(x.dtype) + fast_sigmoid(x) - fast_sigmoid(x).detach()
        spikes.append(s)
        v = v * (1.0 - s.detach())
    return torch.stack(spikes, dim=1)


def test_custom_backward_matches_autograd_formulation() -> None:
    torch.manual_seed(0)
    kernel = LIFKernel(threshold=1.0, beta=0.8, surrogate_slope=5.0)
    layer = SpikingLinear(6, 4, kernel=kernel, init_gain=3.0)
    inputs = torch.randn(3, 12, 6, requires_grad=True)
    upstream = torch.randn(3, 12, 4)

    out = layer(inputs)
    (out * upstream).sum().backward()
    assert inputs.grad is not None
    assert layer.weight.grad is not None

    inputs_ref = inputs.detach().clone().requires_grad_(True)
    weight_ref = layer.weight.detach().clone().requires_grad_(True)
    out_ref = _autograd_lif(inputs_ref @ weight_ref.t(), kernel)
    (out_ref * upstream).sum().backward()

    torch.testing.assert_close(out, out_ref.detach())  # STE adds f(x) - f(x): equal up to rounding
    torch.testing.assert_close(inputs.grad, inputs_ref.grad)
    torch.testing.assert_close(layer.weight.grad, weight_ref.grad)
    assert layer.weight.grad.abs().sum() > 0


def test_hardware_in_the_loop_forward_and_gradients(device: SimulatedAccelerator) -> None:
    torch.manual_seed(1)
    layer = SpikingLinear(16, 8, init_gain=2.0)
    inputs = torch.randn(4, 10, 16)

    reference_out = layer(inputs)
    reference_out.sum().backward()
    reference_grad = layer.weight.grad.clone()  # type: ignore[union-attr]
    layer.weight.grad = None

    layer.attach_accelerator(device)
    hardware_out = layer(inputs)
    hardware_out.sum().backward()

    compiled = compile_model(layer, inputs)
    assert torch.equal(hardware_out.to(torch.int8), compiled.run(device, inputs))
    assert set(hardware_out.unique().tolist()) <= {0.0, 1.0}
    # Quantization changes a few spikes, not the overall activity.
    assert (hardware_out != reference_out).float().mean() < 0.1
    # Backward runs on the float shadow trace, so gradients match the reference path.
    torch.testing.assert_close(layer.weight.grad, reference_grad)


def test_quantization_and_register_packing() -> None:
    weight = torch.tensor([[0.5, -1.0], [0.25, 0.0]])
    quantized = quantize_symmetric(weight)
    assert quantized.values.dtype == torch.int8
    assert quantized.values.tolist() == [[64, -127], [32, 0]]
    assert (quantized.dequantize() - weight).abs().max() <= quantized.scale / 2

    kernel = LIFKernel(threshold=1.0, beta=0.9)
    layer = compile_linear(weight, kernel, input_scale=0.5)
    assert layer.config.decay_alpha == round(0.9 * 128)
    assert layer.config.threshold == round(1.0 / (quantized.scale * 0.5))
    with pytest.raises(CompilationError):
        compile_linear(weight, LIFKernel(threshold=1e-9), input_scale=1.0)


def test_compiler_rejects_unsupported_models_and_kernels(device: SimulatedAccelerator) -> None:
    with pytest.raises(CompilationError, match="Linear"):
        compile_model(torch.nn.Sequential(torch.nn.Linear(4, 4)), torch.randn(1, 2, 4))

    @dataclass(frozen=True)
    class OtherKernel(LIFKernel):
        @property
        def name(self) -> str:
            return "relu_linear"

    compiled = compile_model(SpikingLinear(4, 2, kernel=OtherKernel()), torch.randn(1, 2, 4))
    with pytest.raises(CompilationError, match="relu_linear"):
        compiled.run(device, torch.randn(1, 2, 4))
