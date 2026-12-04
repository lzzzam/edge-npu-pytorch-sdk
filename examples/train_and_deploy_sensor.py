"""Walkthrough: PyTorch training -> int8 compilation -> C hardware-simulator inference.

Run with:  python examples/train_and_deploy_sensor.py
"""

from __future__ import annotations

import time

import torch
from torch import nn

from edge_accel_sdk import Register, SimulatedAccelerator, SpikingLinear, compile_model
from edge_accel_sdk.datasets import make_vibration_dataset

TIMESTEPS, FRAME_SIZE, HIDDEN = 16, 16, 32


def accuracy(spikes: torch.Tensor, labels: torch.Tensor) -> float:
    """Rate decoding: the output neuron with the most spikes wins."""
    return float((spikes.float().sum(dim=1).argmax(dim=1) == labels).float().mean())


def train(model: nn.Module, inputs: torch.Tensor, labels: torch.Tensor, epochs: int = 15) -> None:
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    for epoch in range(epochs):
        for batch in torch.randperm(len(inputs)).split(64):
            loss = nn.functional.cross_entropy(model(inputs[batch]).sum(dim=1), labels[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        if epoch % 5 == 4:
            print(f"  epoch {epoch + 1:2d}  loss {loss.item():.3f}")


def main() -> None:
    torch.manual_seed(0)
    train_x, train_y = make_vibration_dataset(512, timesteps=TIMESTEPS, frame_size=FRAME_SIZE, seed=0)
    test_x, test_y = make_vibration_dataset(256, timesteps=TIMESTEPS, frame_size=FRAME_SIZE, seed=1)

    print("1) Training a 2-layer spiking network in PyTorch (surrogate gradients)")
    model = nn.Sequential(
        SpikingLinear(FRAME_SIZE, HIDDEN, init_gain=2.0),
        SpikingLinear(HIDDEN, 2, init_gain=2.0),
    )
    train(model, train_x, train_y)
    with torch.no_grad():
        float_acc = accuracy(model(test_x), test_y)
    print(f"   float32 reference accuracy: {float_acc:.1%}")

    print("2) Compiling: float32 weights -> int8, threshold/decay -> fixed-point registers")
    compiled = compile_model(model, calibration_inputs=train_x)
    for i, layer in enumerate(compiled.layers):
        regs = {reg.name: value for reg, value in layer.config.register_values().items()}
        print(f"   layer {i}: weights {tuple(layer.weights.shape)} int8, registers {regs}")

    print("3) Deploying on the simulated accelerator (C kernel via zero-copy pybind11 bridge)")
    with SimulatedAccelerator() as device:
        start = time.perf_counter()
        hardware_spikes = compiled.run(device, test_x)
        elapsed_ms = (time.perf_counter() - start) * 1e3
        cycles = device.read_register(Register.CYCLE_COUNT)
        print(f"   kernel '{device.kernel_name}', status {device.status!r}, last job {cycles} cycles")
    hw_acc = accuracy(hardware_spikes, test_y)
    print(f"   int8 hardware accuracy:   {hw_acc:.1%}  ({elapsed_ms:.1f} ms host time)")
    agreement = float((hardware_spikes.float() == model(test_x).detach()).float().mean())
    print(f"   spike-level agreement with float model: {agreement:.1%}")


if __name__ == "__main__":
    main()
