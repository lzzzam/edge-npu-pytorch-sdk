"""Train a tiny 2-layer SNN on synthetic vibration frames, then deploy it on the simulated NPU."""

from __future__ import annotations

import torch
from torch import nn

from edge_accel_sdk import SimulatedAccelerator, SpikingLinear, compile_model
from edge_accel_sdk.datasets import make_vibration_dataset


def spike_count_accuracy(spikes: torch.Tensor, labels: torch.Tensor) -> float:
    return float((spikes.float().sum(dim=1).argmax(dim=1) == labels).float().mean())


def test_train_compile_and_deploy() -> None:
    torch.manual_seed(0)
    train_x, train_y = make_vibration_dataset(512, seed=0)
    test_x, test_y = make_vibration_dataset(256, seed=1)

    model = nn.Sequential(SpikingLinear(16, 32, init_gain=2.0), SpikingLinear(32, 2, init_gain=2.0))
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    for _ in range(15):
        for batch in torch.randperm(len(train_x)).split(64):
            logits = model(train_x[batch]).sum(dim=1)  # rate decoding: spike counts
            loss = nn.functional.cross_entropy(logits, train_y[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    with torch.no_grad():
        float_accuracy = spike_count_accuracy(model(test_x), test_y)

    compiled = compile_model(model, calibration_inputs=train_x)
    with SimulatedAccelerator() as device:
        hardware_spikes = compiled.run(device, test_x)
    hardware_accuracy = spike_count_accuracy(hardware_spikes, test_y)

    assert float_accuracy >= 0.9
    assert hardware_accuracy >= 0.85
    assert abs(float_accuracy - hardware_accuracy) <= 0.05
