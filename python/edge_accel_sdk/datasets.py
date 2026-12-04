"""Synthetic 1-D sensor data for demos and tests (no downloads, fully deterministic)."""

from __future__ import annotations

import math

import torch


def make_vibration_dataset(
    num_samples: int,
    *,
    timesteps: int = 16,
    frame_size: int = 16,
    noise: float = 0.1,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Accelerometer-style windows for healthy (0) vs. faulty (1) machine vibration.

    Each sample is a continuous signal cut into ``timesteps`` frames of ``frame_size``
    samples: a low-frequency hum for healthy machines, an added high-frequency bearing
    tone for faulty ones. Amplitude and phase are random, so the classifier has to
    detect spectral content rather than raw values.

    Returns ``(inputs [N, T, frame_size] float32, labels [N] int64)``.
    """
    gen = torch.Generator().manual_seed(seed)
    labels = torch.randint(0, 2, (num_samples,), generator=gen)
    t = torch.arange(timesteps * frame_size, dtype=torch.float32)

    amplitude = 0.5 + 0.5 * torch.rand(num_samples, 1, generator=gen)
    phase = 2 * math.pi * torch.rand(num_samples, 2, generator=gen)
    hum = torch.sin(2 * math.pi * 0.03 * t + phase[:, :1])
    tone = torch.sin(2 * math.pi * 0.23 * t + phase[:, 1:])
    signal = amplitude * (hum + labels.unsqueeze(1).float() * tone)
    signal = signal + noise * torch.randn(signal.shape, generator=gen)
    return signal.view(num_samples, timesteps, frame_size), labels
