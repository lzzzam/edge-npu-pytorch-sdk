"""OOP device lifecycle, register semantics and error handling of the simulated accelerator."""

from __future__ import annotations

import threading
from collections.abc import Iterator

import numpy as np
import pytest
import torch

from edge_accel_sdk import (
    ConfigurationError,
    Ctrl,
    DeviceError,
    DeviceNotOpenError,
    DeviceNotReadyError,
    DeviceTimeoutError,
    ErrorCode,
    KernelExecutionError,
    LayerConfig,
    LIFKernel,
    MemoryAlignmentError,
    Register,
    RegisterAccessError,
    ShapeMismatchError,
    SimulatedAccelerator,
    SramOverflowError,
    Status,
    TensorLayoutError,
    _core,
)

CONFIG = LayerConfig(in_features=4, out_features=2, threshold=50, decay_alpha=100)


@pytest.fixture
def device() -> Iterator[SimulatedAccelerator]:
    with SimulatedAccelerator() as dev:
        dev.configure(CONFIG)
        yield dev


def random_job(batch: int = 2, steps: int = 3, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    inputs = torch.randint(-128, 128, (batch, steps, CONFIG.in_features), generator=gen, dtype=torch.int8)
    weights = torch.randint(
        -128, 128, (CONFIG.out_features, CONFIG.in_features), generator=gen, dtype=torch.int8
    )
    return inputs, weights


def test_python_register_map_matches_cpp_header() -> None:
    assert {r.name: r.value for r in Register} == _core.REGISTER_OFFSETS
    assert {f.name: f.value for f in Ctrl} == _core.CTRL_BITS
    assert {f.name: f.value for f in Status} == _core.STATUS_BITS
    assert {e.name: e.value for e in ErrorCode} == _core.ERROR_CODES


def test_context_manager_enables_and_releases_device() -> None:
    dev = SimulatedAccelerator()
    with pytest.raises(DeviceNotOpenError):
        dev.read_register(Register.STATUS)

    with dev:
        assert dev.read_register(Register.CTRL) == Ctrl.ENABLE
        assert Status.READY in dev.status
        assert dev.kernel_name == "lif_snn"
        with pytest.raises(DeviceError, match="already open"):
            dev.open()
    assert not dev.is_open

    def fail_inside_session() -> None:
        with dev:
            raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        fail_inside_session()
    assert not dev.is_open  # closed even though the block raised
    dev.close()  # idempotent


def test_register_read_write_and_soft_reset(device: SimulatedAccelerator) -> None:
    assert device.read_register(Register.THRESHOLD) == 50
    device.write_register(Register.TIMESTEPS, 7)
    assert device.read_register(Register.TIMESTEPS) == 7

    device.write_register(Register.CYCLE_COUNT, 123)  # read-only: ignored
    assert device.cycle_count == 0

    with pytest.raises(RegisterAccessError):
        device.write_register(Register.THRESHOLD, -1)
    with pytest.raises(RegisterAccessError):
        device.read_register(0x02)  # type: ignore[arg-type]

    device.soft_reset()
    assert device.read_register(Register.IN_FEATURES) == 0
    assert device.read_register(Register.CTRL) == Ctrl.ENABLE


def test_layer_config_validates_ranges() -> None:
    with pytest.raises(ConfigurationError):
        LayerConfig(in_features=4, out_features=2, threshold=0, decay_alpha=10)
    with pytest.raises(ConfigurationError):
        LayerConfig(in_features=4, out_features=2, threshold=1, decay_alpha=129)
    with pytest.raises(ConfigurationError):
        LayerConfig(in_features=0, out_features=2, threshold=1, decay_alpha=10)


def test_run_kernel_matches_reference_and_updates_status(device: SimulatedAccelerator) -> None:
    inputs, weights = random_job()
    out = device.run_kernel(inputs, weights)

    expected = LIFKernel().reference_int(
        inputs, weights, threshold=CONFIG.threshold, decay_alpha=CONFIG.decay_alpha
    )
    assert out.dtype == torch.int8
    assert torch.equal(out, expected)
    assert Status.DONE in device.status
    assert device.cycle_count > 0
    assert device.read_register(Register.BATCH) == 2
    assert device.read_register(Register.TIMESTEPS) == 3


def test_bridge_is_zero_copy() -> None:
    driver = _core.DeviceDriver()
    for reg, value in {**CONFIG.register_values(), Register.BATCH: 1, Register.TIMESTEPS: 3}.items():
        driver.write_register(reg, value)
    driver.write_register(Register.CTRL, Ctrl.ENABLE)

    inputs, weights = random_job(batch=1)
    output = torch.full((1, 3, CONFIG.out_features), -1, dtype=torch.int8)
    output_view = output.numpy()
    assert output_view.ctypes.data == output.data_ptr()  # same memory, no copy

    driver.run(inputs.numpy(), weights.numpy(), output_view)
    assert bool((output >= 0).all())  # the C kernel wrote straight into torch storage


def test_tensor_layout_errors(device: SimulatedAccelerator) -> None:
    inputs, weights = random_job()
    with pytest.raises(TensorLayoutError, match="int8"):
        device.run_kernel(inputs.float(), weights)
    with pytest.raises(TensorLayoutError, match="contiguous"):
        device.run_kernel(inputs, weights.t().contiguous().t())
    with pytest.raises(TensorLayoutError, match="int8"):
        _core.DeviceDriver().run(
            np.zeros(4, dtype=np.int16),
            np.zeros(4, dtype=np.int8),
            np.zeros(4, dtype=np.int8),
        )


def test_misaligned_buffer_raises_alignment_error(device: SimulatedAccelerator) -> None:
    _, weights = random_job()
    storage = torch.zeros(1 + 3 * CONFIG.in_features, dtype=torch.int8)
    misaligned = storage[1:].view(1, 3, CONFIG.in_features)  # contiguous, but offset by 1 byte
    assert misaligned.is_contiguous()

    with pytest.raises(MemoryAlignmentError) as excinfo:
        device.run_kernel(misaligned, weights)
    assert excinfo.value.err_code == ErrorCode.ALIGNMENT
    assert Status.ERROR in device.status

    device.write_register(Register.STATUS, Status.ERROR)  # W1C
    assert device.error_code == ErrorCode.NONE


def test_shape_mismatch_is_caught_before_the_device(device: SimulatedAccelerator) -> None:
    inputs, _ = random_job()
    wrong = torch.zeros(4, 2, dtype=torch.int8)  # same byte count as (2, 4), wrong shape
    with pytest.raises(ShapeMismatchError):
        device.run_kernel(inputs, wrong)
    with pytest.raises(ShapeMismatchError):
        device.run_kernel(inputs[0], wrong)


def test_sram_and_watchdog_limits() -> None:
    inputs, weights = random_job(batch=8, steps=8)
    with SimulatedAccelerator(sram_bytes=128) as dev:
        dev.configure(CONFIG)
        with pytest.raises(SramOverflowError) as excinfo:
            dev.run_kernel(inputs, weights)
        assert excinfo.value.err_code == ErrorCode.SRAM_OVERFLOW

    with SimulatedAccelerator(watchdog_cycles=64, macs_per_cycle=1) as dev:
        dev.configure(CONFIG)
        with pytest.raises(DeviceTimeoutError):
            dev.run_kernel(inputs, weights)


def test_disabled_device_and_kernel_errors(device: SimulatedAccelerator) -> None:
    inputs, weights = random_job()
    device.write_register(Register.CTRL, 0)
    with pytest.raises(DeviceNotReadyError):
        device.run_kernel(inputs, weights)

    device.write_register(Register.CTRL, Ctrl.ENABLE)
    device.write_register(Register.DECAY_ALPHA, 200)  # bypasses LayerConfig validation
    with pytest.raises(KernelExecutionError) as excinfo:
        device.run_kernel(inputs, weights)
    assert excinfo.value.err_code == ErrorCode.KERNEL_BASE + 2  # KERNEL_ERR_BAD_CONFIG


def test_concurrent_jobs_on_separate_devices() -> None:
    """The GIL is released during kernel execution; parallel devices must stay correct."""
    results: dict[int, bool] = {}

    def worker(seed: int) -> None:
        inputs, weights = random_job(batch=16, steps=64, seed=seed)
        expected = LIFKernel().reference_int(
            inputs, weights, threshold=CONFIG.threshold, decay_alpha=CONFIG.decay_alpha
        )
        with SimulatedAccelerator() as dev:
            dev.configure(CONFIG)
            results[seed] = all(torch.equal(dev.run_kernel(inputs, weights), expected) for _ in range(20))

    threads = [threading.Thread(target=worker, args=(seed,)) for seed in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert results == dict.fromkeys(range(4), True)
