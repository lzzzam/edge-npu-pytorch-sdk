"""[PLUMBING] Object-oriented Hardware Abstraction Layer.

``AcceleratorDevice`` is the contract every backend implements (simulator today, a
UART/SPI-attached microcontroller tomorrow). ``SimulatedAccelerator`` drives the C++
runtime through the zero-copy pybind11 bridge.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass
from enum import IntEnum, IntFlag
from types import TracebackType
from typing import TYPE_CHECKING

import torch

from . import _core
from .exceptions import (
    ConfigurationError,
    DeviceError,
    DeviceNotOpenError,
    RegisterAccessError,
    ShapeMismatchError,
    TensorLayoutError,
)

if TYPE_CHECKING:
    from typing_extensions import Self

_U32_MAX = 0xFFFF_FFFF
_I32_MAX = 0x7FFF_FFFF


class Register(IntEnum):
    """MMIO register offsets (mirror of cpp/include/hw_registers.hpp)."""

    CTRL = 0x00
    STATUS = 0x04
    THRESHOLD = 0x08
    DECAY_ALPHA = 0x0C
    IN_FEATURES = 0x10
    OUT_FEATURES = 0x14
    TIMESTEPS = 0x18
    BATCH = 0x1C
    INPUT_ADDR = 0x20
    WEIGHT_ADDR = 0x24
    OUTPUT_ADDR = 0x28
    ERR_CODE = 0x2C
    CYCLE_COUNT = 0x30


class Ctrl(IntFlag):
    ENABLE = 1 << 0
    START = 1 << 1
    SOFT_RESET = 1 << 2


class Status(IntFlag):
    READY = 1 << 0
    BUSY = 1 << 1
    DONE = 1 << 2
    ERROR = 1 << 3


class ErrorCode(IntEnum):
    NONE = 0x00
    NOT_ENABLED = 0x01
    ALIGNMENT = 0x02
    SRAM_OVERFLOW = 0x03
    SHAPE = 0x04
    TIMEOUT = 0x05
    BAD_REGISTER = 0x06
    KERNEL_BASE = 0x80


@dataclass(frozen=True)
class LayerConfig:
    """Register-level description of one layer, as produced by the compiler."""

    in_features: int
    out_features: int
    threshold: int
    decay_alpha: int

    def __post_init__(self) -> None:
        if not (1 <= self.in_features <= _U32_MAX and 1 <= self.out_features <= _U32_MAX):
            raise ConfigurationError("in_features and out_features must be positive 32-bit values")
        if not 1 <= self.threshold <= _I32_MAX:
            raise ConfigurationError(f"threshold {self.threshold} must be in [1, 2**31 - 1]")
        if not 0 <= self.decay_alpha <= 128:
            raise ConfigurationError(f"decay_alpha {self.decay_alpha} must be in [0, 128] (Q0.7)")

    def register_values(self) -> dict[Register, int]:
        return {
            Register.IN_FEATURES: self.in_features,
            Register.OUT_FEATURES: self.out_features,
            Register.THRESHOLD: self.threshold & _U32_MAX,
            Register.DECAY_ALPHA: self.decay_alpha,
        }


class AcceleratorDevice(abc.ABC):
    """Abstract accelerator handle. Use as a context manager to guarantee power-down."""

    def __enter__(self) -> Self:
        self.open()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    @property
    @abc.abstractmethod
    def is_open(self) -> bool: ...

    @property
    @abc.abstractmethod
    def kernel_name(self) -> str:
        """Name of the compute kernel loaded on the device (e.g. ``"lif_snn"``)."""

    @abc.abstractmethod
    def open(self) -> None: ...

    @abc.abstractmethod
    def close(self) -> None: ...

    @abc.abstractmethod
    def read_register(self, register: Register) -> int: ...

    @abc.abstractmethod
    def write_register(self, register: Register, value: int) -> None: ...

    @abc.abstractmethod
    def run_kernel(self, inputs: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        """Run one job. ``inputs``: int8 [B, T, in]; ``weights``: int8 [out, in] -> int8 [B, T, out]."""

    def configure(self, config: LayerConfig) -> None:
        for register, value in config.register_values().items():
            self.write_register(register, value)

    def soft_reset(self) -> None:
        self.write_register(Register.CTRL, Ctrl.SOFT_RESET)
        self.write_register(Register.CTRL, Ctrl.ENABLE)

    @property
    def status(self) -> Status:
        return Status(self.read_register(Register.STATUS))

    @property
    def error_code(self) -> int:
        return self.read_register(Register.ERR_CODE)

    @property
    def cycle_count(self) -> int:
        return self.read_register(Register.CYCLE_COUNT)


class SimulatedAccelerator(AcceleratorDevice):
    """Accelerator backed by the C++ register-level simulator and the C compute kernel.

    A handle is not thread-safe at the job level (configure + run is a register sequence);
    use one handle per thread. Separate handles run in parallel since the GIL is released.
    """

    def __init__(
        self,
        *,
        sram_bytes: int = 256 * 1024,
        watchdog_cycles: int = 50_000_000,
        macs_per_cycle: int = 16,
    ) -> None:
        self._options = {
            "sram_bytes": sram_bytes,
            "watchdog_cycles": watchdog_cycles,
            "macs_per_cycle": macs_per_cycle,
        }
        self._driver: _core.DeviceDriver | None = None

    @property
    def is_open(self) -> bool:
        return self._driver is not None

    @property
    def kernel_name(self) -> str:
        return self._require_driver().kernel_name

    @property
    def sram_bytes(self) -> int:
        return self._options["sram_bytes"]

    def open(self) -> None:
        if self._driver is not None:
            raise DeviceError("device is already open")
        try:
            self._driver = _core.DeviceDriver(**self._options)
        except ValueError as exc:
            raise ConfigurationError(str(exc)) from exc
        self.write_register(Register.CTRL, Ctrl.ENABLE)

    def close(self) -> None:
        if self._driver is None:
            return
        self._driver.write_register(Register.CTRL, 0)
        self._driver = None  # releases the C++ DeviceDriver (RAII)

    def read_register(self, register: Register) -> int:
        return self._require_driver().read_register(int(register))

    def write_register(self, register: Register, value: int) -> None:
        if not 0 <= int(value) <= _U32_MAX:
            raise RegisterAccessError(f"value {value} for {Register(register).name} is not a uint32")
        self._require_driver().write_register(int(register), int(value))

    def run_kernel(self, inputs: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        driver = self._require_driver()
        _check_zero_copy_tensor(inputs, "inputs", ndim=3)
        _check_zero_copy_tensor(weights, "weights", ndim=2)

        batch, steps, in_features = inputs.shape
        out_features, weight_in = weights.shape
        expected = (self.read_register(Register.OUT_FEATURES), self.read_register(Register.IN_FEATURES))
        if (out_features, weight_in) != expected or in_features != weight_in:
            raise ShapeMismatchError(
                f"inputs {tuple(inputs.shape)} / weights {tuple(weights.shape)} do not match the "
                f"configured layer (OUT_FEATURES, IN_FEATURES) = {expected}"
            )

        self.write_register(Register.BATCH, batch)
        self.write_register(Register.TIMESTEPS, steps)
        output = torch.empty((batch, steps, out_features), dtype=torch.int8)
        # .numpy() shares memory with the tensor: the C kernel reads/writes torch storage directly.
        driver.run(inputs.detach().numpy(), weights.detach().numpy(), output.numpy())
        return output

    def _require_driver(self) -> _core.DeviceDriver:
        if self._driver is None:
            raise DeviceNotOpenError("device is closed; use `with SimulatedAccelerator() as dev:`")
        return self._driver


def _check_zero_copy_tensor(tensor: torch.Tensor, name: str, *, ndim: int) -> None:
    if not isinstance(tensor, torch.Tensor):
        raise TensorLayoutError(f"{name} must be a torch.Tensor, got {type(tensor).__name__}")
    if tensor.device.type != "cpu":
        raise TensorLayoutError(f"{name} must live in host memory, got device '{tensor.device}'")
    if tensor.dtype != torch.int8:
        raise TensorLayoutError(f"{name} must be int8 (run it through the compiler), got {tensor.dtype}")
    if not tensor.is_contiguous():
        raise TensorLayoutError(f"{name} must be contiguous for zero-copy DMA; call .contiguous()")
    if tensor.dim() != ndim:
        raise ShapeMismatchError(f"{name} must have {ndim} dims, got shape {tuple(tensor.shape)}")
    if tensor.numel() == 0:
        raise ShapeMismatchError(f"{name} must not be empty")
