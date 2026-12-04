"""Custom SDK exception hierarchy.

C++ runtime errors are translated into these classes by the pybind11 bridge, so callers
never have to deal with raw ``RuntimeError`` strings or segfaults.

    EdgeAccelError
    ├── DeviceError
    │   ├── DeviceNotOpenError
    │   ├── DeviceNotReadyError
    │   ├── DeviceTimeoutError
    │   ├── RegisterAccessError
    │   └── KernelExecutionError
    ├── DeviceMemoryError
    │   ├── MemoryAlignmentError
    │   ├── SramOverflowError
    │   └── TensorLayoutError
    ├── ShapeMismatchError        (also a ValueError)
    └── ConfigurationError        (also a ValueError)
        └── CompilationError
"""

from __future__ import annotations


class EdgeAccelError(Exception):
    """Base class for every error raised by the SDK."""

    def __init__(self, message: str, *, err_code: int | None = None) -> None:
        super().__init__(message)
        self.err_code = err_code
        """Value latched in the ERR_CODE register, when the error came from the device."""


class DeviceError(EdgeAccelError):
    """The (simulated) device rejected or failed an operation."""


class DeviceNotOpenError(DeviceError):
    """The device handle is closed; use it inside a ``with`` block or call ``open()``."""


class DeviceNotReadyError(DeviceError):
    """A job was submitted while CTRL.ENABLE was cleared."""


class DeviceTimeoutError(DeviceError):
    """The watchdog expired before the job could complete."""


class RegisterAccessError(DeviceError):
    """Invalid register offset or value."""


class KernelExecutionError(DeviceError):
    """The compute kernel reported a failure (see ``err_code``)."""


class DeviceMemoryError(EdgeAccelError):
    """A buffer cannot be mapped into the device address space."""


class MemoryAlignmentError(DeviceMemoryError):
    """A buffer does not start on a DMA word boundary."""


class SramOverflowError(DeviceMemoryError):
    """The job does not fit in on-chip SRAM."""


class TensorLayoutError(DeviceMemoryError):
    """Wrong dtype, device or memory layout for a zero-copy transfer."""


class ShapeMismatchError(EdgeAccelError, ValueError):
    """Tensor shapes disagree with each other or with the configured registers."""


class ConfigurationError(EdgeAccelError, ValueError):
    """A layer/register configuration is outside what the hardware supports."""


class CompilationError(ConfigurationError):
    """A PyTorch model cannot be lowered to the accelerator."""
