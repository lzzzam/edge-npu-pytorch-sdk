"""Edge Accelerator SDK: PyTorch training -> int8 compilation -> simulated NPU execution."""

from .compiler import (
    CompiledLayer,
    CompiledModel,
    QuantizedTensor,
    compile_linear,
    compile_model,
    quantize_symmetric,
)
from .device import (
    AcceleratorDevice,
    Ctrl,
    ErrorCode,
    LayerConfig,
    Register,
    SimulatedAccelerator,
    Status,
)
from .exceptions import (
    CompilationError,
    ConfigurationError,
    DeviceError,
    DeviceMemoryError,
    DeviceNotOpenError,
    DeviceNotReadyError,
    DeviceTimeoutError,
    EdgeAccelError,
    KernelExecutionError,
    MemoryAlignmentError,
    RegisterAccessError,
    ShapeMismatchError,
    SramOverflowError,
    TensorLayoutError,
)
from .kernels import DEFAULT_KERNEL, KernelTrace, LIFKernel, NeuronKernel
from .layers import SpikingLinear, SpikingLinearFunction

__version__ = "0.1.0"

__all__ = [
    "DEFAULT_KERNEL",
    "AcceleratorDevice",
    "CompilationError",
    "CompiledLayer",
    "CompiledModel",
    "ConfigurationError",
    "Ctrl",
    "DeviceError",
    "DeviceMemoryError",
    "DeviceNotOpenError",
    "DeviceNotReadyError",
    "DeviceTimeoutError",
    "EdgeAccelError",
    "ErrorCode",
    "KernelExecutionError",
    "KernelTrace",
    "LIFKernel",
    "LayerConfig",
    "MemoryAlignmentError",
    "NeuronKernel",
    "QuantizedTensor",
    "Register",
    "RegisterAccessError",
    "ShapeMismatchError",
    "SimulatedAccelerator",
    "SpikingLinear",
    "SpikingLinearFunction",
    "SramOverflowError",
    "Status",
    "TensorLayoutError",
    "compile_linear",
    "compile_model",
    "quantize_symmetric",
]
