"""Type stub for the compiled pybind11 extension (cpp/src/bindings.cpp)."""

import numpy as np
import numpy.typing as npt

__version__: str
KERNEL_ABI_VERSION: int
DMA_ALIGNMENT: int
REGISTER_FILE_BYTES: int
REGISTER_OFFSETS: dict[str, int]
CTRL_BITS: dict[str, int]
STATUS_BITS: dict[str, int]
ERROR_CODES: dict[str, int]

class DeviceDriver:
    def __init__(
        self,
        *,
        sram_bytes: int = ...,
        watchdog_cycles: int = ...,
        macs_per_cycle: int = ...,
    ) -> None: ...
    def read_register(self, offset: int) -> int: ...
    def write_register(self, offset: int, value: int) -> None: ...
    def reset(self) -> None: ...
    def run(
        self,
        input: npt.NDArray[np.int8],
        weights: npt.NDArray[np.int8],
        output: npt.NDArray[np.int8],
    ) -> None: ...
    @property
    def kernel_name(self) -> str: ...
    @property
    def sram_bytes(self) -> int: ...
    @property
    def watchdog_cycles(self) -> int: ...
    @property
    def macs_per_cycle(self) -> int: ...
