# Edge Accelerator SDK Demo

A small, end-to-end **edge AI / neuromorphic accelerator SDK**: train a spiking network in
PyTorch, compile it to `int8` + fixed-point registers, and run it on a register-level
simulated NPU through a zero-copy `pybind11` bridge.

The math is intentionally simple (a Leaky Integrate-and-Fire neuron). The point of this repo is the
**architecture**: the neuron model sits behind one C ABI and one Python interface, so you can swap it
without touching the driver, the bridge or the HAL.

```text
 ┌──────────────────────────── Python ─────────────────────────────┐
 │  layers.py   SpikingLinear (nn.Module) + autograd.Function      │  structural glue only
 │      │  forward/backward equations ──────────► kernels.py       │  [PLUGGABLE MATH]
 │      ▼                                          LIFKernel        │  float ref + surrogate grad
 │  compiler.py float32 → int8 weights, THRESHOLD / DECAY_ALPHA     │  + bit-exact int reference
 │      ▼                                                          │
 │  device.py   AcceleratorDevice (ABC) ◄── SimulatedAccelerator    │  OOP HAL, context manager
 └──────┬──────────────────────────────────────────────────────────┘
        │ tensor.numpy() → raw int8 pointers, no copy, GIL released
 ┌──────▼──────────────────────── C++ ─────────────────────────────┐
 │  bindings.cpp   dtype/contiguity checks, exception translation  │  [PLUMBING]
 │  device_driver  RAII handle · MMIO register file · DMA alignment │
 │                 SRAM budget · watchdog · STATUS/ERR_CODE         │
 │      │  kernel_ops_t vtable  (kernel_ops.h, pure C ABI)          │
 └──────┼──────────────────────────────────────────────────────────┘
 ┌──────▼──────────────────────── C11 ─────────────────────────────┐
 │  lif_snn_kernel.c   RC-leak + comparator, no heap, ~50 lines    │  [PLUGGABLE MATH]
 └─────────────────────────────────────────────────────────────────┘
```

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"                                 # builds the C/C++ extension via scikit-build-core

pytest                                                  # HAL, C/Python equivalence, end-to-end training
python examples/train_and_deploy_sensor.py              # train → compile → deploy walkthrough
ruff check . && ruff format --check . && mypy           # static analysis (mypy --strict)

# C++ runtime tests (Catch2 is fetched automatically)
cmake -S . -B build/cpp -DCMAKE_BUILD_TYPE=Debug && cmake --build build/cpp && ctest --test-dir build/cpp
```

You need a C11/C++17 compiler (GCC, Clang or MSVC) and CMake ≥ 3.20.

```python
from edge_accel_sdk import SimulatedAccelerator, compile_model

compiled = compile_model(model, calibration_inputs=train_x)   # nn.Sequential of SpikingLinear
with SimulatedAccelerator() as npu:                            # powers down on exit, even on error
    spikes = compiled.run(npu, test_x)                         # int8 [B, T, out]
    print(npu.status, npu.cycle_count)
```

## Design rationale

| Concern | Where | Notes |
|---|---|---|
| Neuron math | `cpp/src/lif_snn_kernel.c`, `python/edge_accel_sdk/kernels.py` | The only two files that know the equations. |
| Kernel ABI | `cpp/include/kernel_ops.h` | `kernel_ops_t { name, abi_version, execute }`. The driver is injected with a vtable, and Catch2 tests swap in a mock kernel. |
| Register map | `cpp/include/hw_registers.hpp` | C/C++ dual header (CMSIS-style), with `static_assert`ed offsets. `Register` in `device.py` is checked against `_core.REGISTER_OFFSETS` in the tests. |
| Device model | `cpp/src/device_driver.cpp` | Enable gating, W1C status, RO registers, 4-byte DMA alignment, SRAM capacity, cycle-model watchdog, mutex-guarded register file. |
| Bridge | `cpp/src/bindings.cpp` | Accepts only C-contiguous `int8` buffers (it never silently copies), releases the GIL around the kernel, and maps C++ errors to typed Python exceptions that carry `err_code`. |
| PyTorch | `python/edge_accel_sdk/layers.py` | `SpikingLinearFunction` calls `NeuronKernel.forward/backward`. If you attach an accelerator, the forward pass runs on the C kernel and the backward pass uses the surrogate gradient on a float shadow trace (hardware-in-the-loop training). |
| Quantization | `python/edge_accel_sdk/compiler.py` | Symmetric per-tensor `int8`, threshold rescaled by `s_w·s_x`, decay mapped to Q0.7. Rejects unsupported layers or mismatched kernels with `CompilationError`. |

**Fixed-point semantics** (shared by C and `LIFKernel.reference_int`):
`v = sat32(floor(alpha·v / 128) + Σ w·x)`, spike when `v ≥ threshold`, then reset to 0. The tests
check the C kernel against the Python reference **bit for bit**, including int32 saturation and
negative-leak rounding.

A `SimulatedAccelerator` handle is not meant to be shared between threads (configuring and then
running a job is a sequence of register writes). Use one handle per thread. Separate handles can run
in parallel because the GIL is released while the kernel runs.

### Swapping the math

To replace LIF with, for example, a quantized Linear+ReLU:

1. Write `cpp/src/relu_linear_kernel.c` that implements `kernel_default_ops()`, and build with
   `-DEDGE_ACCEL_KERNEL_SOURCE=cpp/src/relu_linear_kernel.c`.
2. Add a `NeuronKernel` in `kernels.py` with the same `name` (`forward`, `backward`, `reference_int`).

You don't need to change `device_driver.cpp`, `bindings.cpp`, `device.py` or `layers.py`. The compiler
refuses to run a model on a device whose kernel name doesn't match.
