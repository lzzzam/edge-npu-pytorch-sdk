// bindings.cpp — [PLUMBING] pybind11 zero-copy bridge between NumPy/PyTorch buffers and the runtime.
//
// No math lives here: buffers are validated (dtype, contiguity, writability), their raw
// pointers are handed to DeviceDriver::run with the GIL released, and C++ exceptions are
// translated into the Python SDK exception hierarchy (edge_accel_sdk.exceptions).
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstdint>
#include <string>

#include "device_driver.hpp"
#include "hw_registers.hpp"
#include "kernel_ops.h"

namespace py = pybind11;
using namespace edge_accel;

namespace {

// Raised for buffers the bridge cannot map without a copy; translated to TensorLayoutError.
class TensorLayoutError : public std::invalid_argument {
    using std::invalid_argument::invalid_argument;
};

void require_int8_c_contiguous(const py::array& array, const char* name) {
    if (!array.dtype().is(py::dtype::of<std::int8_t>()))
        throw TensorLayoutError(std::string(name) + " must have dtype int8, got " +
                                py::str(array.dtype()).cast<std::string>());
    if (!(array.flags() & py::array::c_style))
        throw TensorLayoutError(std::string(name) + " must be C-contiguous (call .contiguous() first)");
}

ConstBuffer as_const_buffer(const py::array& array, const char* name) {
    require_int8_c_contiguous(array, name);
    return {static_cast<const std::int8_t*>(array.data()), static_cast<std::size_t>(array.nbytes())};
}

MutableBuffer as_mutable_buffer(py::array& array, const char* name) {
    require_int8_c_contiguous(array, name);
    if (!array.writeable()) throw TensorLayoutError(std::string(name) + " must be writeable");
    return {static_cast<std::int8_t*>(array.mutable_data()), static_cast<std::size_t>(array.nbytes())};
}

void set_sdk_error(const char* class_name, const std::string& message, py::object err_code) {
    py::object cls = py::module_::import("edge_accel_sdk.exceptions").attr(class_name);
    py::object exc = cls(message, py::arg("err_code") = err_code);
    PyErr_SetObject(cls.ptr(), exc.ptr());
}

void translate_exception(std::exception_ptr ptr) {
    try {
        if (ptr) std::rethrow_exception(ptr);
    } catch (const TensorLayoutError& e) {
        set_sdk_error("TensorLayoutError", e.what(), py::none());
    } catch (const DeviceError& e) {
        const char* name = "DeviceError";
        if (dynamic_cast<const RegisterAccessError*>(&e)) name = "RegisterAccessError";
        else if (dynamic_cast<const DeviceNotReadyError*>(&e)) name = "DeviceNotReadyError";
        else if (dynamic_cast<const MemoryAlignmentError*>(&e)) name = "MemoryAlignmentError";
        else if (dynamic_cast<const SramOverflowError*>(&e)) name = "SramOverflowError";
        else if (dynamic_cast<const ShapeMismatchError*>(&e)) name = "ShapeMismatchError";
        else if (dynamic_cast<const DeviceTimeoutError*>(&e)) name = "DeviceTimeoutError";
        else if (dynamic_cast<const KernelError*>(&e)) name = "KernelExecutionError";
        set_sdk_error(name, e.what(), py::int_(e.err_code()));
    }
}

}  // namespace

PYBIND11_MODULE(_core, m) {
    m.doc() = "Simulated edge accelerator runtime (C++ driver + C kernel).";
    m.attr("__version__") = EDGE_ACCEL_VERSION;
    m.attr("KERNEL_ABI_VERSION") = KERNEL_ABI_VERSION;
    m.attr("DMA_ALIGNMENT") = HW_DMA_ALIGNMENT;
    m.attr("REGISTER_FILE_BYTES") = hw::kRegisterFileBytes;

    py::dict regs;
    regs["CTRL"] = HW_REG_CTRL;
    regs["STATUS"] = HW_REG_STATUS;
    regs["THRESHOLD"] = HW_REG_THRESHOLD;
    regs["DECAY_ALPHA"] = HW_REG_DECAY_ALPHA;
    regs["IN_FEATURES"] = HW_REG_IN_FEATURES;
    regs["OUT_FEATURES"] = HW_REG_OUT_FEATURES;
    regs["TIMESTEPS"] = HW_REG_TIMESTEPS;
    regs["BATCH"] = HW_REG_BATCH;
    regs["INPUT_ADDR"] = HW_REG_INPUT_ADDR;
    regs["WEIGHT_ADDR"] = HW_REG_WEIGHT_ADDR;
    regs["OUTPUT_ADDR"] = HW_REG_OUTPUT_ADDR;
    regs["ERR_CODE"] = HW_REG_ERR_CODE;
    regs["CYCLE_COUNT"] = HW_REG_CYCLE_COUNT;
    m.attr("REGISTER_OFFSETS") = regs;

    py::dict ctrl;
    ctrl["ENABLE"] = HW_CTRL_ENABLE;
    ctrl["START"] = HW_CTRL_START;
    ctrl["SOFT_RESET"] = HW_CTRL_SOFT_RESET;
    m.attr("CTRL_BITS") = ctrl;

    py::dict status;
    status["READY"] = HW_STATUS_READY;
    status["BUSY"] = HW_STATUS_BUSY;
    status["DONE"] = HW_STATUS_DONE;
    status["ERROR"] = HW_STATUS_ERROR;
    m.attr("STATUS_BITS") = status;

    py::dict errors;
    errors["NONE"] = HW_ERR_NONE;
    errors["NOT_ENABLED"] = HW_ERR_NOT_ENABLED;
    errors["ALIGNMENT"] = HW_ERR_ALIGNMENT;
    errors["SRAM_OVERFLOW"] = HW_ERR_SRAM_OVERFLOW;
    errors["SHAPE"] = HW_ERR_SHAPE;
    errors["TIMEOUT"] = HW_ERR_TIMEOUT;
    errors["BAD_REGISTER"] = HW_ERR_BAD_REGISTER;
    errors["KERNEL_BASE"] = HW_ERR_KERNEL_BASE;
    m.attr("ERROR_CODES") = errors;

    py::register_exception_translator(&translate_exception);

    py::class_<DeviceDriver>(m, "DeviceDriver")
        .def(py::init([](std::size_t sram_bytes, std::uint64_t watchdog_cycles, std::uint32_t macs_per_cycle) {
                 return std::make_unique<DeviceDriver>(
                     DeviceConfig{sram_bytes, watchdog_cycles, macs_per_cycle});
             }),
             py::kw_only(), py::arg("sram_bytes") = DeviceConfig{}.sram_bytes,
             py::arg("watchdog_cycles") = DeviceConfig{}.watchdog_cycles,
             py::arg("macs_per_cycle") = DeviceConfig{}.macs_per_cycle)
        .def("read_register", &DeviceDriver::read_register, py::arg("offset"))
        .def("write_register", &DeviceDriver::write_register, py::arg("offset"), py::arg("value"))
        .def("reset", &DeviceDriver::reset)
        .def(
            "run",
            [](DeviceDriver& self, const py::array& input, const py::array& weights, py::array& output) {
                const ConstBuffer in = as_const_buffer(input, "input");
                const ConstBuffer w = as_const_buffer(weights, "weights");
                const MutableBuffer out = as_mutable_buffer(output, "output");
                // Buffers stay alive: the caller's frame holds references to the arrays.
                py::gil_scoped_release release;
                self.run(in, w, out);
            },
            py::arg("input"), py::arg("weights"), py::arg("output"),
            "Run one job on zero-copy int8 buffers. Shapes come from the register file.")
        .def_property_readonly("kernel_name", &DeviceDriver::kernel_name)
        .def_property_readonly("sram_bytes", [](const DeviceDriver& d) { return d.config().sram_bytes; })
        .def_property_readonly("watchdog_cycles",
                               [](const DeviceDriver& d) { return d.config().watchdog_cycles; })
        .def_property_readonly("macs_per_cycle", [](const DeviceDriver& d) { return d.config().macs_per_cycle; });
}
