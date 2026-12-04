// device_driver.hpp — [PLUMBING] RAII device handle: register file, DMA mapping and kernel dispatch.
//
// The driver never contains neuron math. It validates a job (enable state, shapes, DMA
// alignment, SRAM capacity, watchdog budget), programs the register file and hands the
// job to whatever `kernel_ops_t` it was constructed with.
#pragma once

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <string>

#include "hw_registers.hpp"
#include "kernel_ops.h"

namespace edge_accel {

struct DeviceConfig {
    std::size_t sram_bytes = 256 * 1024;        // on-chip SRAM available to one job
    std::uint64_t watchdog_cycles = 50'000'000;  // job is aborted if it would exceed this
    std::uint32_t macs_per_cycle = 16;           // width of the simulated MAC array
};

template <typename T>
struct BufferView {
    T* data = nullptr;
    std::size_t size_bytes = 0;
};
using ConstBuffer = BufferView<const std::int8_t>;
using MutableBuffer = BufferView<std::int8_t>;

// Every error carries the ERR_CODE value latched into the register file.
class DeviceError : public std::runtime_error {
public:
    DeviceError(std::uint32_t err_code, const std::string& message)
        : std::runtime_error(message), err_code_(err_code) {}
    [[nodiscard]] std::uint32_t err_code() const noexcept { return err_code_; }

private:
    std::uint32_t err_code_;
};

#define EDGE_ACCEL_DEFINE_ERROR(Name)          \
    class Name : public DeviceError {          \
    public:                                    \
        using DeviceError::DeviceError;        \
    }

EDGE_ACCEL_DEFINE_ERROR(RegisterAccessError);
EDGE_ACCEL_DEFINE_ERROR(DeviceNotReadyError);
EDGE_ACCEL_DEFINE_ERROR(MemoryAlignmentError);
EDGE_ACCEL_DEFINE_ERROR(SramOverflowError);
EDGE_ACCEL_DEFINE_ERROR(ShapeMismatchError);
EDGE_ACCEL_DEFINE_ERROR(DeviceTimeoutError);
EDGE_ACCEL_DEFINE_ERROR(KernelError);

#undef EDGE_ACCEL_DEFINE_ERROR

class DeviceDriver {
public:
    explicit DeviceDriver(const DeviceConfig& config = {},
                          const kernel_ops_t* ops = kernel_default_ops());
    ~DeviceDriver();

    DeviceDriver(const DeviceDriver&) = delete;
    DeviceDriver& operator=(const DeviceDriver&) = delete;
    DeviceDriver(DeviceDriver&&) = delete;
    DeviceDriver& operator=(DeviceDriver&&) = delete;

    [[nodiscard]] std::uint32_t read_register(std::uint32_t offset) const;
    void write_register(std::uint32_t offset, std::uint32_t value);

    // Map the buffers into the device address space (zero-copy), ring the START doorbell
    // and block until the job completes. Shapes are taken from the register file.
    void run(ConstBuffer input, ConstBuffer weights, MutableBuffer output);

    void reset();

    [[nodiscard]] hw_registers_t snapshot() const;
    [[nodiscard]] const DeviceConfig& config() const noexcept { return config_; }
    [[nodiscard]] const char* kernel_name() const noexcept { return ops_->name; }

private:
    template <typename Error>
    [[noreturn]] void fail_locked(std::uint32_t err_code, const std::string& message);
    void reset_locked() noexcept;

    mutable std::mutex mutex_;
    hw_registers_t regs_;
    DeviceConfig config_;
    const kernel_ops_t* ops_;
};

}  // namespace edge_accel
