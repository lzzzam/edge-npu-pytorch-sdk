// device_driver.cpp — [PLUMBING] Register-level device model and kernel dispatch.
#include "device_driver.hpp"

#include <algorithm>
#include <cstring>
#include <limits>
#include <optional>
#include <sstream>

namespace edge_accel {
namespace {

constexpr std::uint64_t kLaunchOverheadCycles = 32;

std::optional<std::size_t> checked_mul(std::size_t a, std::size_t b) {
    if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a) return std::nullopt;
    return a * b;
}

std::uint64_t saturating_mul(std::uint64_t a, std::uint64_t b) {
    if (a != 0 && b > std::numeric_limits<std::uint64_t>::max() / a)
        return std::numeric_limits<std::uint64_t>::max();
    return a * b;
}

std::size_t align_up(std::size_t value) {
    return (value + HW_DMA_ALIGNMENT - 1) / HW_DMA_ALIGNMENT * HW_DMA_ALIGNMENT;
}

bool is_dma_aligned(const void* ptr) {
    return reinterpret_cast<std::uintptr_t>(ptr) % HW_DMA_ALIGNMENT == 0;
}

void check_register_offset(std::uint32_t offset) {
    if (offset % hw::kRegisterWidthBytes != 0 || offset >= hw::kRegisterFileBytes) {
        std::ostringstream msg;
        msg << "invalid register offset 0x" << std::hex << std::uppercase << offset
            << " (must be 4-byte aligned and below 0x" << hw::kRegisterFileBytes << ")";
        throw RegisterAccessError(HW_ERR_BAD_REGISTER, msg.str());
    }
}

}  // namespace

DeviceDriver::DeviceDriver(const DeviceConfig& config, const kernel_ops_t* ops)
    : regs_(hw::kResetValues), config_(config), ops_(ops) {
    if (ops_ == nullptr || ops_->execute == nullptr)
        throw std::invalid_argument("kernel_ops_t must provide an execute function");
    if (ops_->abi_version != KERNEL_ABI_VERSION)
        throw std::invalid_argument("kernel ABI version mismatch");
    if (config_.sram_bytes == 0 || config_.macs_per_cycle == 0 || config_.watchdog_cycles == 0)
        throw std::invalid_argument("DeviceConfig values must be non-zero");
    if (config_.sram_bytes > std::numeric_limits<std::uint32_t>::max())
        throw std::invalid_argument("SRAM must fit in the 32-bit device address space");
}

DeviceDriver::~DeviceDriver() {
    // Power down: gate the compute array before the handle disappears.
    std::lock_guard<std::mutex> lock(mutex_);
    regs_.ctrl = 0;
    regs_.status = 0;
}

std::uint32_t DeviceDriver::read_register(std::uint32_t offset) const {
    check_register_offset(offset);
    std::lock_guard<std::mutex> lock(mutex_);
    std::uint32_t value = 0;
    std::memcpy(&value, reinterpret_cast<const unsigned char*>(&regs_) + offset, sizeof(value));
    return value;
}

void DeviceDriver::write_register(std::uint32_t offset, std::uint32_t value) {
    check_register_offset(offset);
    std::lock_guard<std::mutex> lock(mutex_);

    if (hw::is_read_only(offset)) return;  // writes to RO registers are ignored, as on silicon

    switch (offset) {
        case HW_REG_CTRL:
            if (value & HW_CTRL_SOFT_RESET) {
                reset_locked();
                return;
            }
            // START is reserved for the DMA doorbell in run(); SOFT_RESET is self-clearing.
            regs_.ctrl = value & HW_CTRL_ENABLE;
            return;
        case HW_REG_STATUS: {
            const std::uint32_t w1c = value & (HW_STATUS_DONE | HW_STATUS_ERROR);
            regs_.status &= ~w1c;
            if (w1c & HW_STATUS_ERROR) regs_.err_code = HW_ERR_NONE;
            return;
        }
        default:
            std::memcpy(reinterpret_cast<unsigned char*>(&regs_) + offset, &value, sizeof(value));
            return;
    }
}

void DeviceDriver::run(ConstBuffer input, ConstBuffer weights, MutableBuffer output) {
    std::lock_guard<std::mutex> lock(mutex_);

    if (!(regs_.ctrl & HW_CTRL_ENABLE))
        fail_locked<DeviceNotReadyError>(HW_ERR_NOT_ENABLED, "device is not enabled (CTRL.ENABLE=0)");

    const std::size_t batch = regs_.batch, steps = regs_.timesteps;
    const std::size_t n_in = regs_.in_features, n_out = regs_.out_features;
    if (batch == 0 || steps == 0 || n_in == 0 || n_out == 0)
        fail_locked<ShapeMismatchError>(HW_ERR_SHAPE,
                                        "BATCH, TIMESTEPS, IN_FEATURES and OUT_FEATURES must be non-zero");

    const auto frames = checked_mul(batch, steps);
    const auto in_bytes = frames ? checked_mul(*frames, n_in) : std::nullopt;
    const auto out_bytes = frames ? checked_mul(*frames, n_out) : std::nullopt;
    const auto w_bytes = checked_mul(n_out, n_in);
    if (!in_bytes || !out_bytes || !w_bytes)
        fail_locked<SramOverflowError>(HW_ERR_SRAM_OVERFLOW, "job dimensions overflow the address space");

    auto expect_size = [&](const char* name, std::size_t got, std::size_t want) {
        if (got != want)
            fail_locked<ShapeMismatchError>(HW_ERR_SHAPE, std::string(name) + " buffer has " +
                                                              std::to_string(got) + " bytes, registers require " +
                                                              std::to_string(want));
    };
    expect_size("input", input.size_bytes, *in_bytes);
    expect_size("weight", weights.size_bytes, *w_bytes);
    expect_size("output", output.size_bytes, *out_bytes);

    if (input.data == nullptr || weights.data == nullptr || output.data == nullptr)
        throw std::invalid_argument("buffer pointers must not be null");

    auto expect_aligned = [&](const char* name, const void* ptr) {
        if (!is_dma_aligned(ptr))
            fail_locked<MemoryAlignmentError>(HW_ERR_ALIGNMENT,
                                              std::string(name) + " buffer is not " +
                                                  std::to_string(HW_DMA_ALIGNMENT) + "-byte aligned for DMA");
    };
    expect_aligned("input", input.data);
    expect_aligned("weight", weights.data);
    expect_aligned("output", output.data);

    // Bump-allocate the SRAM window; host buffers are mapped, not copied.
    const std::size_t input_addr = 0;
    const std::size_t weight_addr = input_addr + align_up(*in_bytes);
    const std::size_t output_addr = weight_addr + align_up(*w_bytes);
    const std::size_t footprint = output_addr + align_up(*out_bytes);
    if (footprint > config_.sram_bytes)
        fail_locked<SramOverflowError>(HW_ERR_SRAM_OVERFLOW,
                                       "job needs " + std::to_string(footprint) + " bytes of SRAM, device has " +
                                           std::to_string(config_.sram_bytes));
    regs_.input_addr = static_cast<std::uint32_t>(input_addr);
    regs_.weight_addr = static_cast<std::uint32_t>(weight_addr);
    regs_.output_addr = static_cast<std::uint32_t>(output_addr);

    const std::uint64_t macs_per_neuron = (n_in + config_.macs_per_cycle - 1) / config_.macs_per_cycle;
    const std::uint64_t cycles =
        saturating_mul(saturating_mul(*frames, n_out), macs_per_neuron) + kLaunchOverheadCycles;
    if (cycles > config_.watchdog_cycles) {
        regs_.cycle_count = static_cast<std::uint32_t>(
            std::min<std::uint64_t>(config_.watchdog_cycles, std::numeric_limits<std::uint32_t>::max()));
        fail_locked<DeviceTimeoutError>(HW_ERR_TIMEOUT, "watchdog expired: job needs " + std::to_string(cycles) +
                                                            " cycles, budget is " +
                                                            std::to_string(config_.watchdog_cycles));
    }

    regs_.ctrl |= HW_CTRL_START;
    regs_.status = (regs_.status | HW_STATUS_BUSY) & ~(HW_STATUS_DONE | HW_STATUS_ERROR);
    regs_.err_code = HW_ERR_NONE;

    const kernel_status_t status = ops_->execute(&regs_, input.data, weights.data, output.data);

    regs_.ctrl &= ~HW_CTRL_START;
    if (status != KERNEL_OK)
        fail_locked<KernelError>(HW_ERR_KERNEL_BASE + static_cast<std::uint32_t>(status),
                                 std::string("kernel '") + ops_->name + "' failed with status " +
                                     std::to_string(static_cast<int>(status)));

    regs_.status = (regs_.status & ~HW_STATUS_BUSY) | HW_STATUS_DONE;
    regs_.cycle_count =
        static_cast<std::uint32_t>(std::min<std::uint64_t>(cycles, std::numeric_limits<std::uint32_t>::max()));
}

void DeviceDriver::reset() {
    std::lock_guard<std::mutex> lock(mutex_);
    reset_locked();
}

hw_registers_t DeviceDriver::snapshot() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return regs_;
}

template <typename Error>
void DeviceDriver::fail_locked(std::uint32_t err_code, const std::string& message) {
    regs_.ctrl &= ~HW_CTRL_START;
    regs_.status = (regs_.status & ~(HW_STATUS_BUSY | HW_STATUS_DONE)) | HW_STATUS_ERROR;
    regs_.err_code = err_code;
    throw Error(err_code, message);
}

void DeviceDriver::reset_locked() noexcept { regs_ = hw::kResetValues; }

}  // namespace edge_accel
