// test_cpp_runtime.cpp — Catch2 tests for the C kernel, register file and device driver.
#include <catch2/catch_test_macros.hpp>

#include <cstdint>
#include <limits>
#include <vector>

#include "device_driver.hpp"
#include "hw_registers.hpp"
#include "kernel_ops.h"

using namespace edge_accel;

namespace {

hw_registers_t make_regs(std::uint32_t n_in, std::uint32_t n_out, std::uint32_t steps, std::uint32_t batch,
                         std::int32_t threshold, std::uint32_t alpha) {
    hw_registers_t regs = hw::kResetValues;
    regs.in_features = n_in;
    regs.out_features = n_out;
    regs.timesteps = steps;
    regs.batch = batch;
    regs.threshold = threshold;
    regs.decay_alpha = alpha;
    return regs;
}

std::vector<std::int8_t> run_lif(const hw_registers_t& regs, const std::vector<std::int8_t>& input,
                                 const std::vector<std::int8_t>& weights) {
    std::vector<std::int8_t> output(std::size_t{regs.batch} * regs.timesteps * regs.out_features, -1);
    REQUIRE(kernel_default_ops()->execute(&regs, input.data(), weights.data(), output.data()) == KERNEL_OK);
    return output;
}

void configure(DeviceDriver& dev, std::uint32_t n_in, std::uint32_t n_out, std::uint32_t steps,
               std::uint32_t batch) {
    dev.write_register(HW_REG_IN_FEATURES, n_in);
    dev.write_register(HW_REG_OUT_FEATURES, n_out);
    dev.write_register(HW_REG_TIMESTEPS, steps);
    dev.write_register(HW_REG_BATCH, batch);
    dev.write_register(HW_REG_THRESHOLD, 10);
    dev.write_register(HW_REG_DECAY_ALPHA, 100);
    dev.write_register(HW_REG_CTRL, HW_CTRL_ENABLE);
}

struct MockKernel {
    static inline int calls = 0;
    static inline hw_registers_t seen{};
    static inline kernel_status_t result = KERNEL_OK;

    static kernel_status_t execute(const hw_registers_t* regs, const std::int8_t*, const std::int8_t*,
                                   std::int8_t* output) {
        ++calls;
        seen = *regs;
        output[0] = 42;
        return result;
    }
};
const kernel_ops_t kMockOps = {"mock", KERNEL_ABI_VERSION, &MockKernel::execute};

}  // namespace

// ---------------------------------------------------------------------------------------------
// C kernel (math module)
// ---------------------------------------------------------------------------------------------

TEST_CASE("LIF kernel integrates, leaks and fires", "[kernel]") {
    // current = 2*10 + 3*0 = 20 per step; alpha = 64 halves the membrane each step.
    // v: 20 -> 10+20=30 -> 15+20=35 (>= 35, fire) -> 0+20=20
    const auto regs = make_regs(2, 1, 4, 1, 35, 64);
    const std::vector<std::int8_t> input = {10, 0, 10, 0, 10, 0, 10, 0};
    const auto out = run_lif(regs, input, {2, 3});
    CHECK(out == std::vector<std::int8_t>{0, 0, 1, 0});
}

TEST_CASE("LIF kernel uses floor semantics for negative leak", "[kernel]") {
    // v: -1 -> floor(-0.5)-1 = -2 -> floor(-1)+3 = 2  (truncation would give 3 and fire)
    const auto regs = make_regs(1, 1, 3, 1, 3, 64);
    const auto out = run_lif(regs, {-1, -1, 3}, {1});
    CHECK(out == std::vector<std::int8_t>{0, 0, 0});
}

TEST_CASE("LIF kernel saturates the membrane instead of overflowing", "[kernel]") {
    constexpr std::int32_t kMax = std::numeric_limits<std::int32_t>::max();
    constexpr std::int64_t kCurrent = 127 * 127;
    constexpr std::uint32_t kFirstSpike = static_cast<std::uint32_t>(kMax / kCurrent);  // 0-based step
    const auto regs = make_regs(1, 1, kFirstSpike + 1, 1, kMax, 128);
    const auto out = run_lif(regs, std::vector<std::int8_t>(kFirstSpike + 1, 127), {127});
    CHECK(out[kFirstSpike - 1] == 0);
    CHECK(out[kFirstSpike] == 1);
}

TEST_CASE("LIF kernel resets membrane state per sample", "[kernel]") {
    const auto regs = make_regs(1, 2, 2, 2, 5, 128);
    // weights: neuron0 = +3, neuron1 = -3 ; samples: [2, 1], [1, 1]
    // neuron0 ends sample 0 with v=3; carrying it over would make sample 1 fire at t=0.
    const auto out = run_lif(regs, {2, 1, 1, 1}, {3, -3});
    CHECK(out == std::vector<std::int8_t>{1, 0, 0, 0, 0, 0, 1, 0});
}

TEST_CASE("LIF kernel rejects invalid configuration", "[kernel]") {
    std::int8_t in = 0, w = 0, out = 0;
    auto regs = make_regs(1, 1, 1, 1, 1, 129);
    CHECK(kernel_default_ops()->execute(&regs, &in, &w, &out) == KERNEL_ERR_BAD_CONFIG);
    regs = make_regs(1, 1, 1, 1, 0, 64);
    CHECK(kernel_default_ops()->execute(&regs, &in, &w, &out) == KERNEL_ERR_BAD_CONFIG);
    CHECK(kernel_default_ops()->execute(&regs, nullptr, &w, &out) == KERNEL_ERR_NULL_PTR);
}

// ---------------------------------------------------------------------------------------------
// Register file
// ---------------------------------------------------------------------------------------------

TEST_CASE("Registers come up with reset values", "[registers]") {
    DeviceDriver dev;
    CHECK(dev.read_register(HW_REG_CTRL) == 0u);
    CHECK(dev.read_register(HW_REG_STATUS) == HW_STATUS_READY);
    CHECK(dev.read_register(HW_REG_DECAY_ALPHA) == 128u);
    CHECK(dev.read_register(HW_REG_ERR_CODE) == HW_ERR_NONE);
    CHECK(std::string(dev.kernel_name()) == "lif_snn");
}

TEST_CASE("Register access semantics", "[registers]") {
    DeviceDriver dev;

    SECTION("RW registers round-trip, including signed THRESHOLD") {
        dev.write_register(HW_REG_THRESHOLD, static_cast<std::uint32_t>(-7));
        CHECK(dev.snapshot().threshold == -7);
        dev.write_register(HW_REG_IN_FEATURES, 1234);
        CHECK(dev.read_register(HW_REG_IN_FEATURES) == 1234u);
    }
    SECTION("RO registers ignore writes") {
        dev.write_register(HW_REG_CYCLE_COUNT, 99);
        dev.write_register(HW_REG_ERR_CODE, 99);
        CHECK(dev.read_register(HW_REG_CYCLE_COUNT) == 0u);
        CHECK(dev.read_register(HW_REG_ERR_CODE) == 0u);
    }
    SECTION("CTRL masks START and SOFT_RESET restores reset values") {
        dev.write_register(HW_REG_CTRL, HW_CTRL_ENABLE | HW_CTRL_START);
        CHECK(dev.read_register(HW_REG_CTRL) == HW_CTRL_ENABLE);
        dev.write_register(HW_REG_IN_FEATURES, 8);
        dev.write_register(HW_REG_CTRL, HW_CTRL_SOFT_RESET);
        CHECK(dev.read_register(HW_REG_CTRL) == 0u);
        CHECK(dev.read_register(HW_REG_IN_FEATURES) == 0u);
    }
    SECTION("Misaligned or out-of-range offsets raise RegisterAccessError") {
        CHECK_THROWS_AS(dev.read_register(0x02), RegisterAccessError);
        CHECK_THROWS_AS(dev.read_register(hw::kRegisterFileBytes), RegisterAccessError);
        CHECK_THROWS_AS(dev.write_register(0x1000, 1), RegisterAccessError);
    }
}

// ---------------------------------------------------------------------------------------------
// Device driver (plumbing)
// ---------------------------------------------------------------------------------------------

TEST_CASE("Driver runs a job and reports DONE with cycle count", "[driver]") {
    DeviceDriver dev(DeviceConfig{}, kernel_default_ops());
    configure(dev, 2, 1, 4, 1);
    dev.write_register(HW_REG_THRESHOLD, 35);
    dev.write_register(HW_REG_DECAY_ALPHA, 64);
    const std::vector<std::int8_t> input = {10, 0, 10, 0, 10, 0, 10, 0}, weights = {2, 3};
    std::vector<std::int8_t> output(4, -1);

    dev.run({input.data(), input.size()}, {weights.data(), weights.size()}, {output.data(), output.size()});

    CHECK(output == std::vector<std::int8_t>{0, 0, 1, 0});
    const auto regs = dev.snapshot();
    CHECK((regs.status & HW_STATUS_DONE) != 0u);
    CHECK((regs.status & (HW_STATUS_BUSY | HW_STATUS_ERROR)) == 0u);
    CHECK((regs.ctrl & HW_CTRL_START) == 0u);
    CHECK(regs.cycle_count > 0u);
    CHECK(regs.weight_addr == 8u);  // input (8 bytes) mapped at 0
    CHECK(regs.output_addr == 12u);

    dev.write_register(HW_REG_STATUS, HW_STATUS_DONE);  // W1C
    CHECK((dev.read_register(HW_REG_STATUS) & HW_STATUS_DONE) == 0u);
}

TEST_CASE("Driver dispatches through the injected kernel vtable", "[driver]") {
    MockKernel::calls = 0;
    MockKernel::result = KERNEL_OK;
    DeviceDriver dev(DeviceConfig{}, &kMockOps);
    configure(dev, 4, 2, 3, 1);
    std::vector<std::int8_t> input(12), weights(8), output(6);

    dev.run({input.data(), input.size()}, {weights.data(), weights.size()}, {output.data(), output.size()});

    CHECK(MockKernel::calls == 1);
    CHECK(MockKernel::seen.in_features == 4u);
    CHECK(MockKernel::seen.threshold == 10);
    CHECK((MockKernel::seen.ctrl & HW_CTRL_START) != 0u);
    CHECK((MockKernel::seen.status & HW_STATUS_BUSY) != 0u);
    CHECK(output[0] == 42);
    CHECK(std::string(dev.kernel_name()) == "mock");
}

TEST_CASE("Kernel failures latch STATUS.ERROR and ERR_CODE", "[driver]") {
    MockKernel::result = KERNEL_ERR_BAD_CONFIG;
    DeviceDriver dev(DeviceConfig{}, &kMockOps);
    configure(dev, 1, 1, 1, 1);
    std::int8_t in = 0, w = 0, out = 0;
    CHECK_THROWS_AS(dev.run({&in, 1}, {&w, 1}, {&out, 1}), KernelError);
    CHECK((dev.read_register(HW_REG_STATUS) & HW_STATUS_ERROR) != 0u);
    CHECK(dev.read_register(HW_REG_ERR_CODE) == HW_ERR_KERNEL_BASE + KERNEL_ERR_BAD_CONFIG);

    dev.write_register(HW_REG_STATUS, HW_STATUS_ERROR);  // W1C also clears ERR_CODE
    CHECK(dev.read_register(HW_REG_ERR_CODE) == HW_ERR_NONE);
    MockKernel::result = KERNEL_OK;
}

TEST_CASE("Driver validates jobs before touching the kernel", "[driver]") {
    MockKernel::calls = 0;
    MockKernel::result = KERNEL_OK;
    alignas(16) std::int8_t buf[64] = {};

    SECTION("device must be enabled") {
        DeviceDriver dev(DeviceConfig{}, &kMockOps);
        CHECK_THROWS_AS(dev.run({buf, 1}, {buf, 0}, {buf, 0}), DeviceNotReadyError);
        CHECK(dev.read_register(HW_REG_ERR_CODE) == HW_ERR_NOT_ENABLED);
    }
    SECTION("buffer sizes must match the shape registers") {
        DeviceDriver dev(DeviceConfig{}, &kMockOps);
        configure(dev, 4, 2, 1, 1);
        CHECK_THROWS_AS(dev.run({buf, 5}, {buf + 8, 8}, {buf + 16, 2}), ShapeMismatchError);
        CHECK(dev.read_register(HW_REG_ERR_CODE) == HW_ERR_SHAPE);
    }
    SECTION("buffers must be DMA aligned") {
        DeviceDriver dev(DeviceConfig{}, &kMockOps);
        configure(dev, 4, 2, 1, 1);
        CHECK_THROWS_AS(dev.run({buf + 1, 4}, {buf + 8, 8}, {buf + 16, 2}), MemoryAlignmentError);
        CHECK(dev.read_register(HW_REG_ERR_CODE) == HW_ERR_ALIGNMENT);
    }
    SECTION("jobs must fit in SRAM") {
        DeviceDriver dev(DeviceConfig{16, 1'000'000, 16}, &kMockOps);
        configure(dev, 4, 2, 1, 1);  // 4 + 8 + 4 (aligned 2) = 16 bytes fits exactly
        CHECK_NOTHROW(dev.run({buf, 4}, {buf + 8, 8}, {buf + 16, 2}));
        dev.write_register(HW_REG_TIMESTEPS, 2);
        CHECK_THROWS_AS(dev.run({buf, 8}, {buf + 8, 8}, {buf + 16, 4}), SramOverflowError);
    }
    SECTION("watchdog aborts jobs that exceed the cycle budget") {
        DeviceDriver dev(DeviceConfig{1024, 40, 1}, &kMockOps);
        configure(dev, 4, 2, 1, 1);  // 2 neurons * 4 MACs + 32 overhead = 40 cycles: OK
        CHECK_NOTHROW(dev.run({buf, 4}, {buf + 8, 8}, {buf + 16, 2}));
        dev.write_register(HW_REG_TIMESTEPS, 2);
        CHECK_THROWS_AS(dev.run({buf, 8}, {buf + 8, 8}, {buf + 16, 4}), DeviceTimeoutError);
        CHECK(dev.read_register(HW_REG_ERR_CODE) == HW_ERR_TIMEOUT);
    }
}

TEST_CASE("Driver rejects malformed configuration", "[driver]") {
    CHECK_THROWS_AS(DeviceDriver(DeviceConfig{0, 1, 1}), std::invalid_argument);
    const kernel_ops_t wrong_abi = {"old", KERNEL_ABI_VERSION + 1, &MockKernel::execute};
    CHECK_THROWS_AS(DeviceDriver(DeviceConfig{}, &wrong_abi), std::invalid_argument);
    CHECK_THROWS_AS(DeviceDriver(DeviceConfig{}, nullptr), std::invalid_argument);
}
