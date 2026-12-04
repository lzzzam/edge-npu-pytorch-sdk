/*
 * hw_registers.hpp — [PLUMBING] Simulated MMIO register map of the edge accelerator.
 *
 * Like a vendor CMSIS device header, the first half of this file is plain C so that
 * bare-metal C kernels and the C++ host runtime share a single source of truth for
 * the register layout. C++-only conveniences live behind `__cplusplus`.
 */
#ifndef EDGE_ACCEL_HW_REGISTERS_HPP
#define EDGE_ACCEL_HW_REGISTERS_HPP

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Register file as seen through the MMIO window. Every register is 32 bits wide. */
typedef struct hw_registers_t {
    uint32_t ctrl;         /* 0x00 RW  control bits (HW_CTRL_*)                    */
    uint32_t status;       /* 0x04 W1C status flags (HW_STATUS_*)                  */
    int32_t threshold;     /* 0x08 RW  firing threshold (fixed-point, signed)      */
    uint32_t decay_alpha;  /* 0x0C RW  membrane decay, Q0.7 (128 == no leak)       */
    uint32_t in_features;  /* 0x10 RW  input vector length                         */
    uint32_t out_features; /* 0x14 RW  number of neurons / output channels         */
    uint32_t timesteps;    /* 0x18 RW  sequence length per sample                  */
    uint32_t batch;        /* 0x1C RW  number of independent samples               */
    uint32_t input_addr;   /* 0x20 RW  SRAM address of input buffer   (DMA mapped) */
    uint32_t weight_addr;  /* 0x24 RW  SRAM address of weight buffer  (DMA mapped) */
    uint32_t output_addr;  /* 0x28 RW  SRAM address of output buffer  (DMA mapped) */
    uint32_t err_code;     /* 0x2C RO  last error (HW_ERR_*)                       */
    uint32_t cycle_count;  /* 0x30 RO  cycles consumed by the last job (saturates) */
} hw_registers_t;

/* Register offsets (bytes from MMIO base). */
#define HW_REG_CTRL 0x00u
#define HW_REG_STATUS 0x04u
#define HW_REG_THRESHOLD 0x08u
#define HW_REG_DECAY_ALPHA 0x0Cu
#define HW_REG_IN_FEATURES 0x10u
#define HW_REG_OUT_FEATURES 0x14u
#define HW_REG_TIMESTEPS 0x18u
#define HW_REG_BATCH 0x1Cu
#define HW_REG_INPUT_ADDR 0x20u
#define HW_REG_WEIGHT_ADDR 0x24u
#define HW_REG_OUTPUT_ADDR 0x28u
#define HW_REG_ERR_CODE 0x2Cu
#define HW_REG_CYCLE_COUNT 0x30u

/* CTRL bitfields. */
#define HW_CTRL_ENABLE (1u << 0)     /* power/clock gate the compute array        */
#define HW_CTRL_START (1u << 1)      /* self-clearing; driven by the DMA doorbell */
#define HW_CTRL_SOFT_RESET (1u << 2) /* self-clearing; restores reset values      */

/* STATUS bitfields. DONE and ERROR are write-1-to-clear. */
#define HW_STATUS_READY (1u << 0)
#define HW_STATUS_BUSY (1u << 1)
#define HW_STATUS_DONE (1u << 2)
#define HW_STATUS_ERROR (1u << 3)

/* ERR_CODE values. Kernel-reported errors are HW_ERR_KERNEL_BASE + kernel status. */
#define HW_ERR_NONE 0x00u
#define HW_ERR_NOT_ENABLED 0x01u
#define HW_ERR_ALIGNMENT 0x02u
#define HW_ERR_SRAM_OVERFLOW 0x03u
#define HW_ERR_SHAPE 0x04u
#define HW_ERR_TIMEOUT 0x05u
#define HW_ERR_BAD_REGISTER 0x06u
#define HW_ERR_KERNEL_BASE 0x80u

/* DMA engine moves 32-bit words: every buffer must start on a word boundary. */
#define HW_DMA_ALIGNMENT 4u

#ifdef __cplusplus
} /* extern "C" */

#include <cstddef>

namespace edge_accel::hw {

inline constexpr uint32_t kRegisterFileBytes = sizeof(hw_registers_t);
inline constexpr uint32_t kRegisterWidthBytes = sizeof(uint32_t);

static_assert(offsetof(hw_registers_t, ctrl) == HW_REG_CTRL);
static_assert(offsetof(hw_registers_t, status) == HW_REG_STATUS);
static_assert(offsetof(hw_registers_t, threshold) == HW_REG_THRESHOLD);
static_assert(offsetof(hw_registers_t, decay_alpha) == HW_REG_DECAY_ALPHA);
static_assert(offsetof(hw_registers_t, in_features) == HW_REG_IN_FEATURES);
static_assert(offsetof(hw_registers_t, out_features) == HW_REG_OUT_FEATURES);
static_assert(offsetof(hw_registers_t, timesteps) == HW_REG_TIMESTEPS);
static_assert(offsetof(hw_registers_t, batch) == HW_REG_BATCH);
static_assert(offsetof(hw_registers_t, input_addr) == HW_REG_INPUT_ADDR);
static_assert(offsetof(hw_registers_t, weight_addr) == HW_REG_WEIGHT_ADDR);
static_assert(offsetof(hw_registers_t, output_addr) == HW_REG_OUTPUT_ADDR);
static_assert(offsetof(hw_registers_t, err_code) == HW_REG_ERR_CODE);
static_assert(offsetof(hw_registers_t, cycle_count) == HW_REG_CYCLE_COUNT);
static_assert(kRegisterFileBytes == HW_REG_CYCLE_COUNT + kRegisterWidthBytes,
              "register file must be densely packed 32-bit words");

/* Power-on reset values. */
inline constexpr hw_registers_t kResetValues = {
    /*ctrl=*/0u,
    /*status=*/HW_STATUS_READY,
    /*threshold=*/1,
    /*decay_alpha=*/128u,
    /*in_features=*/0u,
    /*out_features=*/0u,
    /*timesteps=*/1u,
    /*batch=*/1u,
    /*input_addr=*/0u,
    /*weight_addr=*/0u,
    /*output_addr=*/0u,
    /*err_code=*/HW_ERR_NONE,
    /*cycle_count=*/0u,
};

constexpr bool is_read_only(uint32_t offset) noexcept {
    return offset == HW_REG_ERR_CODE || offset == HW_REG_CYCLE_COUNT;
}

}  // namespace edge_accel::hw

#endif /* __cplusplus */

#endif /* EDGE_ACCEL_HW_REGISTERS_HPP */
