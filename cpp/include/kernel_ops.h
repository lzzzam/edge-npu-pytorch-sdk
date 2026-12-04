/*
 * kernel_ops.h — [PLUGGABLE MATH INTERFACE] Pure C ABI for swappable compute kernels.
 *
 * The device driver and pybind11 bridge only ever talk to a `kernel_ops_t` vtable.
 * Swapping the neuron model (e.g. LIF spiking -> quantized Linear+ReLU) means
 * providing a different translation unit that implements `kernel_default_ops()`;
 * see EDGE_ACCEL_KERNEL_SOURCE in CMakeLists.txt.
 */
#ifndef EDGE_ACCEL_KERNEL_OPS_H
#define EDGE_ACCEL_KERNEL_OPS_H

#include <stdint.h>

#include "hw_registers.hpp"

#ifdef __cplusplus
extern "C" {
#endif

#define KERNEL_ABI_VERSION 1u

typedef enum kernel_status_t {
    KERNEL_OK = 0,
    KERNEL_ERR_NULL_PTR = 1,
    KERNEL_ERR_BAD_CONFIG = 2
} kernel_status_t;

/*
 * Execute one job described by `regs`.
 *   input   : int8 [batch][timesteps][in_features]
 *   weights : int8 [out_features][in_features]
 *   output  : int8 [batch][timesteps][out_features]
 * Kernels must be re-entrant and must not allocate from the heap.
 */
typedef kernel_status_t (*kernel_execute_fn)(const hw_registers_t* regs,
                                             const int8_t* input,
                                             const int8_t* weights,
                                             int8_t* output);

typedef struct kernel_ops_t {
    const char* name;
    uint32_t abi_version;
    kernel_execute_fn execute;
} kernel_ops_t;

/* Provided by exactly one kernel module linked into the runtime. */
const kernel_ops_t* kernel_default_ops(void);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* EDGE_ACCEL_KERNEL_OPS_H */
