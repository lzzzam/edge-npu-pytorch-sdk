/*
 * lif_snn_kernel.c — [MATH MODULE] Leaky Integrate-and-Fire neuron as a digital RC + comparator.
 *
 *   v[t] = sat32( floor(alpha * v[t-1] / 128) + sum_i w[i] * x[t][i] )
 *   s[t] = v[t] >= threshold ;  if s[t]: v[t] = 0
 *
 * Membrane state starts at 0 for every sample. Python mirror: kernels.LIFKernel.reference_int.
 */
#include <stddef.h>

#include "kernel_ops.h"

/* floor(x / 128) without relying on implementation-defined signed right shift. */
static int64_t floor_div_128(int64_t x) { return x >= 0 ? x / 128 : -((-x + 127) / 128); }

static int32_t saturate_i32(int64_t x) {
    if (x > INT32_MAX) return INT32_MAX;
    if (x < INT32_MIN) return INT32_MIN;
    return (int32_t)x;
}

static kernel_status_t lif_execute(const hw_registers_t* regs, const int8_t* input,
                                   const int8_t* weights, int8_t* output) {
    if (regs == NULL || input == NULL || weights == NULL || output == NULL) return KERNEL_ERR_NULL_PTR;
    if (regs->decay_alpha > 128u || regs->threshold <= 0) return KERNEL_ERR_BAD_CONFIG;

    const size_t n_in = regs->in_features, n_out = regs->out_features, steps = regs->timesteps;
    const int64_t alpha = (int64_t)regs->decay_alpha;

    for (size_t b = 0; b < regs->batch; ++b) {
        for (size_t j = 0; j < n_out; ++j) {
            const int8_t* w = weights + j * n_in;
            int32_t v_mem = 0;
            for (size_t t = 0; t < steps; ++t) {
                const size_t frame = b * steps + t;
                const int8_t* x = input + frame * n_in;
                int64_t current = 0;
                for (size_t i = 0; i < n_in; ++i) current += (int32_t)w[i] * (int32_t)x[i];

                v_mem = saturate_i32(floor_div_128(alpha * v_mem) + current);
                const int fire = v_mem >= regs->threshold;
                output[frame * n_out + j] = (int8_t)fire;
                if (fire) v_mem = 0;
            }
        }
    }
    return KERNEL_OK;
}

static const kernel_ops_t LIF_OPS = {"lif_snn", KERNEL_ABI_VERSION, lif_execute};

const kernel_ops_t* kernel_default_ops(void) { return &LIF_OPS; }
