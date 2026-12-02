#pragma once

#include "params.h"
#include "cuda_kernels/defines.h"

namespace sm100::prefill::fused_norm_rope_attn_rope_cast_fwd::core_attn {

// Compile-time configuration for the fused_norm_rope_attn_rope_cast core attention kernel.
// Notes:
//   - MODEL_TYPE is the format of `kv`: V4.1 fp8 (the only instantiated value)
//   - EXTRA_MODEL_TYPE (the format of `extra_kv`) is V41 (i.e. absent or fp8) or V41_FP4 (fp4 KV cache); prefill passes V41
struct Config {
    SparseAttnFwdMode FWD_MODE;
    ModelType MODEL_TYPE;          // Format of `kv`: V41
    ModelType EXTRA_MODEL_TYPE;    // Decode only, the format of the extra KV cache. V41 for prefill
    uint32_t H_Q;
    bool ENABLE_Q_NORM;
};

// Parameters for the fused Q-b-norm + Q RoPE + Core Attention Forward (prefill/decoding) + O RoPE + O Cast kernel
template<typename Base>
struct ParamsTemplate : Base {
    // Q Norm
    bool enable_q_norm;
    float rms_norm_eps;

    // Q/O RoPE
    uint32_t* __restrict__ token_positions;   // [s_q]
    bool is_rope_neox_style;    // Must be false
    uint32_t rope_dim;          // Must be 64
    float* __restrict__ cos_sin_cache;  // [*, rope_dim], must be contiguous, from vllm.RotaryEmbedding.cos_sin_cache

    // O Cast
    uint32_t n_wv_group;
    uint32_t wv_group_size;
    uint32_t num_per_channels;          // Must be 32
    bool use_tma_aligned_col_major_sf;  // Must be true
    bool round_sf;  // Must be true
    bool use_packed_ue8m0;  // Must be true

    // Output
    fp8_e4m3* __restrict__ out_fp8; // [s_q, n_wv_group, wv_group_size * d_v]
    uint32_t* __restrict__ out_sf;   // [s_q, n_wv_group, (wv_group_size*d_v) / 32 / 4], contiguous on the first (s_q) dim
    uint32_t stride_out_sf_wv_group, stride_out_sf_head_dim;

    // Decode, KernelBalanced only (zero otherwise). The last num_split_tokens query tokens each run as num_splits
    // jobs of num_blocks_per_split KV blocks, after the jobs of the other tokens, so the last wave is spread over
    // the SMs. Every part but the last to arrive stores its unnormalized O and (max, sum) to the accumulators; the
    // last part, counted in split_counters (zero between launches; that part resets them), merges them with its own
    // and runs the epilogue
    uint32_t num_split_tokens;
    uint32_t num_splits;
    uint32_t num_blocks_per_split;
    float* __restrict__ split_o_accum;      // [num_split_tokens * num_splits, D_VO / 4 / 2, 128 threads] of float4
    float2* __restrict__ split_ml_accum;    // [num_split_tokens * num_splits, h_q]: (max in log2 units, row sum)
    uint32_t* __restrict__ split_counters;  // [num_split_tokens][2]: parts arrived, parts stored
};

template<SparseAttnFwdMode FWD_MODE>
using ParamT = std::conditional_t<is_decode_v<FWD_MODE>, ParamsTemplate<SparseAttnDecodeParams>, ParamsTemplate<SparseAttnFwdParams>>;

template<Config CONFIG>
void run_fused_norm_rope_attn_rope_cast_fwd_kernel(const ParamT<CONFIG.FWD_MODE>& params);

// Decode only: the variant of KernelBalanced (see config.h); instantiated for the h64 kernels on the fp4 extra cache
template<Config CONFIG>
void run_fused_norm_rope_attn_rope_cast_decode_balanced_kernel(const ParamT<CONFIG.FWD_MODE>& params);

}
