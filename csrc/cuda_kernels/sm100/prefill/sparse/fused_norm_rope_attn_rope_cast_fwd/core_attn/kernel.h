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

// The most CTAs KernelStreamK launches (one per SM)
static constexpr int MAX_STREAM_K_CTAS = 160;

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

    // Decode, KernelStreamK only (zero otherwise); see core_attn/config.h. CTA c runs units [sk_range_begin[c],
    // sk_range_begin[c + 1]). A helper part stores into the slot of its CTA; sk_flags is zero between launches (each
    // finisher resets the flag it consumed)
    uint32_t sk_num_ctas;
    uint32_t sk_blocks_per_token;
    uint16_t sk_range_begin[MAX_STREAM_K_CTAS + 1];
    float* __restrict__ sk_o_accum;     // [sk_num_ctas][32 uint4 per thread][128 threads] of 8 bf16: the unnormalized O
    float2* __restrict__ sk_ml_accum;   // [sk_num_ctas][h_q]: (max in log2 units, row sum)
    uint32_t* __restrict__ sk_flags;    // [sk_num_ctas]: 1 once the CTA's helper part has stored
};

template<SparseAttnFwdMode FWD_MODE>
using ParamT = std::conditional_t<is_decode_v<FWD_MODE>, ParamsTemplate<SparseAttnDecodeParams>, ParamsTemplate<SparseAttnFwdParams>>;

template<Config CONFIG>
void run_fused_norm_rope_attn_rope_cast_fwd_kernel(const ParamT<CONFIG.FWD_MODE>& params);

// Decode only: the variant of KernelBalanced (see config.h); instantiated for the h64 kernels on the fp4 extra cache
template<Config CONFIG>
void run_fused_norm_rope_attn_rope_cast_decode_balanced_kernel(const ParamT<CONFIG.FWD_MODE>& params);

// Decode only: KernelStreamK (see config.h); instantiated for the h64 kernels on the fp4 extra cache
template<Config CONFIG>
void run_fused_norm_rope_attn_rope_cast_decode_stream_k_kernel(const ParamT<CONFIG.FWD_MODE>& params);

}
