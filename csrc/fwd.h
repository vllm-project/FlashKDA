#pragma once
#include <cstdint>

#include <cuda_runtime.h>

#include <cutlass/bfloat16.h>

enum class FlashKdaStateDtype { BF16, FP32 };
enum class FlashKdaGateMode { Bounded, Softplus };

// Token strides are in elements; zero selects the dense H*D layout.
// Non-null initial_state_ptr / final_state_ptr enables state load / store.
template <
    int D,
    FlashKdaStateDtype StateT = FlashKdaStateDtype::BF16,
    bool HasCheckpoint = false>
void launch_fwd(
    cutlass::bfloat16_t const* q_ptr,
    cutlass::bfloat16_t const* k_ptr,
    cutlass::bfloat16_t const* v_ptr,
    cutlass::bfloat16_t const* g_bf16_ptr,
    cutlass::bfloat16_t const* beta_ptr,
    void const* initial_state_ptr,
    float scale,
    void* final_state_ptr,
    void* checkpoint_state_ptr,
    int32_t const* checkpoint_offsets_ptr,
    cutlass::bfloat16_t* out_ptr,
    void* workspace_ptr,
    int total_tiles,
    int T_total,
    int H,
    int N,
    int64_t q_token_stride,
    int64_t k_token_stride,
    int64_t v_token_stride,
    int32_t const* cu_seqlens_ptr,
    float const* A_log_ptr,
    float const* dt_bias_ptr,
    float gate_scale,
    FlashKdaGateMode gate_mode,
    int num_sms,
    cudaStream_t stream
);

// The two kernels of launch_fwd as standalone launches. launch_prepare (K1)
// fills ``workspace`` from q, k, g and beta; launch_recurrence (K2) reads
// that workspace with v and beta and writes ``out`` and the states. Both
// must use the same geometry (total_tiles, T_total, H, N, cu_seqlens).
template <int D>
void launch_prepare(
    cutlass::bfloat16_t const* q_ptr,
    cutlass::bfloat16_t const* k_ptr,
    cutlass::bfloat16_t const* g_bf16_ptr,
    cutlass::bfloat16_t const* beta_ptr,
    float scale,
    void* workspace_ptr,
    int total_tiles,
    int T_total,
    int H,
    int N,
    int64_t q_token_stride,
    int64_t k_token_stride,
    int32_t const* cu_seqlens_ptr,
    float const* A_log_ptr,
    float const* dt_bias_ptr,
    float gate_scale,
    FlashKdaGateMode gate_mode,
    cudaStream_t stream
);

template <
    int D,
    FlashKdaStateDtype StateT = FlashKdaStateDtype::BF16,
    bool HasCheckpoint = false>
void launch_recurrence(
    cutlass::bfloat16_t const* v_ptr,
    cutlass::bfloat16_t const* beta_ptr,
    void const* initial_state_ptr,
    void* final_state_ptr,
    void* checkpoint_state_ptr,
    int32_t const* checkpoint_offsets_ptr,
    cutlass::bfloat16_t* out_ptr,
    void* workspace_ptr,
    int total_tiles,
    int T_total,
    int H,
    int N,
    int64_t v_token_stride,
    int32_t const* cu_seqlens_ptr,
    int num_sms,
    cudaStream_t stream
);
