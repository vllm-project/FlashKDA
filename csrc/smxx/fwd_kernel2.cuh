#pragma once

#include <type_traits>

#include "utils.cuh"

#include "cutlass/arch/reg_reconfig.h"

// On sm_12x ptxas drops setmaxnreg with a performance warning, because the
// bulk copies become extern calls. K2's ~98 KB of smem only fits one block
// per SM there anyway, so launch one block and skip the reallocation.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
#define FLASHKDA_K2_REG_REALLOC 0
#else
#define FLASHKDA_K2_REG_REALLOC 1
#endif

// sm_10x ptxas branches around the in-loop state spill, so spill after the loop.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ / 100 == 10
#define FLASHKDA_K2_SPILL_AFTER_UPDATE 1
#else
#define FLASHKDA_K2_SPILL_AFTER_UPDATE 0
#endif

template <int NumThreads>
constexpr int k2_min_blocks_per_sm() {
    return (NumThreads == 256 && !FLASHKDA_K2_REG_REALLOC) ? 1 : 2;
}

template <int D, int CHUNK = 16, int VD = D>
struct K2Layouts {
    using MMALayout = decltype(tile_to_shape(
        GMMA::Layout_K_INTER_Atom<cute::bfloat16_t>{},
        make_shape(Int<CHUNK>{}, Int<D>{}),
        LayoutLeft{}
    ));
    using TransposedMMALayout = decltype(tile_to_shape(
        GMMA::Layout_MN_INTER_Atom<cute::bfloat16_t>{},
        make_shape(Int<D>{}, Int<CHUNK>{}),
        LayoutRight{}
    ));
    using VOLayout = decltype(tile_to_shape(
        GMMA::Layout_K_SW128_Atom<cute::bfloat16_t>{},
        make_shape(Int<CHUNK>{}, Int<VD>{}),
        LayoutLeft{}
    ));
    using BetaSmemLayout = Layout<Shape<Int<32>>, Stride<Int<1>>>;
    using StateSmemLayout = decltype(tile_to_shape(
        GMMA::Layout_K_SW128_Atom<cute::bfloat16_t>{},
        make_shape(Int<VD>{}, Int<D>{}),
        LayoutLeft{}
    ));
    using TransposedStateSmemLayout = decltype(tile_to_shape(
        GMMA::Layout_MN_SW128_Atom<cute::bfloat16_t>{},
        make_shape(Int<D>{}, Int<VD>{}),
        LayoutRight{}
    ));
    using GTotalLayout = Layout<Shape<Int<D>>, Stride<Int<1>>>;
    using LMLayout = decltype(tile_to_shape(
        GMMA::Layout_K_INTER_Atom<cute::bfloat16_t>{},
        make_shape(Int<CHUNK>{}, Int<CHUNK>{}),
        LayoutLeft{}
    ));

    using TMABetaSmemLayout = BetaSmemLayout;  // 1D TMA, no dummy dim
    using TMAVOLayout = decltype(composition(
        VOLayout{}.layout_a(),
        VOLayout{}.offset(),
        prepend(VOLayout{}.layout_b())
    ));
    using TMAStateSmemLayout = decltype(composition(
        StateSmemLayout{}.layout_a(),
        StateSmemLayout{}.offset(),
        prepend(StateSmemLayout{}.layout_b())
    ));

    // FP32 state layout (128B swizzled atom: 8x32 floats)
    using FP32StateSmemLayout = decltype(tile_to_shape(
        GMMA::Layout_K_SW128_Atom<float>{},
        make_shape(Int<VD>{}, Int<D>{}),
        LayoutLeft{}
    ));
    using TMAFP32StateSmemLayout = decltype(composition(
        FP32StateSmemLayout{}.layout_a(),
        FP32StateSmemLayout{}.offset(),
        prepend(FP32StateSmemLayout{}.layout_b())
    ));
};

template <class Layouts, int InputStages, int OutputStages>
struct SharedStorageK2 {
    using BF16 = cutlass::bfloat16_t;
    using VOLayout = typename Layouts::VOLayout;
    using BetaSmemLayout = typename Layouts::BetaSmemLayout;
    using StateSmemLayout = typename Layouts::StateSmemLayout;
    using GTotalLayout = typename Layouts::GTotalLayout;
    using LMLayout = typename Layouts::LMLayout;
    using MMALayout = typename Layouts::MMALayout;

    alignas(128) cute::ArrayEngine<BF16, cute::cosize_v<StateSmemLayout>> state_acc;

    struct InputStorage {
        alignas(128) cute::ArrayEngine<BF16, cute::cosize_v<VOLayout>> v;
        alignas(128) cute::ArrayEngine<BF16, cute::cosize_v<BetaSmemLayout>> beta;
        alignas(128) cute::ArrayEngine<BF16, cute::cosize_v<MMALayout>> k_decayed;
        alignas(128) cute::ArrayEngine<BF16, cute::cosize_v<MMALayout>> q_decayed;
        alignas(128) cute::ArrayEngine<BF16, cute::cosize_v<MMALayout>> k_restored;
        alignas(128) cute::ArrayEngine<float, cute::cosize_v<GTotalLayout>> g_total;
        alignas(128) cute::ArrayEngine<BF16, cute::cosize_v<LMLayout>> INV;
        alignas(128) cute::ArrayEngine<BF16, cute::cosize_v<LMLayout>> Mqk;
    };

    struct OutputStorage {
        alignas(128) cute::ArrayEngine<BF16, cute::cosize_v<VOLayout>> out;
    };

    // Anonymous union: pipeline buffers share space with fp32 state conversion buffer.
    // FP32 state load/store happens before/after the pipeline loop, so no overlap.
    union {
        struct {
            InputStorage input[InputStages];
            OutputStorage output[OutputStages];
        };
        alignas(128) char state_fp32_buf[cute::cosize_v<StateSmemLayout> * sizeof(float)];
    };

    typename cutlass::PipelineTmaAsync<InputStages>::SharedStorage load_pipeline;
    typename cutlass::PipelineAsync<OutputStages>::SharedStorage store_pipeline;
    alignas(16) cutlass::arch::ClusterTransactionBarrier state_acc_tma_barrier;
};

template <class CFragment, class BFragment>
CUTLASS_DEVICE void movm_transpose_c_to_b_16x16(
    CFragment const& source,
    BFragment& destination
) {
    static_assert(sizeof(CFragment) == 4 * sizeof(uint32_t));
    static_assert(sizeof(BFragment) == 4 * sizeof(uint32_t));

    auto const* source_regs = reinterpret_cast<uint32_t const*>(&source(0));
    auto* destination_regs = reinterpret_cast<uint32_t*>(&destination(0));
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        SM75_U32x1_MOVM_T::copy(source_regs[i], destination_regs[i]);
    }
}

struct ToBF16 {
    CUTLASS_DEVICE cutlass::bfloat16_t operator()(float x) const { return cutlass::bfloat16_t(x); }
};

struct ToF32 {
    CUTLASS_DEVICE float operator()(cutlass::bfloat16_t x) const { return bf16_to_f32(x); }
};

// Makes a bf16 copy of a state fragment. The state itself stays fp32. The
// tensor-core B operand and the shared-memory tile take bf16.
template <class BF16Fragment, class AccFragment>
CUTLASS_DEVICE BF16Fragment narrow_state(AccFragment const& acc) {
    BF16Fragment narrowed;
    cute::transform(acc, narrowed, ToBF16{});
    return narrowed;
}

// ==================== Kernel 2: Recurrence ====================
template <
    class TmaLoadV,
    class TmaLoadBeta,
    class TmaLoadState,
    class TmaStoreState,
    class TmaStoreOut,
    int CHUNK,
    int D,
    int InputStages,
    int OutputStages,
    int NumThreads,
    bool StateFP32 = false,
    bool HasCheckpoint = false,
    int VD = D
>
__global__ void __launch_bounds__(NumThreads, k2_min_blocks_per_sm<NumThreads>())
_flash_kda_fwd_recurrence(
    CUTE_GRID_CONSTANT TmaLoadV const tma_load_v,
    CUTE_GRID_CONSTANT TmaLoadBeta const tma_load_beta,
    CUTE_GRID_CONSTANT TmaLoadState const tma_load_initial_state,
    CUTE_GRID_CONSTANT TmaStoreState const tma_store_final_state,
    CUTE_GRID_CONSTANT TmaStoreOut const tma_store_out,
    cutlass::bfloat16_t* out_raw_ptr,
    void* checkpoint_state_raw,
    int32_t const* checkpoint_offsets,
    int T_total,
    int H,
    int N,
    int32_t const* cu_seqlens,
    int total_tiles,
    bool has_state_in,
    bool has_state_out,
    cutlass::bfloat16_t const* ws_kd,
    cutlass::bfloat16_t const* ws_qd,
    cutlass::bfloat16_t const* ws_kr,
    float const* ws_gt,
    cutlass::bfloat16_t const* ws_inv,
    cutlass::bfloat16_t const* ws_mqk
) {
    using BF16 = cutlass::bfloat16_t;
    using StateT = std::conditional_t<StateFP32, float, BF16>;
    auto* checkpoint_state_ptr = static_cast<StateT*>(checkpoint_state_raw);
    static_assert(D % VD == 0, "VD must divide D");
    static_assert(VD == 64 || VD == D,
                  "K2 currently supports the original V tile or VD=64");
    using Layouts = K2Layouts<D, CHUNK, VD>;
    using MMALayout = typename Layouts::MMALayout;
    using TransposedMMALayout = typename Layouts::TransposedMMALayout;
    using VOLayout = typename Layouts::VOLayout;
    using BetaSmemLayout = typename Layouts::BetaSmemLayout;
    using StateSmemLayout = typename Layouts::StateSmemLayout;
    using TransposedStateSmemLayout = typename Layouts::TransposedStateSmemLayout;
    using GTotalLayout = typename Layouts::GTotalLayout;
    using LMLayout = typename Layouts::LMLayout;
    using TMAVOLayout = typename Layouts::TMAVOLayout;
    using TMABetaSmemLayout = typename Layouts::TMABetaSmemLayout;
    using TMAStateSmemLayout = typename Layouts::TMAStateSmemLayout;
    using SharedStorageT = SharedStorageK2<Layouts, InputStages, OutputStages>;

    // --- shared memory
    extern __shared__ __align__(128) unsigned char shared_mem[];
    SharedStorageT& shared_storage =
        *reinterpret_cast<SharedStorageT*>(shared_mem);

    constexpr int kWarpSize = 32;
    constexpr int kComputeThreads = 128;
    constexpr int kVSlices = D / VD;
    // The full-width fp32 state needs more than 168 registers, so that path
    // runs 256 threads and warpgroup 1 (load/store) hands registers to
    // warpgroup 0 (math) via setmaxnreg. The V-split path keeps 192.
    constexpr bool kFullWidthThreads = NumThreads == 2 * kComputeThreads;
    constexpr bool kRegRealloc = kFullWidthThreads && FLASHKDA_K2_REG_REALLOC;
    static_assert(kFullWidthThreads || NumThreads == kComputeThreads + 2 * kWarpSize,
                  "K2 runs one math warpgroup plus load/store warps");
    constexpr bool kSpillAfterUpdate = FLASHKDA_K2_SPILL_AFTER_UPDATE;
    // An fp32 state moves between global memory and the fp32 register
    // accumulators through state_fp32_buf without passing through bf16, so a
    // call resumed from final_state or a checkpoint reproduces the tiles of a
    // single longer call bit for bit. state_fp32_buf aliases the pipeline
    // buffers; these barriers order its use against the load and store warps.
    constexpr uint32_t kStateInReadBarrier = 1;    // math warps -> load warp
    constexpr uint32_t kStateOutFreeBarrier = 2;   // store warp -> math warps
    constexpr uint32_t kStateOutReadyBarrier = 3;  // math warps -> store warp
    constexpr uint32_t kProducerRegs = kSpillAfterUpdate ? 32 : 40;
    constexpr uint32_t kMathRegs = kSpillAfterUpdate ? 224 : 216;
    static_assert(kComputeThreads * (kProducerRegs + kMathRegs) <=
                      2 * kComputeThreads * 128,
                  "reallocation must fit the launch register budget");
#if defined(__CUDA_ARCH__) && FLASHKDA_K2_REG_REALLOC && !defined(CUDA_CTA_RECONFIG_ACTIVATED)
#error "K2 needs setmaxnreg: without it the fp32 state spills"
#endif

    // Transaction bytes: v + beta + k_decayed + q_decayed + k_restored + g_total + INV + Mqk
    constexpr uint32_t kTmaTransactionBytes =
        uint32_t(cute::cosize_v<VOLayout>) * uint32_t(sizeof(BF16)) +
        uint32_t(32) * uint32_t(sizeof(BF16)) +  // beta (bf16, sigmoid fused)
        uint32_t(cute::cosize_v<MMALayout>) * uint32_t(sizeof(BF16)) * 3 +
        uint32_t(cute::cosize_v<GTotalLayout>) * uint32_t(sizeof(float)) +
        uint32_t(cute::cosize_v<LMLayout>) * uint32_t(sizeof(BF16)) * 2;

    // --- warp specialization
    int warp_id = cutlass::canonical_warp_idx_sync();
    bool lane_predicate = cute::elect_one_sync();
    WarpRole warp_role = WarpRole::NonParticipant;
    if (warp_id < kComputeThreads / kWarpSize) {
        warp_role = WarpRole::MMA;
    } else if (warp_id < kComputeThreads / kWarpSize + 1) {
        warp_role = WarpRole::LOAD_QKG;
    } else if (warp_id < kComputeThreads / kWarpSize + 2) {
        warp_role = WarpRole::STORE;
    }

    if (has_state_in) {
        if (warp_role == WarpRole::LOAD_QKG && lane_predicate) {
            shared_storage.state_acc_tma_barrier.init(1);
            cutlass::arch::fence_barrier_init();
        }
    }

    using LoadPipelineState = cutlass::PipelineState<InputStages>;
    using LoadPipeline = cutlass::PipelineTmaAsync<InputStages>;
    LoadPipeline load_pipeline = make_load_pipeline<InputStages>(
        shared_storage.load_pipeline,
        kTmaTransactionBytes,
        warp_role, 1, kComputeThreads
    );
    using StorePipelineState = cutlass::PipelineState<OutputStages>;
    using StorePipeline = cutlass::PipelineAsync<OutputStages>;
    StorePipeline store_pipeline = make_store_pipeline<OutputStages>(
        shared_storage.store_pipeline,
        warp_role, kComputeThreads, 1
    );
    // Both pipeline constructors initialize shared barriers. One collective
    // wait covers them and the optional state-load barrier above.
    cutlass::pipeline_init_wait(1);

    // --- per-block sequence info
    int v_idx = int(blockIdx.x) % kVSlices;
    int head_idx = int(blockIdx.x) / kVSlices;
    // vLLM orders decodes before prefills. Reverse that order so the
    // long-running prefill CTAs are issued first.
    int seq_idx = N - 1 - int(blockIdx.y);
    int64_t bos = __shfl_sync(0xffffffff, cu_seqlens[seq_idx], 0);
    int64_t eos = __shfl_sync(0xffffffff, cu_seqlens[seq_idx + 1], 0);
    // Compute tile_base via linear scan (no host-precomputed table).
    // Broadcast via shfl_sync so ptxas keeps it in uniform (UR) registers.
    int tb = 0;
    for (int i = 0; i < seq_idx; i++) {
        tb += (int(cu_seqlens[i + 1] - cu_seqlens[i]) + CHUNK - 1) / CHUNK;
    }
    int tile_base = __shfl_sync(0xffffffff, tb, 0);
    int seq_len  = int(eos - bos);
    int t_tiles  = (seq_len + CHUNK - 1) / CHUNK;

    // --- Load initial state
    if (has_state_in && !StateFP32) {
        // BF16 state: TMA load directly into state_acc
        if (warp_role == WarpRole::LOAD_QKG) {
            using BarrierType = cutlass::arch::ClusterTransactionBarrier::ValueType;
            constexpr uint32_t kStateTransactionBytes = cute::cosize_v<StateSmemLayout> * sizeof(BF16);

            Tensor g_init = tma_load_initial_state.get_tma_tensor(make_shape(N * H, D, D));
            auto init_off = g_init.layout()(seq_idx * H + head_idx, v_idx * VD, 0);
            Tensor g_init_tile = make_tensor(g_init.data() + init_off,
                make_layout(make_shape(Int<1>{}, Int<VD>{}, Int<D>{}), stride(g_init.layout())));
            Tensor s_state = make_tensor(make_smem_ptr(shared_storage.state_acc.begin()), TMAStateSmemLayout{});

            auto cta_tma_load_state = tma_load_initial_state.get_slice(Int<0>{});
            if (cute::elect_one_sync()) {
                shared_storage.state_acc_tma_barrier.arrive_and_expect_tx(kStateTransactionBytes);
                cute::copy(
                    tma_load_initial_state.with(reinterpret_cast<BarrierType&>(shared_storage.state_acc_tma_barrier)),
                    cta_tma_load_state.partition_S(g_init_tile),
                    cta_tma_load_state.partition_D(s_state)
                );
            }
            shared_storage.state_acc_tma_barrier.wait(0);
        }
        __syncthreads();
    } else if (has_state_in && StateFP32) {
        // FP32 state: TMA load fp32 into pipeline buffer, then convert to bf16 in state_acc
        using FP32StateSmemLayout = typename Layouts::FP32StateSmemLayout;
        using TMAFP32StateSmemLayout = typename Layouts::TMAFP32StateSmemLayout;

        if (warp_role == WarpRole::LOAD_QKG) {
            using BarrierType = cutlass::arch::ClusterTransactionBarrier::ValueType;
            constexpr uint32_t kFP32StateTransactionBytes = cute::cosize_v<StateSmemLayout> * sizeof(float);

            Tensor g_init = tma_load_initial_state.get_tma_tensor(make_shape(N * H, D, D));
            auto init_off = g_init.layout()(seq_idx * H + head_idx, v_idx * VD, 0);
            Tensor g_init_tile = make_tensor(g_init.data() + init_off,
                make_layout(make_shape(Int<1>{}, Int<VD>{}, Int<D>{}), stride(g_init.layout())));
            Tensor s_fp32 = make_tensor(
                make_smem_ptr(reinterpret_cast<float*>(shared_storage.state_fp32_buf)),
                TMAFP32StateSmemLayout{});

            auto cta_tma_load_state = tma_load_initial_state.get_slice(Int<0>{});
            if (cute::elect_one_sync()) {
                shared_storage.state_acc_tma_barrier.arrive_and_expect_tx(kFP32StateTransactionBytes);
                cute::copy(
                    tma_load_initial_state.with(reinterpret_cast<BarrierType&>(shared_storage.state_acc_tma_barrier)),
                    cta_tma_load_state.partition_S(g_init_tile),
                    cta_tma_load_state.partition_D(s_fp32)
                );
            }
            shared_storage.state_acc_tma_barrier.wait(0);
        }
        // The math warps read the fp32 state straight into their accumulators.
        __syncthreads();
    } else {
        // No state in: zero-initialize state_acc
        {
            BF16* buf = shared_storage.state_acc.begin();
            constexpr int kTotal = cute::cosize_v<StateSmemLayout>;
            for (int i = threadIdx.x; i < kTotal; i += NumThreads) {
                buf[i] = BF16(0);
            }
        }
        // generic writes -> visible to async proxy (TMA state store covers t_tiles==0)
        cutlass::arch::fence_view_async_shared();
        __syncthreads();
    }

    // Every warp of a warpgroup must run setmaxnreg, idle warps included.
    // The idle warps stay alive for the fp32 final-state conversion below.
    if constexpr (kRegRealloc) {
        if (warp_id >= kComputeThreads / kWarpSize) {
            cutlass::arch::warpgroup_reg_dealloc<kProducerRegs>();
        }
    }

    // The first pipeline loads overwrite state_fp32_buf.
    if constexpr (StateFP32) {
        if (has_state_in && warp_role == WarpRole::LOAD_QKG) {
            cutlass::arch::NamedBarrier(kComputeThreads + kWarpSize, kStateInReadBarrier)
                .arrive_and_wait();
        }
    }

    // --- LOAD warp: issue TMA loads for v, beta, and workspace intermediates
    if (warp_role == WarpRole::LOAD_QKG && lane_predicate) {
        Tensor g_v = tma_load_v.get_tma_tensor(make_shape(H, T_total, D));
        Tensor g_beta = tma_load_beta.get_tma_tensor(make_shape(H * T_total));

        LoadPipelineState load_write = cutlass::make_producer_start_state<LoadPipeline>();
        auto cta_tma_load_v = tma_load_v.get_slice(Int<0>{});
        auto cta_tma_load_beta = tma_load_beta.get_slice(Int<0>{});
        for (int t = 0; t < t_tiles; ++t) {
            load_pipeline.producer_acquire(load_write);
            using LoadBarrierType = typename LoadPipeline::ProducerBarrierType;
            LoadBarrierType* tma_barrier = load_pipeline.producer_get_barrier(load_write);
            int stage = load_write.index();
            int ws_idx = head_idx * total_tiles + tile_base + t;

            // TMA load v
            auto v_off = g_v.layout()(head_idx, int(bos) + t * CHUNK, v_idx * VD);
            Tensor g_v_tile = make_tensor(g_v.data() + v_off,
                make_layout(make_shape(Int<1>{}, Int<CHUNK>{}, Int<VD>{}), stride(g_v.layout())));
            Tensor s_v_tile = make_tensor(make_smem_ptr(shared_storage.input[stage].v.begin()), TMAVOLayout{});
            cute::copy(tma_load_v.with(*tma_barrier),
                cta_tma_load_v.partition_S(g_v_tile), cta_tma_load_v.partition_D(s_v_tile));

            // TMA load beta (1D)
            int beta_linear = head_idx * T_total + (int(bos) + t * CHUNK);
            int beta_aligned = beta_linear & ~7;
            auto beta_off = g_beta.layout()(beta_aligned);
            Tensor g_beta_tile = make_tensor(g_beta.data() + beta_off, BetaSmemLayout{});
            Tensor s_beta_tile = make_tensor(make_smem_ptr(shared_storage.input[stage].beta.begin()), TMABetaSmemLayout{});
            cute::copy(tma_load_beta.with(*tma_barrier),
                cta_tma_load_beta.partition_S(g_beta_tile), cta_tma_load_beta.partition_D(s_beta_tile));

            // K1 stores byte images of its swizzled shared-memory tensors.
            // K2 uses the same layouts, so raw bulk copies restore them
            // directly without tensor-map coordinate work or repacking.
            cute::SM90_BULK_COPY_G2S::copy(
                ws_kd + int64_t(ws_idx) * (CHUNK * D),
                reinterpret_cast<uint64_t*>(tma_barrier),
                shared_storage.input[stage].k_decayed.begin(),
                int32_t(CHUNK * D * sizeof(BF16)));
            cute::SM90_BULK_COPY_G2S::copy(
                ws_qd + int64_t(ws_idx) * (CHUNK * D),
                reinterpret_cast<uint64_t*>(tma_barrier),
                shared_storage.input[stage].q_decayed.begin(),
                int32_t(CHUNK * D * sizeof(BF16)));
            cute::SM90_BULK_COPY_G2S::copy(
                ws_kr + int64_t(ws_idx) * (CHUNK * D),
                reinterpret_cast<uint64_t*>(tma_barrier),
                shared_storage.input[stage].k_restored.begin(),
                int32_t(CHUNK * D * sizeof(BF16)));
            cute::SM90_BULK_COPY_G2S::copy(
                ws_gt + int64_t(ws_idx) * D,
                reinterpret_cast<uint64_t*>(tma_barrier),
                shared_storage.input[stage].g_total.begin(),
                int32_t(D * sizeof(float)));
            cute::SM90_BULK_COPY_G2S::copy(
                ws_inv + int64_t(ws_idx) * (CHUNK * CHUNK),
                reinterpret_cast<uint64_t*>(tma_barrier),
                shared_storage.input[stage].INV.begin(),
                int32_t(CHUNK * CHUNK * sizeof(BF16)));
            cute::SM90_BULK_COPY_G2S::copy(
                ws_mqk + int64_t(ws_idx) * (CHUNK * CHUNK),
                reinterpret_cast<uint64_t*>(tma_barrier),
                shared_storage.input[stage].Mqk.begin(),
                int32_t(CHUNK * CHUNK * sizeof(BF16)));

            ++load_write;
        }
        load_pipeline.producer_tail(load_write);
    }

    // --- MMA warps
    if (warp_role == WarpRole::MMA) {
        // Inside the branch so that ptxas allocates the math loop against kMathRegs.
        if constexpr (kRegRealloc) {
            cutlass::arch::warpgroup_reg_alloc<kMathRegs>();
        }
        LoadPipelineState load_read;
        StorePipelineState out_write = cutlass::make_producer_start_state<StorePipeline>();
        int compute_tid = threadIdx.x;

        constexpr int kValueBlocksPerWarp =
            VD / ((kComputeThreads / kWarpSize) * 16);
        static_assert(
            kValueBlocksPerWarp == 1 || kValueBlocksPerWarp == 2);

        // Keep this warp's value columns of the recurrent [K,V] state in
        // BF16 C fragments for the entire chunk loop. Phase 1 transposes each
        // fragment into an MMA-B operand with MOVM_T; Phase 6 updates the C
        // fragment in place. Shared memory is touched only at entry and, when
        // requested, once more before the final-state TMA store.
        Tensor resident_s_acc_T = make_tensor(
            make_smem_ptr(shared_storage.state_acc.begin()),
            TransposedStateSmemLayout{});
        auto resident_mma = make_tiled_mma(
            MMA_Atom<SM80_16x8x16_F32BF16BF16F32_TN>{},
            Layout<Shape<_1,_1>>{},
            Tile<_16,_16,_16>{});
        const int resident_warp_id = compute_tid / kWarpSize;
        const int resident_lane_id = compute_tid % kWarpSize;
        auto resident_thr_mma = resident_mma.get_slice(resident_lane_id);
        auto resident_load_c = make_tiled_copy_C(
            Copy_Atom<SM75_U16x8_LDSM_T, BF16>{}, resident_mma);
        auto resident_thr_load_c = resident_load_c.get_slice(resident_lane_id);
        Tensor resident_state_ref = local_tile(
            resident_s_acc_T,
            make_shape(Int<16>{}, Int<16>{}),
            make_coord(0, resident_warp_id * kValueBlocksPerWarp));
        auto resident_c_ref = resident_thr_mma.partition_C(resident_state_ref);
        using ResidentStateFragment = decltype(make_fragment_like<BF16>(
            resident_thr_mma.make_fragment_C(resident_c_ref)));
        // The state accumulates in fp32. Rounding the state to bf16 after every
        // 16-token tile adds a fresh 0.2% relative error each time, and a
        // 16k-token chunk has a thousand tiles.
        using ResidentStateAcc = decltype(resident_thr_mma.make_fragment_C(resident_c_ref));
        constexpr int kResidentStateRowBlocks = D / 16;
        ResidentStateAcc resident_state[kValueBlocksPerWarp][kResidentStateRowBlocks];
        int32_t checkpoint_offset = 0;
        if constexpr (HasCheckpoint) {
            checkpoint_offset = checkpoint_offsets[seq_idx];
        }

        // Visits every element of this thread's state accumulators with its
        // (value row, key column) coordinate in the [VD, D] state tile.
        Tensor resident_coord = resident_thr_mma.partition_C(
            make_identity_tensor(make_shape(Int<16>{}, Int<16>{})));
        auto for_each_state_element = [&](auto&& visit) {
            #pragma unroll
            for (int m = 0; m < kResidentStateRowBlocks; ++m) {
                #pragma unroll
                for (int bi = 0; bi < kValueBlocksPerWarp; ++bi) {
                    #pragma unroll
                    for (int i = 0; i < size(resident_state[bi][m]); ++i) {
                        const int row = (resident_warp_id * kValueBlocksPerWarp + bi) * 16 +
                                        get<1>(resident_coord(i));
                        const int col = m * 16 + get<0>(resident_coord(i));
                        visit(resident_state[bi][m](i), row, col);
                    }
                }
            }
        };
        Tensor s_fp32 = make_tensor(
            make_smem_ptr(reinterpret_cast<float*>(shared_storage.state_fp32_buf)),
            typename Layouts::FP32StateSmemLayout{});

        if (StateFP32 && has_state_in) {
            for_each_state_element([&](float& state, int row, int col) {
                state = s_fp32(row, col);
            });
            cutlass::arch::fence_view_async_shared();
            cutlass::arch::NamedBarrier(kComputeThreads + kWarpSize, kStateInReadBarrier).arrive();
        } else {
        #pragma unroll
        for (int m = 0; m < kResidentStateRowBlocks; ++m) {
            #pragma unroll
            for (int bi = 0; bi < kValueBlocksPerWarp; ++bi) {
                Tensor state_block = local_tile(
                    resident_s_acc_T,
                    make_shape(Int<16>{}, Int<16>{}),
                    make_coord(m, resident_warp_id * kValueBlocksPerWarp + bi));
                ResidentStateFragment state_bf16;
                copy(
                    resident_load_c,
                    resident_thr_load_c.partition_S(state_block),
                    resident_thr_load_c.retile_D(state_bf16));
                cute::transform(state_bf16, resident_state[bi][m], ToF32{});
            }
        }
        }

        for (int t = 0; t < t_tiles; ++t) {
            load_pipeline.consumer_wait(load_read);
            int load_stage = load_read.index();
            int out_stage = out_write.index();

            Tensor v_tile = make_tensor(make_smem_ptr(shared_storage.input[load_stage].v.begin()), VOLayout{});
            Tensor beta_tile = make_tensor(make_smem_ptr(shared_storage.input[load_stage].beta.begin()), BetaSmemLayout{});
            int beta_smem_offset = (head_idx * T_total + int(bos) + t * CHUNK) & 7;
            Tensor out_tile = make_tensor(make_smem_ptr(shared_storage.output[out_stage].out.begin()), VOLayout{});

            Tensor k_decayed = make_tensor(make_smem_ptr(shared_storage.input[load_stage].k_decayed.begin()), MMALayout{});
            Tensor q_decayed = make_tensor(make_smem_ptr(shared_storage.input[load_stage].q_decayed.begin()), MMALayout{});
            Tensor g_total = make_tensor(make_smem_ptr(shared_storage.input[load_stage].g_total.begin()), GTotalLayout{});
            Tensor INV = make_tensor(make_smem_ptr(shared_storage.input[load_stage].INV.begin()), LMLayout{});
            Tensor Mqk = make_tensor(make_smem_ptr(shared_storage.input[load_stage].Mqk.begin()), LMLayout{});

            Tensor s_acc = make_tensor(make_smem_ptr(shared_storage.state_acc.begin()), StateSmemLayout{});
            Tensor s_acc_T = make_tensor(make_smem_ptr(shared_storage.state_acc.begin()), TransposedStateSmemLayout{});
            bool export_checkpoint = false;
            if constexpr (HasCheckpoint) {
                export_checkpoint = checkpoint_offset == (t + 1) * CHUNK;
            }
            // Only a bf16 state is exported through the bf16 state_acc tile.
            const bool spill_bf16_state =
                !StateFP32 && ((has_state_out && t + 1 == t_tiles) || export_checkpoint);

            // Fused MMA: v_sub, v_beta, U=INV@v, out=q@s, out+=Mqk@U, s_acc_update
            // Each warp handles VD / 4 value columns in 16-column blocks.
            // U stays in registers via SM75_U32x1_MOVM_T (no smem round-trip)
            {
            Tensor k_restored_t = make_tensor(make_smem_ptr(shared_storage.input[load_stage].k_restored.begin()), TransposedMMALayout{});

            auto mma = make_tiled_mma(
                MMA_Atom<SM80_16x8x16_F32BF16BF16F32_TN>{},
                Layout<Shape<_1,_1>>{},
                Tile<_16,_16,_16>{}
            );

            const int warp_id = compute_tid / 32;
            const int lane_id = compute_tid % 32;
            const int group_id = (lane_id / 4) % 8;

            ThrMMA thr_mma = mma.get_slice(lane_id);

            // A copy: K_INTER → LDSM_N (for k_decayed, q_decayed, INV, Mqk)
            auto smem_tiled_copy_A = make_tiled_copy_A(Copy_Atom<SM75_U32x4_LDSM_N, BF16>{}, mma);
            auto smem_thr_copy_A   = smem_tiled_copy_A.get_thread_slice(lane_id);

            // A copy: MN_INTER → LDSM_T (for k_restored_t in Phase 7)
            auto smem_tiled_copy_A_T = make_tiled_copy_A(Copy_Atom<SM75_U16x8_LDSM_T, BF16>{}, mma);
            auto smem_thr_copy_A_T   = smem_tiled_copy_A_T.get_thread_slice(lane_id);

            // C load/store
            auto smem_tiled_load_C  = make_tiled_copy_C(Copy_Atom<SM75_U32x4_LDSM_N, BF16>{}, mma);
            auto smem_thr_load_C    = smem_tiled_load_C.get_slice(lane_id);
            auto smem_tiled_store_C = make_tiled_copy_C(Copy_Atom<SM90_U32x4_STSM_N, BF16>{}, mma);
            auto smem_thr_store_C   = smem_tiled_store_C.get_slice(lane_id);

            // C load/store transposed (for Phase 6 state access via s_acc_T)
            auto smem_tiled_store_C_T = make_tiled_copy_C(Copy_Atom<SM90_U16x8_STSM_T, BF16>{}, mma);
            auto smem_thr_store_C_T   = smem_tiled_store_C_T.get_slice(lane_id);

            Tensor A_ref = local_tile(k_decayed, make_shape(Int<16>{}, Int<16>{}), make_coord(0, 0));
            Tensor B_ref = local_tile(s_acc, make_shape(Int<16>{}, Int<16>{}), make_coord(0, 0));
            Tensor C_ref = local_tile(v_tile, make_shape(Int<16>{}, Int<16>{}), make_coord(0, 0));

            Tensor tCrAi_k = make_fragment_like<BF16>(thr_mma.partition_fragment_A(A_ref));
            auto tCrAi_k_view = smem_thr_copy_A.retile_D(tCrAi_k);
            auto tCrA_k = thr_mma.partition_fragment_A(A_ref);

            Tensor tCrAi_q = make_fragment_like<BF16>(thr_mma.partition_fragment_A(A_ref));
            auto tCrAi_q_view = smem_thr_copy_A.retile_D(tCrAi_q);
            auto tCrA_q = thr_mma.partition_fragment_A(A_ref);

            auto tCrB = thr_mma.partition_fragment_B(B_ref);

            auto tCrC_ref = thr_mma.partition_C(C_ref);

            using AccFragT = decltype(thr_mma.make_fragment_C(tCrC_ref));
            using SFragT = decltype(make_fragment_like<BF16>(thr_mma.make_fragment_C(tCrC_ref)));
            using AFragT = decltype(thr_mma.partition_fragment_A(A_ref));
            using BFragT_u = decltype(thr_mma.partition_fragment_B(B_ref));

            AccFragT u_acc[kValueBlocksPerWarp], out_acc[kValueBlocksPerWarp];
            #pragma unroll
            for (int i = 0; i < kValueBlocksPerWarp; ++i) { u_acc[i] = thr_mma.make_fragment_C(tCrC_ref); clear(u_acc[i]); }
            #pragma unroll
            for (int i = 0; i < kValueBlocksPerWarp; ++i) { out_acc[i] = thr_mma.make_fragment_C(tCrC_ref); clear(out_acc[i]); }

            // ======== Phase 1: Dual GEMM k@s and q@s ========
            constexpr int K_BLOCKS = decltype(cute::size<1>(k_decayed))::value / 16;

            {
            copy(smem_tiled_copy_A, smem_thr_copy_A.partition_S(
                local_tile(k_decayed, make_shape(Int<16>{}, Int<16>{}), make_coord(0, 0))), tCrAi_k_view);
            copy(smem_tiled_copy_A, smem_thr_copy_A.partition_S(
                local_tile(q_decayed, make_shape(Int<16>{}, Int<16>{}), make_coord(0, 0))), tCrAi_q_view);

            #pragma unroll
            for (int k = 0; k < K_BLOCKS; ++k) {
                cute::transform(tCrAi_k, tCrA_k, cute::identity{});
                cute::transform(tCrAi_q, tCrA_q, cute::identity{});
                movm_transpose_c_to_b_16x16(
                    narrow_state<ResidentStateFragment>(resident_state[0][k]), tCrB);
                gemm(thr_mma, tCrA_k(_,_,Int<0>{}), tCrB(_,_,Int<0>{}), u_acc[0]);
                gemm(thr_mma, tCrA_q(_,_,Int<0>{}), tCrB(_,_,Int<0>{}), out_acc[0]);

                if constexpr (kValueBlocksPerWarp == 2) {
                    movm_transpose_c_to_b_16x16(
                        narrow_state<ResidentStateFragment>(resident_state[1][k]), tCrB);
                }

                if (k + 1 < K_BLOCKS) {
                    copy(smem_tiled_copy_A, smem_thr_copy_A.partition_S(
                        local_tile(k_decayed, make_shape(Int<16>{}, Int<16>{}), make_coord(0, k + 1))), tCrAi_k_view);
                    copy(smem_tiled_copy_A, smem_thr_copy_A.partition_S(
                        local_tile(q_decayed, make_shape(Int<16>{}, Int<16>{}), make_coord(0, k + 1))), tCrAi_q_view);
                }

                if constexpr (kValueBlocksPerWarp == 2) {
                    gemm(thr_mma, tCrA_k(_,_,Int<0>{}), tCrB(_,_,Int<0>{}), u_acc[1]);
                    gemm(thr_mma, tCrA_q(_,_,Int<0>{}), tCrB(_,_,Int<0>{}), out_acc[1]);
                }
            }
            }

            // ======== Phase 2: Cast out (keep in regs), load v/INV/beta ========
            SFragT out_bf16[kValueBlocksPerWarp];
            #pragma unroll
            for (int i = 0; i < kValueBlocksPerWarp; ++i)
                cute::transform(out_acc[i], out_bf16[i], [] __device__ (float x) { return BF16(x); });

            SFragT v_bf16[kValueBlocksPerWarp];
            #pragma unroll
            for (int i = 0; i < kValueBlocksPerWarp; ++i) {
                Tensor v_block = local_tile(v_tile, make_shape(Int<16>{}, Int<16>{}), make_coord(0, warp_id * kValueBlocksPerWarp + i));
                copy(smem_tiled_load_C, smem_thr_load_C.partition_S(v_block), smem_thr_load_C.retile_D(v_bf16[i]));
            }

            copy(smem_tiled_copy_A, smem_thr_copy_A.partition_S(INV), tCrAi_k_view);
            cute::transform(tCrAi_k, tCrA_k, cute::identity{});

            BF16 beta0 = BF16(sigmoid_tanh_approx_f32(float(beta_tile(beta_smem_offset + group_id))));
            BF16 beta1 = BF16(sigmoid_tanh_approx_f32(float(beta_tile(beta_smem_offset + group_id + 8))));
            // Rows past the sequence end hold another sequence's beta and v.
            // Zero them by select: 0 * NaN is NaN.
            const int tail_len = min(CHUNK, seq_len - t * CHUNK);
            const bool row0_valid = group_id < tail_len;
            const bool row1_valid = group_id + 8 < tail_len;

            // ======== Phase 3: u = (v - u) * beta; u = INV @ u (per block) ========
            SFragT u_bf16[kValueBlocksPerWarp];
            uint32_t u_b_regs[4];
            __nv_bfloat162 beta0_b2 = __bfloat162bfloat162(*reinterpret_cast<__nv_bfloat16 const*>(&beta0));
            __nv_bfloat162 beta1_b2 = __bfloat162bfloat162(*reinterpret_cast<__nv_bfloat16 const*>(&beta1));

            #pragma unroll
            for (int i = 0; i < kValueBlocksPerWarp; ++i) {
                cute::transform(u_acc[i], u_bf16[i], [] __device__ (float x) { return BF16(x); });

                #pragma unroll
                for (int d = 0; d < 2; ++d) {
                    auto c0 = make_coord(make_coord(0, 0), 0, d);
                    auto c1 = make_coord(make_coord(0, 1), 0, d);
                    auto* u0 = reinterpret_cast<__nv_bfloat162*>(&u_bf16[i](c0));
                    auto* u1 = reinterpret_cast<__nv_bfloat162*>(&u_bf16[i](c1));
                    auto const* v0 = reinterpret_cast<__nv_bfloat162 const*>(&v_bf16[i](c0));
                    auto const* v1 = reinterpret_cast<__nv_bfloat162 const*>(&v_bf16[i](c1));
                    __nv_bfloat162 r0 = __hmul2(__hsub2(*v0, *u0), beta0_b2);
                    __nv_bfloat162 r1 = __hmul2(__hsub2(*v1, *u1), beta1_b2);
                    *reinterpret_cast<uint32_t*>(u0) = row0_valid ? *reinterpret_cast<uint32_t*>(&r0) : 0u;
                    *reinterpret_cast<uint32_t*>(u1) = row1_valid ? *reinterpret_cast<uint32_t*>(&r1) : 0u;
                }

                uint32_t* u_c = reinterpret_cast<uint32_t*>(&u_bf16[i](0));
                SM75_U32x1_MOVM_T::copy(u_c[0], u_b_regs[0]);
                SM75_U32x1_MOVM_T::copy(u_c[1], u_b_regs[1]);
                SM75_U32x1_MOVM_T::copy(u_c[2], u_b_regs[2]);
                SM75_U32x1_MOVM_T::copy(u_c[3], u_b_regs[3]);

                auto tCrB_u_tmp = thr_mma.partition_fragment_B(B_ref);
                uint32_t* b_dst = reinterpret_cast<uint32_t*>(&tCrB_u_tmp(0));
                b_dst[0] = u_b_regs[0]; b_dst[1] = u_b_regs[1];
                b_dst[2] = u_b_regs[2]; b_dst[3] = u_b_regs[3];

                clear(u_acc[i]);
                gemm(thr_mma, tCrA_k(_,_,Int<0>{}), tCrB_u_tmp(_,_,Int<0>{}), u_acc[i]);

                cute::transform(u_acc[i], u_bf16[i], [] __device__ (float x) { return BF16(x); });
            }

            // ======== Phase 4: Load Mqk, MOVM_T → tCrB_u_arr, Mqk@U + add out ========
            copy(smem_tiled_copy_A, smem_thr_copy_A.partition_S(Mqk), tCrAi_k_view);
            cute::transform(tCrAi_k, tCrA_k, cute::identity{});

            BFragT_u tCrB_u_arr[kValueBlocksPerWarp];

            #pragma unroll
            for (int i = 0; i < kValueBlocksPerWarp; ++i) {
                uint32_t* u_c = reinterpret_cast<uint32_t*>(&u_bf16[i](0));
                SM75_U32x1_MOVM_T::copy(u_c[0], u_b_regs[0]);
                SM75_U32x1_MOVM_T::copy(u_c[1], u_b_regs[1]);
                SM75_U32x1_MOVM_T::copy(u_c[2], u_b_regs[2]);
                SM75_U32x1_MOVM_T::copy(u_c[3], u_b_regs[3]);

                tCrB_u_arr[i] = thr_mma.partition_fragment_B(B_ref);
                uint32_t* b_dst = reinterpret_cast<uint32_t*>(&tCrB_u_arr[i](0));
                b_dst[0] = u_b_regs[0]; b_dst[1] = u_b_regs[1];
                b_dst[2] = u_b_regs[2]; b_dst[3] = u_b_regs[3];

                clear(out_acc[i]);
                gemm(thr_mma, tCrA_k(_,_,Int<0>{}), tCrB_u_arr[i](_,_,Int<0>{}), out_acc[i]);

                SFragT gemm_bf16;
                cute::transform(out_acc[i], gemm_bf16, [] __device__ (float x) { return BF16(x); });
                cute::transform(out_bf16[i], gemm_bf16, out_bf16[i], [] __device__ (BF16 c, BF16 a) { return c + a; });
            }

            // Late output-acquire (cycle trim): first out-stage write is in
            // phase 5, so ownership is needed only now; the wait typically
            // finds the stage already released.
            store_pipeline.producer_acquire(out_write);
            // ======== Phase 5: Store final out ========
            #pragma unroll
            for (int i = 0; i < kValueBlocksPerWarp; ++i) {
                Tensor out_block = local_tile(out_tile, make_shape(Int<16>{}, Int<16>{}), make_coord(0, warp_id * kValueBlocksPerWarp + i));
                copy(smem_tiled_store_C, smem_thr_store_C.retile_S(out_bf16[i]), smem_thr_store_C.partition_D(out_block));
            }

            // ======== Phase 6: s_acc update ========
            // s_acc[D, VD] = s_acc * g_total +
            //                 k_restored_t[D, 16] @ U[16, VD]
            // Each warp updates its VD/4 value columns.
            // U is already in tCrB_u_arr[0..1] as B operands (from Phase 4 MOVM_T)
            constexpr int PREFETCH = 1;
            constexpr int S_M_BLOCKS = decltype(cute::size<0>(k_restored_t))::value / 16;

            Tensor tCrAi_kr = make_fragment_like<BF16>(thr_mma.partition_fragment_A(A_ref));
            auto tCrAi_kr_view = smem_thr_copy_A_T.retile_D(tCrAi_kr);

            AFragT ring_A_kr[PREFETCH];
            float ring_g0[PREFETCH], ring_g1[PREFETCH];

            #pragma unroll
            for (int i = 0; i < PREFETCH; ++i) {
                Tensor kr_block = local_tile(k_restored_t, make_shape(Int<16>{}, Int<16>{}), make_coord(i, 0));
                copy(smem_tiled_copy_A_T, smem_thr_copy_A_T.partition_S(kr_block), tCrAi_kr_view);
                cute::transform(tCrAi_kr, ring_A_kr[i], cute::identity{});

                ring_g0[i] = g_total(i * 16 + group_id);
                ring_g1[i] = g_total(i * 16 + group_id + 8);
            }

            #pragma unroll
            for (int m = 0; m < S_M_BLOCKS; ++m) {
                const int slot = m % PREFETCH;

                float g0 = ring_g0[slot];
                float g1 = ring_g1[slot];

                #pragma unroll
                for (int bi = 0; bi < kValueBlocksPerWarp; ++bi) {
                    clear(u_acc[bi]);
                    gemm(thr_mma, ring_A_kr[slot](_,_,Int<0>{}), tCrB_u_arr[bi](_,_,Int<0>{}), u_acc[bi]);
                }

                if (m + PREFETCH < S_M_BLOCKS) {
                    Tensor kr_next = local_tile(k_restored_t, make_shape(Int<16>{}, Int<16>{}), make_coord(m + PREFETCH, 0));
                    copy(smem_tiled_copy_A_T, smem_thr_copy_A_T.partition_S(kr_next), tCrAi_kr_view);
                    cute::transform(tCrAi_kr, ring_A_kr[slot], cute::identity{});

                    ring_g0[slot] = g_total((m + PREFETCH) * 16 + group_id);
                    ring_g1[slot] = g_total((m + PREFETCH) * 16 + group_id + 8);
                }

                #pragma unroll
                for (int bi = 0; bi < kValueBlocksPerWarp; ++bi) {
                    auto& state_fragment = resident_state[bi][m];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
                    const float2 g0_v2 = make_float2(g0, g0);
                    const float2 g1_v2 = make_float2(g1, g1);
                    #pragma unroll
                    for (int d = 0; d < 2; ++d) {
                        auto c0 = make_coord(make_coord(0, 0), 0, d);
                        auto c1 = make_coord(make_coord(0, 1), 0, d);
                        auto* s0 = reinterpret_cast<float2*>(&state_fragment(c0));
                        auto* s1 = reinterpret_cast<float2*>(&state_fragment(c1));
                        auto const* u0 = reinterpret_cast<float2 const*>(&u_acc[bi](c0));
                        auto const* u1 = reinterpret_cast<float2 const*>(&u_acc[bi](c1));
                        *s0 = __ffma2_rn(*s0, g0_v2, *u0);
                        *s1 = __ffma2_rn(*s1, g1_v2, *u1);
                    }
#else
                    #pragma unroll
                    for (int a = 0; a < 2; ++a) {
                        #pragma unroll
                        for (int d = 0; d < 2; ++d) {
                            auto c0 = make_coord(make_coord(a, 0), 0, d);
                            auto c1 = make_coord(make_coord(a, 1), 0, d);
                            state_fragment(c0) = fmaf(state_fragment(c0), g0, u_acc[bi](c0));
                            state_fragment(c1) = fmaf(state_fragment(c1), g1, u_acc[bi](c1));
                        }
                    }
#endif

                    // The store warp observes the last output-stage commit only
                    // after these writes and the following shared-memory fence.
                    if constexpr (!kSpillAfterUpdate) {
                        if (spill_bf16_state) {
                            Tensor s_block = local_tile(
                                s_acc_T,
                                make_shape(Int<16>{}, Int<16>{}),
                                make_coord(m, warp_id * kValueBlocksPerWarp + bi));
                            auto state_bf16 = narrow_state<ResidentStateFragment>(state_fragment);
                            copy(smem_tiled_store_C_T, smem_thr_store_C_T.retile_S(state_bf16), smem_thr_store_C_T.partition_D(s_block));
                        }
                    }
                }
            }
            if (kSpillAfterUpdate && spill_bf16_state) {
                #pragma unroll
                for (int m = 0; m < S_M_BLOCKS; ++m) {
                    #pragma unroll
                    for (int bi = 0; bi < kValueBlocksPerWarp; ++bi) {
                        Tensor s_block = local_tile(
                            s_acc_T,
                            make_shape(Int<16>{}, Int<16>{}),
                            make_coord(m, warp_id * kValueBlocksPerWarp + bi));
                        auto state_bf16 = narrow_state<ResidentStateFragment>(resident_state[bi][m]);
                        copy(smem_tiled_store_C_T, smem_thr_store_C_T.retile_S(state_bf16), smem_thr_store_C_T.partition_D(s_block));
                    }
                }
            }
            }
            if constexpr (HasCheckpoint && StateFP32) {
                if (export_checkpoint) {
                    float* checkpoint_tile = checkpoint_state_ptr +
                        (int64_t(seq_idx * H + head_idx) * D + v_idx * VD) * D;
                    for_each_state_element([&](float state, int row, int col) {
                        checkpoint_tile[row * D + col] = state;
                    });
                }
            } else if constexpr (HasCheckpoint) {
                if (export_checkpoint) {
                    cutlass::arch::NamedBarrier checkpoint_barrier(kComputeThreads, 0);
                    checkpoint_barrier.arrive_and_wait();
                    const int64_t checkpoint_base =
                        (int64_t(seq_idx * H + head_idx) * D +
                         v_idx * VD) * D;
                    for (int state_idx = compute_tid; state_idx < VD * D;
                         state_idx += kComputeThreads) {
                        const int row = state_idx / D;
                        const int col = state_idx % D;
                        checkpoint_state_ptr[checkpoint_base + state_idx] =
                            StateT(s_acc(row, col));
                    }
                    checkpoint_barrier.arrive_and_wait();
                }
            }
            // The collective commit releases this input stage and publishes
            // both the output tile and an optional final-state spill.
            cutlass::arch::fence_view_async_shared();
            store_pipeline.producer_commit(out_write);
            load_pipeline.consumer_release(load_read);
            ++load_read;
            ++out_write;
        }

        if (StateFP32 && has_state_out) {
            // Wait until the store warp has drained the output stages that
            // state_fp32_buf aliases, then hand it the fp32 final state.
            cutlass::arch::NamedBarrier(kComputeThreads + kWarpSize, kStateOutFreeBarrier)
                .arrive_and_wait();
            for_each_state_element([&](float state, int row, int col) {
                s_fp32(row, col) = state;
            });
            cutlass::arch::fence_view_async_shared();
            cutlass::arch::NamedBarrier(kComputeThreads + kWarpSize, kStateOutReadyBarrier).arrive();
        }
    }

    if (warp_role == WarpRole::STORE) {
        const int store_lane = threadIdx.x & 31;
        Tensor g_out = tma_store_out.get_tma_tensor(make_shape(H, T_total, D));
        auto cta_tma_store = tma_store_out.get_slice(Int<0>{});
        StorePipelineState out_read;
        for (int t = 0; t < t_tiles; ++t) {
            if (lane_predicate) {
                store_pipeline.consumer_wait(out_read);
            }
            __syncwarp();
            int stage = out_read.index();
            int actual_len = min(CHUNK, seq_len - t * CHUNK);

            BF16* out_stage_ptr = shared_storage.output[stage].out.begin();

            if (actual_len < CHUNK) {
                // Warp-parallel store for tail tile to avoid overwriting next sequence.
                Tensor s_out = make_tensor(make_smem_ptr(out_stage_ptr), VOLayout{});
                #pragma unroll 1
                for (int row = 0; row < actual_len; ++row) {
                    int64_t global_base = (bos + t * CHUNK + row) * H * D + head_idx * D + v_idx * VD;
                    #pragma unroll 1
                    for (int col = store_lane; col < VD; col += kWarpSize) {
                        out_raw_ptr[global_base + col] = s_out(row, col);
                    }
                }
                __syncwarp();
            } else if (lane_predicate) {
                // TMA store for full tiles
                auto out_off = g_out.layout()(head_idx, int(bos) + t * CHUNK, v_idx * VD);
                Tensor g_out_tile = make_tensor(g_out.data() + out_off,
                    make_layout(make_shape(Int<1>{}, Int<CHUNK>{}, Int<VD>{}), stride(g_out.layout())));
                Tensor s_out_tile = make_tensor(make_smem_ptr(out_stage_ptr), TMAVOLayout{});
                cute::copy(
                    tma_store_out,
                    cta_tma_store.partition_S(s_out_tile),
                    cta_tma_store.partition_D(g_out_tile)
                );
                tma_store_arrive();
                tma_store_wait<0>();
            }

            if (lane_predicate) {
                store_pipeline.consumer_release(out_read);
            }
            ++out_read;
        }

        if (has_state_out && !StateFP32) {
            if (lane_predicate) {
                // BF16 state: TMA store directly from state_acc
                Tensor g_final = tma_store_final_state.get_tma_tensor(make_shape(N * H, D, D));
                auto state_off = g_final.layout()(seq_idx * H + head_idx, v_idx * VD, 0);
                Tensor g_final_tile = make_tensor(g_final.data() + state_off,
                    make_layout(make_shape(Int<1>{}, Int<VD>{}, Int<D>{}), stride(g_final.layout())));
                Tensor s_state = make_tensor(make_smem_ptr(shared_storage.state_acc.begin()), TMAStateSmemLayout{});

                auto cta_tma_store_state = tma_store_final_state.get_slice(Int<0>{});
                cute::copy(
                    tma_store_final_state,
                    cta_tma_store_state.partition_S(s_state),
                    cta_tma_store_state.partition_D(g_final_tile)
                );
                tma_store_arrive();
                tma_store_wait<0>();
            }
        }

        if (has_state_out && StateFP32) {
            using TMAFP32StateSmemLayout = typename Layouts::TMAFP32StateSmemLayout;

            cutlass::arch::NamedBarrier(kComputeThreads + kWarpSize, kStateOutFreeBarrier).arrive();
            cutlass::arch::NamedBarrier(kComputeThreads + kWarpSize, kStateOutReadyBarrier)
                .arrive_and_wait();
            if (lane_predicate) {
                Tensor g_final = tma_store_final_state.get_tma_tensor(make_shape(N * H, D, D));
                auto state_off = g_final.layout()(seq_idx * H + head_idx, v_idx * VD, 0);
                Tensor g_final_tile = make_tensor(g_final.data() + state_off,
                    make_layout(make_shape(Int<1>{}, Int<VD>{}, Int<D>{}), stride(g_final.layout())));
                Tensor s_fp32_tma = make_tensor(
                    make_smem_ptr(reinterpret_cast<float*>(shared_storage.state_fp32_buf)),
                    TMAFP32StateSmemLayout{});

                auto cta_tma_store_state = tma_store_final_state.get_slice(Int<0>{});
                cute::copy(
                    tma_store_final_state,
                    cta_tma_store_state.partition_S(s_fp32_tma),
                    cta_tma_store_state.partition_D(g_final_tile)
                );
                tma_store_arrive();
                tma_store_wait<0>();
            }
        }
    }
}
