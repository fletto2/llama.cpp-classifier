#pragma once

// fork: MMVQ configurations of the fork-only types (PTQ1_0, IQ3_K, IQ3_KS and the trellis types TQ2_T, TQK6, TQK7,
// TQP5, TQP6, TQP7). They reproduce the block shapes these types had before upstream moved MMVQ to per-architecture
// config tables (8899c4972): the generic branches of the old calc_nwarps / calc_rows_per_block, i.e. per old parameter
// table, with nthreads = nwarps * physical warp size and I = rows per block:
//   GENERIC (P100 cc 6.0, Kepler/Maxwell, Ampere+, Blackwell; GB10 and Orin take the same for these types)
//             J = 1: 4 warps, 1 row; small K: 4 warps, 4 rows. J = 2..4: 4 warps, 2 rows. J = 5..8: 2 warps, 2 rows.
//   PASCAL_DP4A (cc 6.1 / 6.2)  J = 1: 2 warps, 1 row; small K: 2 warps, 2 rows. J > 1 as GENERIC.
//   TURING (Volta, Turing)       as GENERIC.
//   GCN / CDNA (warp 64)         J = 1: 2 warps, 1 row; small K: 2 warps, 2 rows. J = 2..4: 2 warps, 2 rows. J = 5..8: 1 warp, 2 rows.
//   RDNA1                        J = 1: 1 warp, 1 row. J = 2..4: 4 warps, 2 rows. J = 5..8: 2 warps, 2 rows.
//   RDNA2                        1 warp; J = 1: 1 row, J > 1: 2 rows.
//   RDNA3 / RDNA3.5 / RDNA4      1 warp, 1 row.
// No small-K on RDNA (the old code turned it off there) and no large-K config (the old halve_iters only covered upstream types).
// The MoE kernel (J > 1 with ids) reads only vdr, and every J up to MMVQ_MAX_BATCH_SIZE stays on MMVQ, as before.

enum ggml_cuda_mmvq_fork_arch {
    GGML_CUDA_MMVQ_FORK_GENERIC,
    GGML_CUDA_MMVQ_FORK_PASCAL_DP4A,
    GGML_CUDA_MMVQ_FORK_TURING,
    GGML_CUDA_MMVQ_FORK_GCN,
    GGML_CUDA_MMVQ_FORK_RDNA1,
    GGML_CUDA_MMVQ_FORK_RDNA2,
    GGML_CUDA_MMVQ_FORK_RDNA3_4,
};

static constexpr __host__ __device__ bool ggml_cuda_mmvq_is_fork_type(const ggml_type type) {
    switch (type) {
        case GGML_TYPE_PTQ1_0:
        case GGML_TYPE_IQ3_K:
        case GGML_TYPE_IQ3_KS:
        case GGML_TYPE_TQ2_T:
        case GGML_TYPE_TQK6:
        case GGML_TYPE_TQK7:
        case GGML_TYPE_TQP5:
        case GGML_TYPE_TQP6:
        case GGML_TYPE_TQP7:
            return true;
        default:
            return false;
    }
}

static constexpr __host__ __device__ int ggml_cuda_mmvq_fork_vdr(const ggml_type type) {
    switch (type) {
        case GGML_TYPE_PTQ1_0: return VDR_PTQ1_0_Q8_1_MMVQ;
        case GGML_TYPE_IQ3_K:  return VDR_IQ3_K_Q8_1_MMVQ;
        case GGML_TYPE_IQ3_KS: return VDR_IQ3_KS_Q8_1_MMVQ;
        default:               return VDR_TQ_Q8_1_MMVQ; // the trellis types
    }
}

static constexpr __host__ __device__ ggml_cuda_mmvq_config ggml_cuda_mmvq_get_config_fork(
        const ggml_type type, const int J, const ggml_cuda_mmvq_k_mode k_mode, const ggml_cuda_mmvq_fork_arch arch) {
    if (J < 1 || J > MMVQ_MAX_BATCH_SIZE || k_mode == GGML_CUDA_MMVQ_K_LARGE || (k_mode == GGML_CUDA_MMVQ_K_SMALL && J != 1)) {
        return ggml_cuda_mmvq_config();
    }
    const int  vdr   = ggml_cuda_mmvq_fork_vdr(type);
    const bool small = k_mode == GGML_CUDA_MMVQ_K_SMALL;

    int warp   = 32;
    int nwarps = 1;
    int rows   = 1;
    switch (arch) {
        case GGML_CUDA_MMVQ_FORK_GENERIC:
        case GGML_CUDA_MMVQ_FORK_TURING:
            nwarps = J <= 4 ? 4 : 2;
            rows   = J == 1 ? (small ? nwarps : 1) : 2;
            break;
        case GGML_CUDA_MMVQ_FORK_PASCAL_DP4A:
            nwarps = J == 1 ? 2 : (J <= 4 ? 4 : 2);
            rows   = J == 1 ? (small ? nwarps : 1) : 2;
            break;
        case GGML_CUDA_MMVQ_FORK_GCN:
            warp   = 64;
            nwarps = J <= 4 ? 2 : 1;
            rows   = J == 1 ? (small ? nwarps : 1) : 2;
            break;
        case GGML_CUDA_MMVQ_FORK_RDNA1:
            if (small) {
                return ggml_cuda_mmvq_config();
            }
            nwarps = J == 1 ? 1 : (J <= 4 ? 4 : 2);
            rows   = J == 1 ? 1 : 2;
            break;
        case GGML_CUDA_MMVQ_FORK_RDNA2:
            if (small) {
                return ggml_cuda_mmvq_config();
            }
            nwarps = 1;
            rows   = J == 1 ? 1 : 2;
            break;
        case GGML_CUDA_MMVQ_FORK_RDNA3_4:
            if (small) {
                return ggml_cuda_mmvq_config();
            }
            nwarps = 1;
            rows   = 1;
            break;
    }
    return ggml_cuda_mmvq_config(type, nwarps*warp, 1, rows, J, vdr, 0, k_mode);
}

static constexpr __host__ ggml_cuda_mmvq_fork_arch ggml_cuda_mmvq_get_fork_arch(const int cc) {
#ifdef GGML_USE_HIP
    if (GGML_CUDA_CC_IS_AMD(cc)) {
        if (GGML_CUDA_CC_IS_RDNA4(cc) || GGML_CUDA_CC_IS_RDNA3_0(cc) || GGML_CUDA_CC_IS_RDNA3_5(cc) || GGML_CUDA_CC_IS_RDNA4_M(cc)) {
            return GGML_CUDA_MMVQ_FORK_RDNA3_4;
        }
        if (GGML_CUDA_CC_IS_RDNA2(cc)) {
            return GGML_CUDA_MMVQ_FORK_RDNA2;
        }
        if (GGML_CUDA_CC_IS_RDNA1(cc)) {
            return GGML_CUDA_MMVQ_FORK_RDNA1;
        }
        if (GGML_CUDA_CC_IS_GCN(cc) || GGML_CUDA_CC_IS_CDNA(cc)) {
            return GGML_CUDA_MMVQ_FORK_GCN;
        }
        return GGML_CUDA_MMVQ_FORK_GENERIC;
    }
#endif // GGML_USE_HIP
    if (GGML_CUDA_CC_IS_NVIDIA(cc)) {
        const int arch = ggml_cuda_highest_compiled_arch(cc);
        if (arch >= GGML_CUDA_CC_VOLTA && arch < GGML_CUDA_CC_AMPERE) {
            return GGML_CUDA_MMVQ_FORK_TURING;
        }
        if (arch >= GGML_CUDA_CC_DP4A && arch < GGML_CUDA_CC_VOLTA) {
            return GGML_CUDA_MMVQ_FORK_PASCAL_DP4A;
        }
    }
    return GGML_CUDA_MMVQ_FORK_GENERIC;
}

static constexpr __device__ ggml_cuda_mmvq_fork_arch ggml_cuda_mmvq_get_fork_arch() {
#if defined(RDNA4) || defined(RDNA3_0) || defined(RDNA3_5) || defined(RDNA4_M)
    return GGML_CUDA_MMVQ_FORK_RDNA3_4;
#elif defined(RDNA2)
    return GGML_CUDA_MMVQ_FORK_RDNA2;
#elif defined(RDNA1)
    return GGML_CUDA_MMVQ_FORK_RDNA1;
#elif defined(GCN) || defined(CDNA)
    return GGML_CUDA_MMVQ_FORK_GCN;
#elif !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA && __CUDA_ARCH__ < GGML_CUDA_CC_AMPERE
    return GGML_CUDA_MMVQ_FORK_TURING;
#elif !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_DP4A && __CUDA_ARCH__ < GGML_CUDA_CC_VOLTA
    return GGML_CUDA_MMVQ_FORK_PASCAL_DP4A;
#else
    return GGML_CUDA_MMVQ_FORK_GENERIC;
#endif
}

// vdr must split the block's ints evenly over a warp (the kernels' blocks_per_iter); checked for the narrowest block (one 32-wide warp)
#define GGML_CUDA_MMVQ_FORK_CHECK(type_) \
    static_assert(ggml_cuda_type_traits<(type_)>::qi % ggml_cuda_mmvq_fork_vdr(type_) == 0 && \
                  (ggml_cuda_mmvq_fork_vdr(type_) * 32) % ggml_cuda_type_traits<(type_)>::qi == 0, "bad fork vdr")
GGML_CUDA_MMVQ_FORK_CHECK(GGML_TYPE_PTQ1_0);
GGML_CUDA_MMVQ_FORK_CHECK(GGML_TYPE_IQ3_K);
GGML_CUDA_MMVQ_FORK_CHECK(GGML_TYPE_IQ3_KS);
GGML_CUDA_MMVQ_FORK_CHECK(GGML_TYPE_TQ2_T);
GGML_CUDA_MMVQ_FORK_CHECK(GGML_TYPE_TQK6);
GGML_CUDA_MMVQ_FORK_CHECK(GGML_TYPE_TQK7);
GGML_CUDA_MMVQ_FORK_CHECK(GGML_TYPE_TQP5);
GGML_CUDA_MMVQ_FORK_CHECK(GGML_TYPE_TQP6);
GGML_CUDA_MMVQ_FORK_CHECK(GGML_TYPE_TQP7);
#undef GGML_CUDA_MMVQ_FORK_CHECK
