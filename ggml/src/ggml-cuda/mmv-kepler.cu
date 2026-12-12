#include "mmv-kepler.cuh"

#include <cstdlib>

// Small integer -> float. Plain I2F for the Q8_0 / Q4_0 / Q4_K / Q6_K kernels; the Q3_K kernel, whose inner loop has
// the most integer work per FMA, uses the 2^23 mantissa trick (put u < 2^23 in the mantissa of 2^23, subtract 2^23: one
// LOP + one FADD, bit-identical to (float) u). Same-source A/B on a K80 die (research/raw/k80_i2f_ab_20261130.txt):
// the trick costs Q4_K_M / Q8_0 generation 3-5% and gains 5% on Q3_K_S. GGML_CUDA_KEPLER_I2F: plain I2F everywhere.
static __device__ __forceinline__ float kepler_u2f(const uint32_t u) {
    return (float) u;
}
static __device__ __forceinline__ float kepler_s82f(const uint32_t v) {
    return (float) (int8_t) v;
}
static __device__ __forceinline__ float kepler_u2f_bits(const uint32_t u) {
#ifdef GGML_CUDA_KEPLER_I2F
    return (float) u;
#else
    return __int_as_float(0x4B000000 | u) - 8388608.0f;
#endif
}

// block_q8_0 is 34 bytes (fp16 scale + 32 int8), so its quants are only 2-byte aligned. Block b of a row starts at byte
// 34*b: 4-byte aligned for even b, 2 past it for odd b. Read the block as 9 aligned 32-bit words and realign with
// __byte_perm. Rows must start 4-byte aligned: ne00 % 64 == 0 (an even number of blocks per row).
template <int R>
static __global__ void __launch_bounds__(256) mul_mat_vec_q8_0_kepler(
        const char * __restrict__ vx, const float * __restrict__ x, float * __restrict__ y,
        const int nrows, const int nblocks, const int64_t row_stride) {
    const int warp = threadIdx.x / WARP_SIZE;
    const int lane = threadIdx.x % WARP_SIZE;
    const int row0 = (blockIdx.x * (blockDim.x / WARP_SIZE) + warp) * R;
    if (row0 >= nrows) {
        return;
    }

    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        acc[r] = 0.0f;
    }

    for (int b = lane; b < nblocks; b += WARP_SIZE) {
        const float4 * xb = reinterpret_cast<const float4 *>(x + b * QK8_0);
        float4 xv[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            xv[j] = __ldg(xb + j);
        }
        const int64_t off = (int64_t) b * sizeof(block_q8_0);
        const bool    odd = off & 3;
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int row = row0 + r;
            if (row >= nrows) {
                break;
            }
            const uint32_t * p = reinterpret_cast<const uint32_t *>(vx + row * row_stride + (off & ~(int64_t) 3));
            uint32_t u[9];
#pragma unroll
            for (int i = 0; i < 9; ++i) {
                u[i] = __ldg(p + i);
            }
            const float d = __half2float(__ushort_as_half((unsigned short) (odd ? (u[0] >> 16) : (u[0] & 0xFFFF))));
            float s = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint32_t v = odd ? u[j + 1] : __byte_perm(u[j], u[j + 1], 0x5432);
                s = fmaf(kepler_s82f(v      ), xv[j].x, s);
                s = fmaf(kepler_s82f(v >>  8), xv[j].y, s);
                s = fmaf(kepler_s82f(v >> 16), xv[j].z, s);
                s = fmaf(kepler_s82f(v >> 24), xv[j].w, s);
            }
            acc[r] = fmaf(d, s, acc[r]);
        }
    }

#pragma unroll
    for (int r = 0; r < R; ++r) {
        const float v = warp_reduce_sum(acc[r]);
        if (lane == 0 && row0 + r < nrows) {
            y[row0 + r] = v;
        }
    }
}

// block_q4_0 is 18 bytes (fp16 scale + 16 bytes of nibble pairs): byte j holds element j (low nibble) and j + 16
// (high nibble), value (nibble - 8) * d. Block b starts at 18*b: 4-byte aligned for even b, 2 past it for odd b.
// 5 aligned words cover it. Rows start 4-byte aligned when ne00 % 64 == 0.
template <int R>
static __global__ void __launch_bounds__(256) mul_mat_vec_q4_0_kepler(
        const char * __restrict__ vx, const float * __restrict__ x, float * __restrict__ y,
        const int nrows, const int nblocks, const int64_t row_stride) {
    const int warp = threadIdx.x / WARP_SIZE;
    const int lane = threadIdx.x % WARP_SIZE;
    const int row0 = (blockIdx.x * (blockDim.x / WARP_SIZE) + warp) * R;
    if (row0 >= nrows) {
        return;
    }

    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        acc[r] = 0.0f;
    }

    for (int b = lane; b < nblocks; b += WARP_SIZE) {
        const float4 * xb = reinterpret_cast<const float4 *>(x + b * QK4_0);
        float4 xv[8];                                   // xv[0..3]: elements 0..15, xv[4..7]: 16..31
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            xv[j] = __ldg(xb + j);
        }
        // sum of x over the block, for the -8 offset: sum((n - 8) x) = sum(n x) - 8 sum(x)
        float xs = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            xs += (xv[j].x + xv[j].y) + (xv[j].z + xv[j].w);
        }
        const int64_t off = (int64_t) b * sizeof(block_q4_0);
        const bool    odd = off & 3;
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int row = row0 + r;
            if (row >= nrows) {
                break;
            }
            const uint32_t * p = reinterpret_cast<const uint32_t *>(vx + row * row_stride + (off & ~(int64_t) 3));
            uint32_t u[5];
#pragma unroll
            for (int i = 0; i < 5; ++i) {
                u[i] = __ldg(p + i);
            }
            const float d = __half2float(__ushort_as_half((unsigned short) (odd ? (u[0] >> 16) : (u[0] & 0xFFFF))));
            float s = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {               // quant word j = bytes 4j..4j+3 = elements 4j..4j+3 (+16 high)
                const uint32_t v = odd ? u[j + 1] : __byte_perm(u[j], u[j + 1], 0x5432);
                s = fmaf(kepler_u2f((v      ) & 0xF), xv[j].x, s);
                s = fmaf(kepler_u2f((v >>  8) & 0xF), xv[j].y, s);
                s = fmaf(kepler_u2f((v >> 16) & 0xF), xv[j].z, s);
                s = fmaf(kepler_u2f((v >> 24) & 0xF), xv[j].w, s);
                s = fmaf(kepler_u2f((v >>  4) & 0xF), xv[j + 4].x, s);
                s = fmaf(kepler_u2f((v >> 12) & 0xF), xv[j + 4].y, s);
                s = fmaf(kepler_u2f((v >> 20) & 0xF), xv[j + 4].z, s);
                s = fmaf(kepler_u2f((v >> 28)      ), xv[j + 4].w, s);
            }
            acc[r] = fmaf(d, s - 8.0f * xs, acc[r]);
        }
    }

#pragma unroll
    for (int r = 0; r < R; ++r) {
        const float v = warp_reduce_sum(acc[r]);
        if (lane == 0 && row0 + r < nrows) {
            y[row0 + r] = v;
        }
    }
}

// block_q4_K is 144 bytes: fp16 d, fp16 dmin, 12 bytes of 6-bit scales / mins (get_scale_min_k4), then 128 bytes of
// nibbles in 4 groups of 32 bytes: group g holds sub-block 2g in the low nibbles (elements 64g + l) and sub-block 2g + 1
// in the high nibbles (elements 64g + 32 + l), value d * sc * q - dmin * m. A lane takes one 64-element group: the
// 16-byte header and two 16-byte loads of nibbles (144 is a multiple of 16, so every load is aligned when the tensor is).
// Activations stay fp32 (MMVQ quantizes them to q8_1), as in the Q8_0 / Q4_0 kernels above.
static __device__ __forceinline__ void kepler_q4_K_scale_min(const uint4 & h, const int j, float & sc, float & m) {
    // scale bytes 0..11 are bytes 4..15 of the block: words h.y (0..3), h.z (4..7), h.w (8..11)
    const uint32_t w0 = h.y, w1 = h.z, w2 = h.w;
    auto byte = [&](int k) -> uint32_t {
        const uint32_t w = k < 4 ? w0 : k < 8 ? w1 : w2;
        return (w >> (8 * (k & 3))) & 0xFF;
    };
    if (j < 4) {
        sc = (float) (byte(j) & 63);
        m  = (float) (byte(j + 4) & 63);
    } else {
        sc = (float) ((byte(j + 4) & 0xF) | ((byte(j - 4) >> 6) << 4));
        m  = (float) ((byte(j + 4) >>  4) | ((byte(j)     >> 6) << 4));
    }
}

template <int R>
static __global__ void __launch_bounds__(256) mul_mat_vec_q4_K_kepler(
        const char * __restrict__ vx, const float * __restrict__ x, float * __restrict__ y,
        const int nrows, const int ngroups, const int64_t row_stride) {
    const int warp = threadIdx.x / WARP_SIZE;
    const int lane = threadIdx.x % WARP_SIZE;
    const int row0 = (blockIdx.x * (blockDim.x / WARP_SIZE) + warp) * R;
    if (row0 >= nrows) {
        return;
    }

    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        acc[r] = 0.0f;
    }

    for (int u = lane; u < ngroups; u += WARP_SIZE) {   // u = 4 * superblock + group
        const int b = u >> 2;
        const int g = u & 3;
        const float4 * xb = reinterpret_cast<const float4 *>(x + (int64_t) u * 64);
        float4 xv[16];                                  // xv[0..7]: elements 0..31 of the group, xv[8..15]: 32..63
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            xv[j] = __ldg(xb + j);
        }
        float xs1 = 0.0f, xs2 = 0.0f;                   // sums of x for the mins
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            xs1 += (xv[j].x + xv[j].y) + (xv[j].z + xv[j].w);
            xs2 += (xv[j + 8].x + xv[j + 8].y) + (xv[j + 8].z + xv[j + 8].w);
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int row = row0 + r;
            if (row >= nrows) {
                break;
            }
            const char * blk = vx + row * row_stride + (int64_t) b * 144;
            const uint4 h  = __ldg(reinterpret_cast<const uint4 *>(blk));
            const uint4 qa = __ldg(reinterpret_cast<const uint4 *>(blk + 16 + 32 * g));
            const uint4 qb = __ldg(reinterpret_cast<const uint4 *>(blk + 32 + 32 * g));
            const uint32_t q[8] = {qa.x, qa.y, qa.z, qa.w, qb.x, qb.y, qb.z, qb.w};
            float s1 = 0.0f, s2 = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) {               // word w = bytes 4w..4w+3 = elements 4w..4w+3 (low), +32 (high)
                const uint32_t v = q[w];
                s1 = fmaf(kepler_u2f((v      ) & 0xF), xv[w].x, s1);
                s1 = fmaf(kepler_u2f((v >>  8) & 0xF), xv[w].y, s1);
                s1 = fmaf(kepler_u2f((v >> 16) & 0xF), xv[w].z, s1);
                s1 = fmaf(kepler_u2f((v >> 24) & 0xF), xv[w].w, s1);
                s2 = fmaf(kepler_u2f((v >>  4) & 0xF), xv[w + 8].x, s2);
                s2 = fmaf(kepler_u2f((v >> 12) & 0xF), xv[w + 8].y, s2);
                s2 = fmaf(kepler_u2f((v >> 20) & 0xF), xv[w + 8].z, s2);
                s2 = fmaf(kepler_u2f((v >> 28)      ), xv[w + 8].w, s2);
            }
            const float d    = __half2float(__ushort_as_half((unsigned short) (h.x & 0xFFFF)));
            const float dmin = __half2float(__ushort_as_half((unsigned short) (h.x >> 16)));
            float sc1, m1, sc2, m2;
            kepler_q4_K_scale_min(h, 2 * g,     sc1, m1);
            kepler_q4_K_scale_min(h, 2 * g + 1, sc2, m2);
            acc[r] += d * (sc1 * s1 + sc2 * s2) - dmin * (m1 * xs1 + m2 * xs2);
        }
    }

#pragma unroll
    for (int r = 0; r < R; ++r) {
        const float v = warp_reduce_sum(acc[r]);
        if (lane == 0 && row0 + r < nrows) {
            y[row0 + r] = v;
        }
    }
}

// 16 bytes at byte address a (2-byte aligned) as 4 words: aligned loads, realigned with __byte_perm when a % 4 == 2
static __device__ __forceinline__ void kepler_load16_a2(const char * a, uint32_t v[4]) {
    const uint32_t * p = reinterpret_cast<const uint32_t *>((uintptr_t) a & ~(uintptr_t) 3);
    const bool odd = (uintptr_t) a & 2;
    uint32_t w[5];
#pragma unroll
    for (int i = 0; i < 5; ++i) {
        w[i] = __ldg(p + i);
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        v[j] = odd ? __byte_perm(w[j], w[j + 1], 0x5432) : w[j];
    }
}

// block_q6_K is 210 bytes: ql[128] (low 4 bits), qh[64] (high 2 bits), int8 scales[16], fp16 d; 2-byte aligned only.
// Half n (128 elements) uses ql[64n..], qh[32n..], scales[8n..]; for l in 0..31 the bytes ql[l], ql[l + 32], qh[l] give
// elements l, l + 32, l + 64, l + 96 (quarters k = 0..3, scale sc[l / 16 + 2k]), value d * sc * (q - 32).
// A lane takes 16 l of one half (h = l / 16): 64 elements, 16 in each quarter.
template <int R>
static __global__ void __launch_bounds__(256) mul_mat_vec_q6_K_kepler(
        const char * __restrict__ vx, const float * __restrict__ x, float * __restrict__ y,
        const int nrows, const int nunits, const int64_t row_stride) {
    const int warp = threadIdx.x / WARP_SIZE;
    const int lane = threadIdx.x % WARP_SIZE;
    const int row0 = (blockIdx.x * (blockDim.x / WARP_SIZE) + warp) * R;
    if (row0 >= nrows) {
        return;
    }

    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        acc[r] = 0.0f;
    }

    for (int u = lane; u < nunits; u += WARP_SIZE) {    // u = 4 * superblock + 2 * half + h
        const int b = u >> 2;
        const int n = (u >> 1) & 1;
        const int h = u & 1;
        float4 xv[4][4];                                // [quarter][16 elements as 4 float4]
        float  xs[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float4 * xk = reinterpret_cast<const float4 *>(x + (int64_t) b * QK_K + n * 128 + 32 * k + 16 * h);
            xs[k] = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                xv[k][j] = __ldg(xk + j);
                xs[k] += (xv[k][j].x + xv[k][j].y) + (xv[k][j].z + xv[k][j].w);
            }
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int row = row0 + r;
            if (row >= nrows) {
                break;
            }
            const char * blk = vx + row * row_stride + (int64_t) b * 210;
            uint32_t la[4], lb[4], hq[4];
            kepler_load16_a2(blk + 64 * n + 16 * h,       la);
            kepler_load16_a2(blk + 64 * n + 32 + 16 * h,  lb);
            kepler_load16_a2(blk + 128 + 32 * n + 16 * h, hq);
            const signed char * sc = reinterpret_cast<const signed char *>(blk + 192 + 8 * n + h);
            const float d = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const unsigned short *>(blk + 208))));
            float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
#pragma unroll
                for (int t = 0; t < 4; ++t) {
                    const uint32_t a  = (la[j] >> (8 * t)) & 0xFF;
                    const uint32_t c  = (lb[j] >> (8 * t)) & 0xFF;
                    const uint32_t hb = (hq[j] >> (8 * t)) & 0xFF;
                    const float x0 = t == 0 ? xv[0][j].x : t == 1 ? xv[0][j].y : t == 2 ? xv[0][j].z : xv[0][j].w;
                    const float x1 = t == 0 ? xv[1][j].x : t == 1 ? xv[1][j].y : t == 2 ? xv[1][j].z : xv[1][j].w;
                    const float x2 = t == 0 ? xv[2][j].x : t == 1 ? xv[2][j].y : t == 2 ? xv[2][j].z : xv[2][j].w;
                    const float x3 = t == 0 ? xv[3][j].x : t == 1 ? xv[3][j].y : t == 2 ? xv[3][j].z : xv[3][j].w;
                    s[0] = fmaf(kepler_u2f((a & 0xF) | ((hb & 3) << 4)),        x0, s[0]);
                    s[1] = fmaf(kepler_u2f((c & 0xF) | (((hb >> 2) & 3) << 4)), x1, s[1]);
                    s[2] = fmaf(kepler_u2f((a >> 4)  | (((hb >> 4) & 3) << 4)), x2, s[2]);
                    s[3] = fmaf(kepler_u2f((c >> 4)  | (((hb >> 6) & 3) << 4)), x3, s[3]);
                }
            }
            float t = 0.0f;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                t = fmaf((float) __ldg(sc + 2 * k), s[k] - 32.0f * xs[k], t);
            }
            acc[r] = fmaf(d, t, acc[r]);
        }
    }

#pragma unroll
    for (int r = 0; r < R; ++r) {
        const float v = warp_reduce_sum(acc[r]);
        if (lane == 0 && row0 + r < nrows) {
            y[row0 + r] = v;
        }
    }
}

// block_q3_K is 110 bytes: hmask[32] (high bit), qs[64] (low 2 bits), 12 bytes of 6-bit scales, fp16 d; 2-byte aligned.
// Element 128n + 32j + 16h + l (n half, j = 0..3, h = 0..1, l = 0..15): low bits (qs[32n + 16h + l] >> 2j) & 3, high bit
// (hmask[16h + l] >> (4n + j)) & 1, scale index 8n + 2j + h, value d * (scale - 32) * (low + 4 high - 4).
// A lane takes one (superblock, n, h): 64 elements, the same activation pattern as the Q6_K kernel.
template <int R>
static __global__ void __launch_bounds__(256) mul_mat_vec_q3_K_kepler(
        const char * __restrict__ vx, const float * __restrict__ x, float * __restrict__ y,
        const int nrows, const int nunits, const int64_t row_stride) {
    const int warp = threadIdx.x / WARP_SIZE;
    const int lane = threadIdx.x % WARP_SIZE;
    const int row0 = (blockIdx.x * (blockDim.x / WARP_SIZE) + warp) * R;
    if (row0 >= nrows) {
        return;
    }

    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        acc[r] = 0.0f;
    }

    for (int u = lane; u < nunits; u += WARP_SIZE) {    // u = 4 * superblock + 2 * n + h
        const int b = u >> 2;
        const int n = (u >> 1) & 1;
        const int h = u & 1;
        float4 xv[4][4];
        float  xs[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float4 * xk = reinterpret_cast<const float4 *>(x + (int64_t) b * QK_K + n * 128 + 32 * k + 16 * h);
            xs[k] = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                xv[k][j] = __ldg(xk + j);
                xs[k] += (xv[k][j].x + xv[k][j].y) + (xv[k][j].z + xv[k][j].w);
            }
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int row = row0 + r;
            if (row >= nrows) {
                break;
            }
            const char * blk = vx + row * row_stride + (int64_t) b * 110;
            uint32_t hm[4], qs[4];
            kepler_load16_a2(blk + 16 * h,           hm);
            kepler_load16_a2(blk + 32 + 32 * n + 16 * h, qs);
            const unsigned short * sp = reinterpret_cast<const unsigned short *>(blk + 96);
            uint32_t a0 = __ldg(sp + 0) | ((uint32_t) __ldg(sp + 1) << 16);
            uint32_t a1 = __ldg(sp + 2) | ((uint32_t) __ldg(sp + 3) << 16);
            const uint32_t tmp = __ldg(sp + 4) | ((uint32_t) __ldg(sp + 5) << 16);
            const float d = __half2float(__ushort_as_half(__ldg(sp + 6)));
            // the 16 scales as bytes of 4 words, as in dequantize_row_q3_K; half n uses words 2n, 2n + 1
            uint32_t wA, wB;
            if (n == 0) {
                wA = (a0 & 0x0f0f0f0f) | (((tmp >> 0) & 0x03030303) << 4);
                wB = (a1 & 0x0f0f0f0f) | (((tmp >> 2) & 0x03030303) << 4);
            } else {
                wA = ((a0 >> 4) & 0x0f0f0f0f) | (((tmp >> 4) & 0x03030303) << 4);
                wB = ((a1 >> 4) & 0x0f0f0f0f) | (((tmp >> 6) & 0x03030303) << 4);
            }
            float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int w = 0; w < 4; ++w) {               // bytes 4w..4w+3 = l
#pragma unroll
                for (int t = 0; t < 4; ++t) {
                    const uint32_t qb = (qs[w] >> (8 * t)) & 0xFF;
                    const uint32_t hb = ((hm[w] >> (8 * t)) & 0xFF) >> (4 * n);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float xj = t == 0 ? xv[j][w].x : t == 1 ? xv[j][w].y : t == 2 ? xv[j][w].z : xv[j][w].w;
                        s[j] = fmaf(kepler_u2f_bits(((qb >> (2 * j)) & 3) | (((hb >> j) & 1) << 2)), xj, s[j]);
                    }
                }
            }
            float tsum = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t wsel = j < 2 ? wA : wB;
                const int sc = (int) ((wsel >> (8 * (2 * (j & 1) + h))) & 0xFF) - 32;
                tsum = fmaf((float) sc, s[j] - 4.0f * xs[j], tsum);
            }
            acc[r] = fmaf(d, tsum, acc[r]);
        }
    }

#pragma unroll
    for (int r = 0; r < R; ++r) {
        const float v = warp_reduce_sum(acc[r]);
        if (lane == 0 && row0 + r < nrows) {
            y[row0 + r] = v;
        }
    }
}

// Shared-memory staged variant (sm_60+): the warp first copies each of its R rows' next 8 superblocks (880 bytes, one
// 16-byte-aligned chunk when ne0 % 2048 == 0 and the data is 16-aligned) into shared memory with coalesced 16-byte
// loads, then reads the fields from there. The direct kernel's scattered 2-byte-aligned global loads are LSU-bound on
// the P100; staged is bit-identical and 9-22% faster per matvec there (research/p100_q3k_mmv.cu in the wllm repo).
// R <= 4: R = 8 would need 57 KB of static shared memory.
#define KEPLER_Q3K_SROW 224   // words per staged row chunk: 220 used, + slack for the 16-byte read at the last scales

static __device__ __forceinline__ void kepler_smem_load16(const uint32_t * s, const int o, uint32_t v[4]) {
    const uint32_t * p = s + (o >> 2);
    const bool odd = o & 2;
    uint32_t w[5];
#pragma unroll
    for (int i = 0; i < 5; ++i) {
        w[i] = p[i];
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        v[j] = odd ? __byte_perm(w[j], w[j + 1], 0x5432) : w[j];
    }
}

template <int R>
static __global__ void __launch_bounds__(256) mul_mat_vec_q3_K_kepler_staged(
        const char * __restrict__ vx, const float * __restrict__ x, float * __restrict__ y,
        const int nrows, const int nunits, const int64_t row_stride) {
    __shared__ uint32_t sm[8][R][KEPLER_Q3K_SROW];
    const int warp = threadIdx.x / WARP_SIZE;
    const int lane = threadIdx.x % WARP_SIZE;
    const int row0 = (blockIdx.x * (blockDim.x / WARP_SIZE) + warp) * R;
    if (row0 >= nrows) {
        return;
    }

    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        acc[r] = 0.0f;
    }

    for (int u0 = 0; u0 < nunits; u0 += WARP_SIZE) {    // nunits % 32 == 0
        const int u = u0 + lane;
        const int b = u >> 2;
        const int n = (u >> 1) & 1;
        const int h = u & 1;
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (row0 + r < nrows) {
                const uint4 * src = reinterpret_cast<const uint4 *>(vx + (row0 + r) * row_stride + (int64_t) (u0 >> 2) * 110);
                uint4 * dst = reinterpret_cast<uint4 *>(sm[warp][r]);
                dst[lane] = __ldg(src + lane);
                if (lane < 23) {
                    dst[32 + lane] = __ldg(src + 32 + lane);
                }
            }
        }
        float4 xv[4][4];
        float  xs[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float4 * xk = reinterpret_cast<const float4 *>(x + (int64_t) b * QK_K + n * 128 + 32 * k + 16 * h);
            xs[k] = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                xv[k][j] = __ldg(xk + j);
                xs[k] += (xv[k][j].x + xv[k][j].y) + (xv[k][j].z + xv[k][j].w);
            }
        }
        __syncwarp();
        const int o = (lane >> 2) * 110;   // this lane's superblock inside the staged chunk
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (row0 + r >= nrows) {
                break;
            }
            const uint32_t * sr = sm[warp][r];
            uint32_t hm[4], qs[4], sv[4];
            kepler_smem_load16(sr, o + 16 * h, hm);
            kepler_smem_load16(sr, o + 32 + 32 * n + 16 * h, qs);
            kepler_smem_load16(sr, o + 96, sv);
            const uint32_t a0 = sv[0], a1 = sv[1], tmp = sv[2];
            const float d = __half2float(__ushort_as_half((unsigned short) (sv[3] & 0xFFFF)));
            uint32_t wA, wB;
            if (n == 0) {
                wA = (a0 & 0x0f0f0f0f) | (((tmp >> 0) & 0x03030303) << 4);
                wB = (a1 & 0x0f0f0f0f) | (((tmp >> 2) & 0x03030303) << 4);
            } else {
                wA = ((a0 >> 4) & 0x0f0f0f0f) | (((tmp >> 4) & 0x03030303) << 4);
                wB = ((a1 >> 4) & 0x0f0f0f0f) | (((tmp >> 6) & 0x03030303) << 4);
            }
            float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int w = 0; w < 4; ++w) {
#pragma unroll
                for (int t = 0; t < 4; ++t) {
                    const uint32_t qb = (qs[w] >> (8 * t)) & 0xFF;
                    const uint32_t hb = ((hm[w] >> (8 * t)) & 0xFF) >> (4 * n);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float xj = t == 0 ? xv[j][w].x : t == 1 ? xv[j][w].y : t == 2 ? xv[j][w].z : xv[j][w].w;
                        s[j] = fmaf(kepler_u2f_bits(((qb >> (2 * j)) & 3) | (((hb >> j) & 1) << 2)), xj, s[j]);
                    }
                }
            }
            float tsum = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t wsel = j < 2 ? wA : wB;
                const int sc = (int) ((wsel >> (8 * (2 * (j & 1) + h))) & 0xFF) - 32;
                tsum = fmaf((float) sc, s[j] - 4.0f * xs[j], tsum);
            }
            acc[r] = fmaf(d, tsum, acc[r]);
        }
        __syncwarp();
    }

#pragma unroll
    for (int r = 0; r < R; ++r) {
        const float v = warp_reduce_sum(acc[r]);
        if (lane == 0 && row0 + r < nrows) {
            y[row0 + r] = v;
        }
    }
}

bool ggml_cuda_should_use_mmv_kepler(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, int cc) {
    static const bool disabled = getenv("GGML_CUDA_NO_KEPLER_MMV") != nullptr;
    if (disabled || GGML_CUDA_CC_IS_AMD(cc) || GGML_CUDA_CC_IS_MTHREADS(cc) || cc >= GGML_CUDA_CC_DP4A) {
        return false;
    }
    // GGML_CUDA_NO_KEPLER_Q4K / _Q6K / _Q3K: that type back to MMVQ (A/B in one build)
    static const bool no_q4k = getenv("GGML_CUDA_NO_KEPLER_Q4K") != nullptr;
    static const bool no_q6k = getenv("GGML_CUDA_NO_KEPLER_Q6K") != nullptr;
    // Q3_K on sm_60+ goes to MMVQ by default: on a P100 (tch1 1.7B imQ3_K_M tg128, same session) MMVQ 130.4 tok/s vs
    // this kernel 118.4 and a shared-memory staged variant 124.3, while Q4_K and Q6_K stay faster here (Q4_K_M: 131.6
    // vs 116.3 with Q4_K on MMVQ). GGML_CUDA_KEPLER_Q3K forces this kernel back for A/B; K80 (sm_37) is unchanged.
    static const bool force_q3k  = getenv("GGML_CUDA_KEPLER_Q3K") != nullptr;
    static const bool env_no_q3k = getenv("GGML_CUDA_NO_KEPLER_Q3K") != nullptr;
    const bool no_q3k = env_no_q3k || (cc >= 600 && !force_q3k);
    const bool q4k = src0->type == GGML_TYPE_Q4_K && !no_q4k;
    const bool q6k = src0->type == GGML_TYPE_Q6_K && !no_q6k;
    const bool q3k = src0->type == GGML_TYPE_Q3_K && !no_q3k;
    const bool kq  = q4k || q6k || q3k;
    return (src0->type == GGML_TYPE_Q8_0 || src0->type == GGML_TYPE_Q4_0 || kq) && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
           src1->ne[1] == 1 && src0->ne[2] == 1 && src0->ne[3] == 1 && src1->ne[2] == 1 && src1->ne[3] == 1 &&
           src0->ne[0] % (kq ? QK_K : 64) == 0 &&
           ggml_is_contiguous(src0) && ggml_is_contiguous(src1) && ggml_is_contiguous(dst) &&
           (uintptr_t) src0->data % (q4k ? 16 : (q6k || q3k) ? 2 : 4) == 0 && (uintptr_t) src1->data % 16 == 0;
}

void ggml_cuda_mul_mat_vec_kepler(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    const int     nrows   = src0->ne[1];
    const int     nblocks = src0->ne[0] / QK8_0;          // QK4_0 == QK8_0 == 32
    const int64_t stride  = src0->nb[1];
    const char  * vx = (const char  *) src0->data;
    const float * x  = (const float *) src1->data;
    float       * y  = (float       *) dst->data;
    cudaStream_t stream = ctx.stream();
    const dim3 block(8 * WARP_SIZE);
    // more rows per warp when x is too large for the read-only cache (measured on a K80 die, P0)
    if (src0->type == GGML_TYPE_Q3_K) {
        const int nunits = src0->ne[0] / 64;
        // staged variant on sm_60+ (GGML_CUDA_NO_KEPLER_Q3K_STAGED: off, for A/B). Rows per warp from the P100 harness:
        // 2 for long rows or 1024 < nrows < 4096, else 4.
        static const bool no_staged = getenv("GGML_CUDA_NO_KEPLER_Q3K_STAGED") != nullptr;
        const bool staged = !no_staged && ggml_cuda_info().devices[ctx.device].cc >= 600 &&
                            src0->ne[0] % 2048 == 0 && stride % 16 == 0 && (uintptr_t) vx % 16 == 0;
        if (staged && (src0->ne[0] >= 4096 || (nrows > 1024 && nrows < 4096))) {
            mul_mat_vec_q3_K_kepler_staged<2><<<(nrows + 15) / 16, block, 0, stream>>>(vx, x, y, nrows, nunits, stride);
        } else if (staged) {
            mul_mat_vec_q3_K_kepler_staged<4><<<(nrows + 31) / 32, block, 0, stream>>>(vx, x, y, nrows, nunits, stride);
        } else if (src0->ne[0] >= 8192) {
            mul_mat_vec_q3_K_kepler<8><<<(nrows + 63) / 64, block, 0, stream>>>(vx, x, y, nrows, nunits, stride);
        } else {
            mul_mat_vec_q3_K_kepler<4><<<(nrows + 31) / 32, block, 0, stream>>>(vx, x, y, nrows, nunits, stride);
        }
    } else if (src0->type == GGML_TYPE_Q6_K) {
        const int nunits = src0->ne[0] / 64;
        if (src0->ne[0] >= 8192) {
            mul_mat_vec_q6_K_kepler<8><<<(nrows + 63) / 64, block, 0, stream>>>(vx, x, y, nrows, nunits, stride);
        } else {
            mul_mat_vec_q6_K_kepler<4><<<(nrows + 31) / 32, block, 0, stream>>>(vx, x, y, nrows, nunits, stride);
        }
    } else if (src0->type == GGML_TYPE_Q4_K) {
        const int ngroups = src0->ne[0] / 64;
        if (src0->ne[0] >= 8192) {
            mul_mat_vec_q4_K_kepler<8><<<(nrows + 63) / 64, block, 0, stream>>>(vx, x, y, nrows, ngroups, stride);
        } else {
            mul_mat_vec_q4_K_kepler<4><<<(nrows + 31) / 32, block, 0, stream>>>(vx, x, y, nrows, ngroups, stride);
        }
    } else if (src0->type == GGML_TYPE_Q4_0) {
        if (src0->ne[0] >= 8192) {
            mul_mat_vec_q4_0_kepler<8><<<(nrows + 63) / 64, block, 0, stream>>>(vx, x, y, nrows, nblocks, stride);
        } else {
            mul_mat_vec_q4_0_kepler<4><<<(nrows + 31) / 32, block, 0, stream>>>(vx, x, y, nrows, nblocks, stride);
        }
    } else if (src0->ne[0] >= 8192) {
        mul_mat_vec_q8_0_kepler<8><<<(nrows + 63) / 64, block, 0, stream>>>(vx, x, y, nrows, nblocks, stride);
    } else {
        mul_mat_vec_q8_0_kepler<4><<<(nrows + 31) / 32, block, 0, stream>>>(vx, x, y, nrows, nblocks, stride);
    }
    CUDA_CHECK(cudaGetLastError());
}
