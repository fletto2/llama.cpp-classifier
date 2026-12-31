#include "common-context.cuh"
#include "out-prod.cuh"
#include "convert.cuh"
#include "common-reduce.cuh"

#include <cstdlib>

#include <algorithm>
#include <cstdint>

static __global__ void k_compute_out_prod_ptrs(
        const float * src0_d, const float * src1_d, float * dst_d,
        const float ** ptrs_a, const float ** ptrs_b, float ** ptrs_c,
        const int64_t ne2, const int64_t ne3,
        const int64_t dps2, const int64_t dps3,
        const size_t s02, const size_t s03,
        const size_t s12, const size_t s13,
        const size_t s2,  const size_t s3) {
    const int64_t i2 = blockIdx.x*blockDim.x + threadIdx.x;
    const int64_t i3 = blockIdx.y*blockDim.y + threadIdx.y;

    if (i2 >= ne2 || i3 >= ne3) {
        return;
    }

    const int64_t idx = i3*ne2 + i2;

    ptrs_a[idx] = src0_d + (i3/dps3)*s03 + (i2/dps2)*s02;
    ptrs_b[idx] = src1_d +  i3      *s13 +  i2      *s12;
    ptrs_c[idx] = dst_d  +  i3      *s3  +  i2      *s2;
}

// opt-in F16 path for the single-GEMM OUT_PROD with a non-F32 src0 (GGML_CUDA_OUTPROD_F16):
//   1: F16 inputs, F16 compute (the 2x packed-FP16 rate of GP100), F32 accumulation across K slices
//   2: F16 inputs, F32 compute (tensor cores on Volta and newer)
// src1 is scaled by a power of two per call so that its max-abs lands in [0.5, 1) before the F16 convert (no underflow
// of small gradients, no overflow of the F16 products); dst is scaled back at the end. GGML_CUDA_OUTPROD_F16_KC sets the
// K slice of mode 1 (FP16 accumulation within a slice, F32 across slices; default: the existing 64 Mi-element chunk).
static int ggml_cuda_out_prod_f16_mode() {
    static const int mode = [] { const char * e = getenv("GGML_CUDA_OUTPROD_F16"); return e ? atoi(e) : 0; }();
    return mode;
}

static int64_t ggml_cuda_out_prod_f16_kc() {
    static const int64_t kc = [] { const char * e = getenv("GGML_CUDA_OUTPROD_F16_KC"); return e ? (int64_t) atoll(e) : (int64_t) 0; }();
    return kc;
}

// element (k, n) of op(B) is at x + n*nbn + k*nbk (bytes)
static __global__ void k_out_prod_absmax(const char * x, const int64_t K, const int64_t N, const size_t nbn, const size_t nbk,
        unsigned int * amax) {
    float m = 0.0f;
    for (int64_t i = (int64_t) blockIdx.x*blockDim.x + threadIdx.x; i < K*N; i += (int64_t) gridDim.x*blockDim.x) {
        const int64_t k = i % K;
        const int64_t n = i / K;
        m = fmaxf(m, fabsf(*(const float *) (x + n*nbn + k*nbk)));
    }
    m = warp_reduce_max(m);
    if (threadIdx.x % WARP_SIZE == 0) {
        atomicMax(amax, __float_as_uint(m)); // non-negative floats order like their bit patterns
    }
}

// scale = 2^-e with max-abs = f*2^e, f in [0.5, 1)
static __device__ __forceinline__ float out_prod_f16_scale(const unsigned int * amax) {
    const float m = __uint_as_float(*amax);
    if (!(m > 0.0f) || !isfinite(m)) {
        return 1.0f;
    }
    int e;
    frexpf(m, &e);
    return ldexpf(1.0f, -e);
}

// y[k + n*K] = scale * B(k, n)
static __global__ void k_out_prod_to_f16(const char * x, half * y, const int64_t K, const int64_t N, const size_t nbn, const size_t nbk,
        const unsigned int * amax) {
    const float s = out_prod_f16_scale(amax);
    for (int64_t i = (int64_t) blockIdx.x*blockDim.x + threadIdx.x; i < K*N; i += (int64_t) gridDim.x*blockDim.x) {
        const int64_t k = i % K;
        const int64_t n = i / K;
        y[i] = __float2half(s * *(const float *) (x + n*nbn + k*nbk));
    }
}

// dst = (first ? 0 : dst) + c, times 1/scale after the last slice; c is F16 (mode 1) or null (mode 2: dst already holds the sum)
static __global__ void k_out_prod_f16_acc(const half * c, float * dst, const int64_t ne0, const int64_t ne1, const int64_t ldc,
        const bool first, const bool last, const unsigned int * amax) {
    const float inv = last ? 1.0f/out_prod_f16_scale(amax) : 1.0f;
    for (int64_t i = (int64_t) blockIdx.x*blockDim.x + threadIdx.x; i < ne0*ne1; i += (int64_t) gridDim.x*blockDim.x) {
        const int64_t i0 = i % ne0;
        const int64_t i1 = i / ne0;
        float v = c ? __half2float(c[i]) : 0.0f;
        if (!first || !c) {
            v += dst[i1*ldc + i0];
        }
        dst[i1*ldc + i0] = v*inv;
    }
}

static bool ggml_cuda_out_prod_f16(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    const int mode = ggml_cuda_out_prod_f16_mode();
    if (mode != 1 && mode != 2) {
        return false;
    }
    const to_fp16_cuda_t to_fp16 = ggml_get_to_fp16_cuda(src0->type);
    if (to_fp16 == nullptr) {
        return false;
    }

    const int64_t ne00 = src0->ne[0];
    const int64_t K    = src0->ne[1];
    const int64_t ne0  = dst->ne[0];
    const int64_t ne1  = dst->ne[1];
    const int64_t ldc  = dst->nb[1] / sizeof(float);
    const size_t  nb01 = src0->nb[1];

    cudaStream_t   stream = ctx.stream();
    cublasHandle_t handle = ctx.cublas_handle();

    // B(k, n) = src1[n, k]
    ggml_cuda_pool_alloc<unsigned int> amax(ctx.pool(), 1);
    CUDA_CHECK(cudaMemsetAsync(amax.get(), 0, sizeof(unsigned int), stream));
    const int64_t nb = std::min<int64_t>((K*ne1 + 255)/256, 1024);
    k_out_prod_absmax<<<nb, 256, 0, stream>>>((const char *) src1->data, K, ne1, src1->nb[0], src1->nb[1], amax.get());
    ggml_cuda_pool_alloc<half> b16(ctx.pool(), K*ne1);
    k_out_prod_to_f16<<<nb, 256, 0, stream>>>((const char *) src1->data, b16.get(), K, ne1, src1->nb[0], src1->nb[1], amax.get());
    CUDA_CHECK(cudaGetLastError());

    int64_t kc_max = std::max<int64_t>(1, (int64_t(64) << 20) / ne00);
    if (mode == 1 && ggml_cuda_out_prod_f16_kc() > 0) {
        kc_max = ggml_cuda_out_prod_f16_kc();
    }
    kc_max = std::min(kc_max, K);
    ggml_cuda_pool_alloc<half> a16(ctx.pool(), kc_max*ne00);
    ggml_cuda_pool_alloc<half> c16(ctx.pool());
    if (mode == 1) {
        c16.alloc(ne0*ne1);
    }

    const int64_t nbo = std::min<int64_t>((ne0*ne1 + 255)/256, 4096);
    for (int64_t k0 = 0; k0 < K; k0 += kc_max) {
        const int64_t kc = std::min(kc_max, K - k0);
        to_fp16((const char *) src0->data + k0*nb01, a16.get(), kc*ne00, stream);
        CUDA_CHECK(cudaGetLastError());
        if (mode == 1) {
            const half alpha = 1.0f;
            const half beta  = 0.0f;
            CUBLAS_CHECK(
                cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                        ne0, ne1, kc,
                        &alpha, a16.get(),      CUDA_R_16F, ne00,
                                b16.get() + k0, CUDA_R_16F, K,
                        &beta,  c16.get(),      CUDA_R_16F, ne0,
                        CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            k_out_prod_f16_acc<<<nbo, 256, 0, stream>>>(c16.get(), (float *) dst->data, ne0, ne1, ldc, k0 == 0, k0 + kc >= K, amax.get());
            CUDA_CHECK(cudaGetLastError());
        } else {
            const float alpha = 1.0f;
            const float beta  = k0 == 0 ? 0.0f : 1.0f;
            CUBLAS_CHECK(
                cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                        ne0, ne1, kc,
                        &alpha, a16.get(),      CUDA_R_16F, ne00,
                                b16.get() + k0, CUDA_R_16F, K,
                        &beta,  dst->data,      CUDA_R_32F, ldc,
                        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        }
    }
    if (mode == 2) {
        k_out_prod_f16_acc<<<nbo, 256, 0, stream>>>(nullptr, (float *) dst->data, ne0, ne1, ldc, false, true, amax.get());
        CUDA_CHECK(cudaGetLastError());
    }
    return true;
}

void ggml_cuda_out_prod(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_TENSOR_BINARY_OP_LOCALS

    GGML_ASSERT(src0->type == GGML_TYPE_F32 || ggml_is_contiguous(src0));
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type  == GGML_TYPE_F32);

    GGML_ASSERT(ne01 == ne11);
    GGML_ASSERT(ne0 == ne00);
    GGML_ASSERT(ne1 == ne10);

    GGML_ASSERT(ne2 % src0->ne[2] == 0);
    GGML_ASSERT(ne3 % src0->ne[3] == 0);

    GGML_ASSERT(ne2 == src1->ne[2]);
    GGML_ASSERT(ne3 == src1->ne[3]);

    const float * src0_d = (const float *) src0->data;
    const float * src1_d = (const float *) src1->data;
    float       *  dst_d = (float       *)  dst->data;

    cudaStream_t   stream = ctx.stream();
    cublasHandle_t handle = ctx.cublas_handle();

    // a single GEMM with a non-F32 src0 (the backward pass of a matmul with frozen weights, e.g. in LoRA
    // training): convert src0 in chunks of rows along the reduction dimension (ne01) and accumulate into dst,
    // so that the F32 copy stays at most 256 MiB (the whole output.weight of an 8B model would be ~2.5 GB)
    if (src0->type != GGML_TYPE_F32 && ne2 == 1 && ne3 == 1 && ne02 == 1 && ne03 == 1) {
        if (ggml_cuda_out_prod_f16(ctx, src0, src1, dst)) {
            return;
        }
        const to_fp32_cuda_t to_fp32 = ggml_get_to_fp32_cuda(src0->type);
        GGML_ASSERT(to_fp32 != nullptr);

        const bool              src1_T = ggml_is_transposed(src1);
        const cublasOperation_t op1    = src1_T ? CUBLAS_OP_N : CUBLAS_OP_T;
        const int64_t           ldb    = (src1_T ? nb10 : nb11) / sizeof(float);
        GGML_ASSERT(                     (src1_T ? nb11 : nb10) == sizeof(float));
        const int64_t           ldc    = nb1 / sizeof(float);

        const int64_t kc_max = std::max<int64_t>(1, (int64_t(64) << 20) / ne00); // rows per chunk (64 Mi floats)
        ggml_cuda_pool_alloc<float> chunk(ctx.pool(), std::min(kc_max, ne01) * ne00);

        const float alpha = 1.0f;
        for (int64_t k0 = 0; k0 < ne01; k0 += kc_max) {
            const int64_t kc = std::min(kc_max, ne01 - k0);
            to_fp32((const char *) src0->data + k0*nb01, chunk.get(), kc*ne00, stream);
            CUDA_CHECK(cudaGetLastError());
            const float   beta = k0 == 0 ? 0.0f : 1.0f;
            // element (k, n) of op(B) is at src1_d + k + n*ldb (src1 transposed) or n + k*ldb (otherwise)
            const float * b    = src1_d + (src1_T ? k0 : k0*ldb);
            CUBLAS_CHECK(
                cublasSgemm(handle, CUBLAS_OP_N, op1,
                        ne0, ne1, kc,
                        &alpha, chunk.get(), ne00,
                                b,           ldb,
                        &beta,  dst_d,       ldc));
        }
        return;
    }

    // other types of src0 (quantized, F16, BF16) in the batched paths are converted to a contiguous F32 copy first
    size_t src0_nb1 = nb01;
    size_t src0_nb2 = nb02;
    size_t src0_nb3 = nb03;
    ggml_cuda_pool_alloc<float> src0_f32(ctx.pool());
    if (src0->type != GGML_TYPE_F32) {
        const to_fp32_cuda_t to_fp32 = ggml_get_to_fp32_cuda(src0->type);
        GGML_ASSERT(to_fp32 != nullptr);
        src0_f32.alloc(ggml_nelements(src0));
        to_fp32(src0->data, src0_f32.get(), ggml_nelements(src0), stream);
        CUDA_CHECK(cudaGetLastError());
        src0_d   = src0_f32.get();
        src0_nb1 = ne00*sizeof(float);
        src0_nb2 = ne01*src0_nb1;
        src0_nb3 = ne02*src0_nb2;
    }

    const float alpha = 1.0f;
    const float beta = 0.0f;

    const int64_t lda = src0_nb1 / sizeof(float);
    const int64_t ldc = nb1  / sizeof(float);

    const bool src1_T = ggml_is_transposed(src1);
    const cublasOperation_t src1_cublas_op =  src1_T ? CUBLAS_OP_N : CUBLAS_OP_T;
    int64_t                 ldb            = (src1_T ?        nb10 :        nb11) /  sizeof(float);
    GGML_ASSERT(                             (src1_T ?        nb11 :        nb10) == sizeof(float));
    // with one column or one row the strides of src1 do not show whether it is transposed, but cuBLAS still checks ldb
    if ((src1_T ? ne10 : ne11) == 1) {
        ldb = std::max(ldb, src1_T ? ne11 : ne10);
    }

    // data strides in dimensions 2/3
    const size_t s02 = src0_nb2 / sizeof(float);
    const size_t s03 = src0_nb3 / sizeof(float);
    const size_t s12 = nb12 / sizeof(float);
    const size_t s13 = nb13 / sizeof(float);
    const size_t s2  = nb2  / sizeof(float);
    const size_t s3  = nb3  / sizeof(float);

    // dps == dst per src0, used for group query attention
    const int64_t dps2 = ne2 / ne02;
    const int64_t dps3 = ne3 / ne03;

    // cublasSgemmBatched requires 16-byte aligned matrices and can not check the pointers, they are in device memory
    const bool batch_aligned =
        (uintptr_t) src0_d % 16 == 0 && (ne02 == 1 || nb02 % 16 == 0) && (ne03 == 1 || nb03 % 16 == 0) &&
        (uintptr_t) src1_d % 16 == 0 && (ne12 == 1 || nb12 % 16 == 0) && (ne13 == 1 || nb13 % 16 == 0) &&
        (uintptr_t)  dst_d % 16 == 0 && (ne2  == 1 || nb2  % 16 == 0) && (ne3  == 1 || nb3  % 16 == 0);

    if (dps2 == 1 && ne2 > 1) {
        // src0 has uniform stride s02 along dim 2; batch the inner loop with a strided GEMM
        GGML_ASSERT(ne2 <= std::numeric_limits<int>::max());
        const int batch_count = (int) ne2;
        for (int64_t i3 = 0; i3 < ne3; ++i3) {
            CUBLAS_CHECK(
                cublasSgemmStridedBatched(handle, CUBLAS_OP_N, src1_cublas_op,
                        ne0, ne1, ne01,
                        &alpha, src0_d + (i3/dps3)*s03, lda, s02,
                                src1_d +  i3     *s13, ldb, s12,
                        &beta,  dst_d  +  i3     *s3,  ldc, s2,
                        batch_count));
        }
    } else if ((ne2 > 1 || ne3 > 1) && batch_aligned) {
        // dps2 > 1 (src0 broadcast along dim 2 with non-uniform stride) or multiple GEMMs
        // along dim 3: compute per-GEMM pointers on the device and use a single batched GEMM.
        GGML_ASSERT(ne3 > 0);
        GGML_ASSERT(ne2 <= (int64_t) std::numeric_limits<int>::max() / ne3);
        const int batch_count = (int) (ne2 * ne3);

        ggml_cuda_pool_alloc<const float *> ptrs_a(ctx.pool(), batch_count);
        ggml_cuda_pool_alloc<const float *> ptrs_b(ctx.pool(), batch_count);
        ggml_cuda_pool_alloc<      float *> ptrs_c(ctx.pool(), batch_count);

        const dim3 block_dims(16, 16);
        const dim3 grid_dims((ne2 + block_dims.x - 1)/block_dims.x, (ne3 + block_dims.y - 1)/block_dims.y);
        k_compute_out_prod_ptrs<<<grid_dims, block_dims, 0, stream>>>(
            src0_d, src1_d, dst_d,
            ptrs_a.get(), ptrs_b.get(), ptrs_c.get(),
            ne2, ne3, dps2, dps3, s02, s03, s12, s13, s2, s3);
        CUDA_CHECK(cudaGetLastError());

        CUBLAS_CHECK(
            cublasSgemmBatched(handle, CUBLAS_OP_N, src1_cublas_op,
                    ne0, ne1, ne01,
                    &alpha, ptrs_a.get(), lda,
                            ptrs_b.get(), ldb,
                    &beta,  ptrs_c.get(), ldc,
                    batch_count));
    } else {
        for (int64_t i3 = 0; i3 < ne3; ++i3) {
            for (int64_t i2 = 0; i2 < ne2; ++i2) {
                CUBLAS_CHECK(
                    cublasSgemm(handle, CUBLAS_OP_N, src1_cublas_op,
                            ne0, ne1, ne01,
                            &alpha, src0_d + (i3/dps3)*s03 + (i2/dps2)*s02, lda,
                                    src1_d +  i3      *s13 +  i2      *s12, ldb,
                            &beta,  dst_d  +  i3      *s3  +  i2      *s2,  ldc));
            }
        }
    }
}
