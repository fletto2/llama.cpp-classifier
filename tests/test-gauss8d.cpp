// GAUSS8D (Gauss8D-AbsVQ, .g8d v1 layout) checks on every available backend device.
//   1. GET_ROWS: bit-exact against the CPU reference decoder (type_traits->to_float).
//   2. MUL_MAT (n = 1, 3, 17, 64) and MUL_MAT_ID: against a double-precision product with the decoded weights.
//   3. The encoder (quantize_gauss8d): relative RMS error on N(0,1) rows, and an importance matrix lowers the
//      weighted error on the columns it favours.
//   4. Codebook bank slots: a block with cb = 1 decodes from bank slot 1.
// The bit-exact comparison with the Apache-2.0 reference decoder is tests/test-gauss8d-ref.py.
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static std::vector<float> randn(size_t n, uint32_t seed, float sd = 1.0f) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, sd);
    std::vector<float> v(n);
    for (auto & x : v) {
        x = nd(rng);
    }
    return v;
}

static std::vector<uint8_t> quantize(const std::vector<float> & w, int64_t nrow, int64_t k, const float * imatrix = nullptr) {
    std::vector<uint8_t> q(ggml_row_size(GGML_TYPE_GAUSS8D, k) * nrow);
    ggml_quantize_chunk(GGML_TYPE_GAUSS8D, w.data(), q.data(), 0, nrow, k, imatrix);
    return q;
}

static std::vector<float> dequantize(const std::vector<uint8_t> & q, int64_t n) {
    std::vector<float> y(n);
    ggml_get_type_traits(GGML_TYPE_GAUSS8D)->to_float(q.data(), y.data(), n);
    return y;
}

struct graph_run {
    ggml_backend_t        be  = nullptr;
    ggml_context *        ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    ~graph_run() {
        if (buf) ggml_backend_buffer_free(buf);
        if (ctx) ggml_free(ctx);
        if (be)  ggml_backend_free(be);
    }
};

// 0 ok, 1 fail, -1 unsupported
static int test_get_rows(ggml_backend_dev_t dev) {
    const int64_t k = 256, nrow = 33;
    const auto w = randn(k*nrow, 1);
    const auto q = quantize(w, nrow, k);
    const auto ref = dequantize(q, k*nrow);
    const std::vector<int32_t> rows = { 0, 5, 32, 7, 7, 31 };

    graph_run r;
    r.be = ggml_backend_dev_init(dev, nullptr);
    ggml_init_params ip = { 4*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    r.ctx = ggml_init(ip);
    ggml_tensor * a   = ggml_new_tensor_2d(r.ctx, GGML_TYPE_GAUSS8D, k, nrow);
    ggml_tensor * idx = ggml_new_tensor_1d(r.ctx, GGML_TYPE_I32, (int64_t) rows.size());
    ggml_tensor * out = ggml_get_rows(r.ctx, a, idx);
    if (!ggml_backend_supports_op(r.be, out)) {
        return -1;
    }
    r.buf = ggml_backend_alloc_ctx_tensors(r.ctx, r.be);
    ggml_backend_tensor_set(a, q.data(), 0, q.size());
    ggml_backend_tensor_set(idx, rows.data(), 0, rows.size()*sizeof(int32_t));
    ggml_cgraph * gf = ggml_new_graph(r.ctx);
    ggml_build_forward_expand(gf, out);
    if (ggml_backend_graph_compute(r.be, gf) != GGML_STATUS_SUCCESS) {
        return 1;
    }
    std::vector<float> res(k*rows.size());
    ggml_backend_tensor_get(out, res.data(), 0, res.size()*sizeof(float));
    for (size_t i = 0; i < rows.size(); ++i) {
        if (memcmp(res.data() + i*k, ref.data() + rows[i]*k, k*sizeof(float)) != 0) {
            return 1;
        }
    }
    return 0;
}

// max |got - want| / max |want| over the output
static double rel_err(const std::vector<float> & got, const std::vector<double> & want) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        num = std::max(num, std::fabs(got[i] - want[i]));
        den = std::max(den, std::fabs(want[i]));
    }
    return den > 0.0 ? num/den : num;
}

static int test_mul_mat(ggml_backend_dev_t dev, int64_t n, double * err_out) {
    const int64_t k = 384, m = 70;
    const auto w = randn(k*m, 2, 0.02f);
    const auto q = quantize(w, m, k);
    const auto wd = dequantize(q, k*m);
    const auto x = randn(k*n, 3);

    graph_run r;
    r.be = ggml_backend_dev_init(dev, nullptr);
    ggml_init_params ip = { 4*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    r.ctx = ggml_init(ip);
    ggml_tensor * a   = ggml_new_tensor_2d(r.ctx, GGML_TYPE_GAUSS8D, k, m);
    ggml_tensor * b   = ggml_new_tensor_2d(r.ctx, GGML_TYPE_F32, k, n);
    ggml_tensor * out = ggml_mul_mat(r.ctx, a, b);
    if (!ggml_backend_supports_op(r.be, out)) {
        return -1;
    }
    r.buf = ggml_backend_alloc_ctx_tensors(r.ctx, r.be);
    ggml_backend_tensor_set(a, q.data(), 0, q.size());
    ggml_backend_tensor_set(b, x.data(), 0, x.size()*sizeof(float));
    ggml_cgraph * gf = ggml_new_graph(r.ctx);
    ggml_build_forward_expand(gf, out);
    if (ggml_backend_graph_compute(r.be, gf) != GGML_STATUS_SUCCESS) {
        return 1;
    }
    std::vector<float> res(m*n);
    ggml_backend_tensor_get(out, res.data(), 0, res.size()*sizeof(float));
    std::vector<double> want(m*n, 0.0);
    for (int64_t j = 0; j < n; ++j) {
        for (int64_t i = 0; i < m; ++i) {
            double s = 0.0;
            for (int64_t l = 0; l < k; ++l) {
                s += (double) wd[i*k + l] * x[j*k + l];
            }
            want[j*m + i] = s;
        }
    }
    *err_out = rel_err(res, want);
    // F32 activations on the CPU; GPU backends go through F16 cuBLAS, hence the looser bound
    return *err_out < 2e-3 ? 0 : 1;
}

static int test_mul_mat_id(ggml_backend_dev_t dev, int64_t n_tokens, double * err_out) {
    const int64_t k = 256, m = 96, n_exp = 6, n_used = 2;
    const auto w = randn(k*m*n_exp, 4, 0.02f);
    const auto q = quantize(w, m*n_exp, k);
    const auto wd = dequantize(q, k*m*n_exp);
    const auto x = randn(k*n_used*n_tokens, 5);
    std::vector<int32_t> ids(n_used*n_tokens);
    for (int64_t t = 0; t < n_tokens; ++t) {
        ids[t*n_used + 0] = (int32_t) ((t*5 + 1) % n_exp);
        ids[t*n_used + 1] = (int32_t) ((t*3 + 4) % n_exp);
    }

    graph_run r;
    r.be = ggml_backend_dev_init(dev, nullptr);
    ggml_init_params ip = { 5*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    r.ctx = ggml_init(ip);
    ggml_tensor * a   = ggml_new_tensor_3d(r.ctx, GGML_TYPE_GAUSS8D, k, m, n_exp);
    ggml_tensor * b   = ggml_new_tensor_3d(r.ctx, GGML_TYPE_F32, k, n_used, n_tokens);
    ggml_tensor * id  = ggml_new_tensor_2d(r.ctx, GGML_TYPE_I32, n_used, n_tokens);
    ggml_tensor * out = ggml_mul_mat_id(r.ctx, a, b, id);
    if (!ggml_backend_supports_op(r.be, out)) {
        return -1;
    }
    r.buf = ggml_backend_alloc_ctx_tensors(r.ctx, r.be);
    ggml_backend_tensor_set(a, q.data(), 0, q.size());
    ggml_backend_tensor_set(b, x.data(), 0, x.size()*sizeof(float));
    ggml_backend_tensor_set(id, ids.data(), 0, ids.size()*sizeof(int32_t));
    ggml_cgraph * gf = ggml_new_graph(r.ctx);
    ggml_build_forward_expand(gf, out);
    if (ggml_backend_graph_compute(r.be, gf) != GGML_STATUS_SUCCESS) {
        return 1;
    }
    std::vector<float> res(m*n_used*n_tokens);
    ggml_backend_tensor_get(out, res.data(), 0, res.size()*sizeof(float));
    std::vector<double> want(res.size(), 0.0);
    for (int64_t t = 0; t < n_tokens; ++t) {
        for (int64_t u = 0; u < n_used; ++u) {
            const int64_t e = ids[t*n_used + u];
            for (int64_t i = 0; i < m; ++i) {
                double s = 0.0;
                for (int64_t l = 0; l < k; ++l) {
                    s += (double) wd[(e*m + i)*k + l] * x[(t*n_used + u)*k + l];
                }
                want[(t*n_used + u)*m + i] = s;
            }
        }
    }
    *err_out = rel_err(res, want);
    return *err_out < 2e-3 ? 0 : 1;
}

static int test_encoder() {
    int fail = 0;
    const int64_t k = 1024, nrow = 64;
    const auto w = randn(k*nrow, 7);
    const auto q = quantize(w, nrow, k);
    const auto y = dequantize(q, k*nrow);
    double se = 0.0, ss = 0.0;
    for (size_t i = 0; i < w.size(); ++i) {
        se += (w[i] - y[i])*(w[i] - y[i]);
        ss += w[i]*w[i];
    }
    const double rrms = std::sqrt(se/ss);
    // 8-dim VQ at 2 bits per weight on Gaussian data: ~0.3 relative RMS error is the expected class
    const bool ok = rrms < 0.36;
    printf("%-52s %s (relative RMS error %.4f)\n", "encoder, N(0,1) rows", ok ? "OK" : "FAIL", rrms);
    fail += !ok;

    // importance on every 4th column: their error must drop
    std::vector<float> imat(k, 0.05f);
    for (int64_t j = 0; j < k; j += 4) {
        imat[j] = 20.0f;
    }
    const auto qi = quantize(w, nrow, k, imat.data());
    const auto yi = dequantize(qi, k*nrow);
    double e_plain = 0.0, e_imat = 0.0;
    for (int64_t r = 0; r < nrow; ++r) {
        for (int64_t j = 0; j < k; j += 4) {
            const size_t i = r*k + j;
            e_plain += (w[i] - y[i])*(w[i] - y[i]);
            e_imat  += (w[i] - yi[i])*(w[i] - yi[i]);
        }
    }
    const bool ok2 = e_imat < 0.8*e_plain;
    printf("%-52s %s (favoured columns: error ratio %.3f)\n", "encoder, imatrix weighting", ok2 ? "OK" : "FAIL", e_imat/e_plain);
    fail += !ok2;

    // the reference row quantizer matches the chunk quantizer without an imatrix
    std::vector<uint8_t> qr(q.size());
    ggml_get_type_traits(GGML_TYPE_GAUSS8D)->from_float_ref(w.data(), qr.data(), k*nrow);
    const bool ok3 = qr == q;
    printf("%-52s %s\n", "encoder, from_float_ref == quantize_chunk", ok3 ? "OK" : "FAIL");
    fail += !ok3;
    return fail;
}

static int test_bank_slot() {
    const int64_t k = 128;
    const auto w = randn(k, 9);
    auto q = quantize(w, 1, k);
    const auto y0 = dequantize(q, k);
    // slot 1 = 2 x canonical: a block switched to cb = 1 decodes to twice the value (exact in fp32)
    std::vector<float> bank(2*256*8);
    const float * canon = ggml_gauss8d_canonical_codebook();
    for (int i = 0; i < 256*8; ++i) {
        bank[i] = canon[i];
        bank[256*8 + i] = 2.0f*canon[i];
    }
    ggml_gauss8d_set_codebooks(bank.data(), 2);
    for (size_t b = 0; b < q.size(); b += 20) {
        q[b + 3] = 1;
    }
    const auto y1 = dequantize(q, k);
    ggml_gauss8d_set_codebooks(nullptr, 0);
    bool ok = true;
    for (int64_t i = 0; i < k; ++i) {
        ok = ok && y1[i] == 2.0f*y0[i];
    }
    printf("%-52s %s\n", "codebook bank slot 1", ok ? "OK" : "FAIL");
    return ok ? 0 : 1;
}

int main() {
    ggml_backend_load_all();
    int fail = 0;
    fail += test_encoder();
    fail += test_bank_slot();
    for (size_t di = 0; di < ggml_backend_dev_count(); ++di) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(di);
        const std::string dn = ggml_backend_dev_name(dev);
        auto report = [&](const std::string & what, int rc, double err) {
            if (rc < 0) {
                printf("%-52s not supported\n", (what + " on " + dn).c_str());
                return 0;
            }
            if (err >= 0.0) {
                printf("%-52s %s (max rel. error %.2e)\n", (what + " on " + dn).c_str(), rc ? "FAIL" : "OK", err);
            } else {
                printf("%-52s %s\n", (what + " on " + dn).c_str(), rc ? "FAIL" : "OK");
            }
            return rc;
        };
        fail += report("get_rows (bit-exact)", test_get_rows(dev), -1.0);
        for (int64_t n : { 1, 3, 17, 64 }) {
            double err = 0.0;
            const int rc = test_mul_mat(dev, n, &err);
            fail += report("mul_mat n=" + std::to_string(n), rc, err);
        }
        for (int64_t nt : { 1, 5, 40 }) {
            double err = 0.0;
            const int rc = test_mul_mat_id(dev, nt, &err);
            fail += report("mul_mat_id tokens=" + std::to_string(nt), rc, err);
        }
    }
    printf("%s\n", fail ? "FAILED" : "ALL OK");
    return fail ? 1 : 0;
}
