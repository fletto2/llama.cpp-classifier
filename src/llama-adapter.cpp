#include "llama-adapter.h"
#include "llama-ext.h"

#include "llama-impl.h"
#include "llama-mmap.h"
#include "llama-model.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <random>
#include <cassert>
#include <cerrno>
#include <cstring>
#include <sstream>
#include <stdexcept>

// vec

ggml_tensor * llama_adapter_cvec::tensor_for(int il) const {
    if (il < 0 || il < layer_start || il > layer_end || (size_t) il >= tensors.size()) {
        return nullptr;
    }

    return tensors[il];
}

bool llama_adapter_cvec::needs_first(int il) const {
    return il >= 0 && (size_t) il < cuts.size() && cuts[il].dthr0 != nullptr;
}

ggml_tensor * llama_adapter_cvec::apply_to(ggml_context * ctx, ggml_tensor * cur, int  il, ggml_tensor * first) const {
    ggml_tensor * layer_dir = tensor_for(il);
    if (layer_dir != nullptr) {
        cur = ggml_add(ctx, cur, layer_dir);
    }

    if (il >= 0 && (size_t) il < cuts.size()) {
        const cut_layer & c = cuts[il];

        if (c.U != nullptr) {
            // threshold cut: a = U^T (h - mu); h -= U (a * (|a| < thr))
            ggml_tensor * a    = ggml_mul_mat(ctx, c.U, ggml_sub(ctx, cur, c.mu));
            ggml_tensor * over = ggml_sub(ctx, ggml_abs(ctx, a), c.thr);
            if (c.dthr0 != nullptr && first != nullptr && first->ne[1] == a->ne[1]) {
                // position-0 tokens use thr0 = thr + dthr0
                over = ggml_sub(ctx, over, ggml_mul(ctx, ggml_repeat(ctx, c.dthr0, a), first));
            }
            ggml_tensor * keep = ggml_step(ctx, ggml_neg(ctx, over));
            cur = ggml_sub(ctx, cur, ggml_mul_mat(ctx, c.Ut, ggml_mul(ctx, a, keep)));
        }

        if (c.cU != nullptr) {
            // directional clamp: a = cU^T (h - cmu); bound a to [cmin, cmax] per direction,
            // h += cUt ((clamp(a, cmin, cmax) - a) * cstr). clamp(a) = min(max(a, cmin), cmax)
            // via relu, so the bounds can be per-direction (ggml_clamp takes only scalars).
            ggml_tensor * a     = ggml_mul_mat(ctx, c.cU, ggml_sub(ctx, cur, c.cmu));
            ggml_tensor * amax  = ggml_add(ctx, a, ggml_relu(ctx, ggml_neg(ctx, ggml_sub(ctx, a, c.cmin))));
            ggml_tensor * aclip = ggml_sub(ctx, amax, ggml_relu(ctx, ggml_sub(ctx, amax, c.cmax)));
            ggml_tensor * delta = ggml_mul(ctx, ggml_sub(ctx, aclip, a), c.cstr);
            cur = ggml_add(ctx, cur, ggml_mul_mat(ctx, c.cUt, delta));
        }

        if (c.probe != nullptr) {
            // dynamic steer: g = probe . h; h += sigmoid(sharp (g - sthr)) * steer, per token
            ggml_tensor * g  = ggml_mul_mat(ctx, c.probe, cur);                         // [1, n_tokens]
            ggml_tensor * s  = ggml_sigmoid(ctx, ggml_scale(ctx, ggml_sub(ctx, g, c.sthr), c.sharp));
            ggml_tensor * sv = ggml_repeat(ctx, c.steer, cur);                          // [n_embd, n_tokens]
            ggml_tensor * sb = ggml_repeat(ctx, s, cur);                                // [n_embd, n_tokens]
            cur = ggml_add(ctx, cur, ggml_mul(ctx, sv, sb));
        }
    }

    return cur;
}

bool llama_adapter_cvec::set_cut(
        const llama_model & model,
        int32_t il,
        const float * U,
        const float * mu,
        const float * thr,
        int32_t n_embd,
        int32_t k) {
    const auto & hparams = model.hparams;

    if (U == nullptr) {
        cuts.clear();
        return true;
    }
    if (n_embd != (int) hparams.n_embd || il < 0 || il >= (int) hparams.n_layer() || k <= 0 || k > n_embd ||
            mu == nullptr || thr == nullptr) {
        LLAMA_LOG_ERROR("%s: invalid residual cut for layer %d (n_embd %d, k %d)\n", __func__, il, n_embd, k);
        return false;
    }
    if (cuts.empty()) {
        cuts.resize(hparams.n_layer());
    }

    ggml_init_params params = {
        /*.mem_size   =*/ 4*ggml_tensor_overhead(),
        /*.mem_buffer =*/ NULL,
        /*.no_alloc   =*/ true,
    };
    cut_layer c;
    c.ctx.reset(ggml_init(params));
    if (!c.ctx) {
        return false;
    }
    c.U   = ggml_new_tensor_2d(c.ctx.get(), GGML_TYPE_F32, n_embd, k);
    c.Ut  = ggml_new_tensor_2d(c.ctx.get(), GGML_TYPE_F32, k, n_embd);
    c.mu  = ggml_new_tensor_1d(c.ctx.get(), GGML_TYPE_F32, n_embd);
    c.thr = ggml_new_tensor_1d(c.ctx.get(), GGML_TYPE_F32, k);
    c.buft = model.select_buft(il);
    c.thr_host.assign(thr, thr + k);
    c.buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(c.ctx.get(), c.buft));
    if (!c.buf) {
        LLAMA_LOG_ERROR("%s: failed to allocate buffer for the residual cut\n", __func__);
        return false;
    }

    std::vector<float> ut((size_t) n_embd * k);
    for (int j = 0; j < k; j++) {
        for (int i = 0; i < n_embd; i++) {
            ut[(size_t) i * k + j] = U[(size_t) j * n_embd + i];
        }
    }
    ggml_backend_tensor_set(c.U,   U,         0, ggml_nbytes(c.U));
    ggml_backend_tensor_set(c.Ut,  ut.data(), 0, ggml_nbytes(c.Ut));
    ggml_backend_tensor_set(c.mu,  mu,        0, ggml_nbytes(c.mu));
    ggml_backend_tensor_set(c.thr, thr,       0, ggml_nbytes(c.thr));
    cuts[il] = std::move(c);

    return true;
}

bool llama_adapter_cvec::set_cut_first(int32_t il, const float * thr0, int32_t k) {
    if (il < 0 || (size_t) il >= cuts.size() || cuts[il].U == nullptr || k != (int32_t) cuts[il].thr_host.size()) {
        LLAMA_LOG_ERROR("%s: layer %d has no residual cut with %d directions\n", __func__, il, k);
        return false;
    }
    cut_layer & c = cuts[il];
    c.dthr0 = nullptr;
    c.buf0.reset();
    c.ctx0.reset();
    if (thr0 == nullptr) {
        return true;
    }
    ggml_init_params params = {
        /*.mem_size   =*/ ggml_tensor_overhead(),
        /*.mem_buffer =*/ NULL,
        /*.no_alloc   =*/ true,
    };
    c.ctx0.reset(ggml_init(params));
    if (!c.ctx0) {
        return false;
    }
    ggml_tensor * t = ggml_new_tensor_1d(c.ctx0.get(), GGML_TYPE_F32, k);
    c.buf0.reset(ggml_backend_alloc_ctx_tensors_from_buft(c.ctx0.get(), c.buft));
    if (!c.buf0) {
        return false;
    }
    std::vector<float> d(k);
    for (int j = 0; j < k; j++) {
        d[j] = thr0[j] - c.thr_host[j];
    }
    ggml_backend_tensor_set(t, d.data(), 0, ggml_nbytes(t));
    c.dthr0 = t;

    return true;
}

bool llama_adapter_cvec::set_clamp(
        const llama_model & model,
        int32_t il,
        const float * U,
        const float * mu,
        const float * cmin,
        const float * cmax,
        const float * cstr,
        int32_t n_embd,
        int32_t k) {
    const auto & hparams = model.hparams;

    if (U == nullptr) {
        for (auto & c : cuts) {
            c.cU = c.cUt = c.cmu = c.cmin = c.cmax = c.cstr = nullptr;
            c.bufc.reset();
            c.ctxc.reset();
        }
        return true;
    }
    if (n_embd != (int) hparams.n_embd || il < 0 || il >= (int) hparams.n_layer() || k <= 0 || k > n_embd ||
            mu == nullptr || cmin == nullptr || cmax == nullptr || cstr == nullptr) {
        LLAMA_LOG_ERROR("%s: invalid residual clamp for layer %d (n_embd %d, k %d)\n", __func__, il, n_embd, k);
        return false;
    }
    if (cuts.empty()) {
        cuts.resize(hparams.n_layer());
    }

    ggml_init_params params = {
        /*.mem_size   =*/ 6*ggml_tensor_overhead(),
        /*.mem_buffer =*/ NULL,
        /*.no_alloc   =*/ true,
    };
    cut_layer & c = cuts[il];
    c.bufc.reset();
    c.ctxc.reset();
    c.ctxc.reset(ggml_init(params));
    if (!c.ctxc) {
        return false;
    }
    ggml_context * cx = c.ctxc.get();
    ggml_tensor * cU   = ggml_new_tensor_2d(cx, GGML_TYPE_F32, n_embd, k);
    ggml_tensor * cUt  = ggml_new_tensor_2d(cx, GGML_TYPE_F32, k, n_embd);
    ggml_tensor * cmu  = ggml_new_tensor_1d(cx, GGML_TYPE_F32, n_embd);
    ggml_tensor * cmn  = ggml_new_tensor_1d(cx, GGML_TYPE_F32, k);
    ggml_tensor * cmx  = ggml_new_tensor_1d(cx, GGML_TYPE_F32, k);
    ggml_tensor * cst  = ggml_new_tensor_1d(cx, GGML_TYPE_F32, k);
    if (c.buft == nullptr) {
        c.buft = model.select_buft(il);
    }
    c.bufc.reset(ggml_backend_alloc_ctx_tensors_from_buft(cx, c.buft));
    if (!c.bufc) {
        LLAMA_LOG_ERROR("%s: failed to allocate buffer for the residual clamp\n", __func__);
        c.ctxc.reset();
        return false;
    }

    std::vector<float> ut((size_t) n_embd * k);
    for (int j = 0; j < k; j++) {
        for (int i = 0; i < n_embd; i++) {
            ut[(size_t) i * k + j] = U[(size_t) j * n_embd + i];
        }
    }
    ggml_backend_tensor_set(cU,  U,         0, ggml_nbytes(cU));
    ggml_backend_tensor_set(cUt, ut.data(), 0, ggml_nbytes(cUt));
    ggml_backend_tensor_set(cmu, mu,        0, ggml_nbytes(cmu));
    ggml_backend_tensor_set(cmn, cmin,      0, ggml_nbytes(cmn));
    ggml_backend_tensor_set(cmx, cmax,      0, ggml_nbytes(cmx));
    ggml_backend_tensor_set(cst, cstr,      0, ggml_nbytes(cst));
    c.cU = cU; c.cUt = cUt; c.cmu = cmu; c.cmin = cmn; c.cmax = cmx; c.cstr = cst;

    return true;
}

bool llama_adapter_cvec::set_dyn(
        const llama_model & model,
        int32_t il,
        const float * probe,
        const float * steer,
        float sharp,
        float sthr,
        int32_t n_embd) {
    const auto & hparams = model.hparams;

    if (probe == nullptr) {
        for (auto & c : cuts) {
            c.probe = c.steer = c.sthr = nullptr;
            c.bufd.reset();
            c.ctxd.reset();
        }
        return true;
    }
    if (n_embd != (int) hparams.n_embd || il < 0 || il >= (int) hparams.n_layer() || steer == nullptr) {
        LLAMA_LOG_ERROR("%s: invalid dynamic steer for layer %d (n_embd %d)\n", __func__, il, n_embd);
        return false;
    }
    if (cuts.empty()) {
        cuts.resize(hparams.n_layer());
    }

    ggml_init_params params = {
        /*.mem_size   =*/ 3*ggml_tensor_overhead(),
        /*.mem_buffer =*/ NULL,
        /*.no_alloc   =*/ true,
    };
    cut_layer & c = cuts[il];
    c.bufd.reset();
    c.ctxd.reset();
    c.ctxd.reset(ggml_init(params));
    if (!c.ctxd) {
        return false;
    }
    ggml_context * cx = c.ctxd.get();
    ggml_tensor * pr = ggml_new_tensor_2d(cx, GGML_TYPE_F32, n_embd, 1);
    ggml_tensor * sv = ggml_new_tensor_1d(cx, GGML_TYPE_F32, n_embd);
    ggml_tensor * st = ggml_new_tensor_1d(cx, GGML_TYPE_F32, 1);
    if (c.buft == nullptr) {
        c.buft = model.select_buft(il);
    }
    c.bufd.reset(ggml_backend_alloc_ctx_tensors_from_buft(cx, c.buft));
    if (!c.bufd) {
        LLAMA_LOG_ERROR("%s: failed to allocate buffer for the dynamic steer\n", __func__);
        c.ctxd.reset();
        return false;
    }
    ggml_backend_tensor_set(pr, probe, 0, ggml_nbytes(pr));
    ggml_backend_tensor_set(sv, steer, 0, ggml_nbytes(sv));
    ggml_backend_tensor_set(st, &sthr, 0, ggml_nbytes(st));
    c.probe = pr; c.steer = sv; c.sthr = st; c.sharp = sharp;

    return true;
}

bool llama_adapter_cvec::init(const llama_model & model) {
    const auto & hparams = model.hparams;

    GGML_ASSERT(tensors.empty());
    GGML_ASSERT(ctxs.empty());
    GGML_ASSERT(bufs.empty());

    // create a context for each buffer type
    std::map<ggml_backend_buffer_type_t, ggml_context *> ctx_map;
    auto ctx_for_buft = [&](ggml_backend_buffer_type_t buft) -> ggml_context * {
        auto it = ctx_map.find(buft);
        if (it == ctx_map.end()) {
            ggml_init_params params = {
                /*.mem_size   =*/ hparams.n_layer()*ggml_tensor_overhead(),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };

            ggml_context * ctx = ggml_init(params);
            if (!ctx) {
                return nullptr;
            }

            ctx_map[buft] = ctx;
            ctxs.emplace_back(ctx);

            return ctx;
        }

        return it->second;
    };

    // make tensors
    tensors.reserve(hparams.n_layer());
    tensors.push_back(nullptr); // there's never a tensor for layer 0
    for (size_t il = 1; il < hparams.n_layer(); il++) {
        ggml_backend_buffer_type_t buft = model.select_buft(il);
        ggml_context * ctx = ctx_for_buft(buft);
        if (!ctx) {
            LLAMA_LOG_ERROR("%s: failed to allocate context for control vector\n", __func__);
            return false;
        }
        ggml_tensor * tensor = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hparams.n_embd);
        tensors.push_back(tensor);
    }

    // allocate tensors / buffers and zero
    bufs.reserve(ctx_map.size());
    for (auto it : ctx_map) {
        ggml_backend_buffer_type_t buft = it.first;
        ggml_context * ctx = it.second;
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
        if (!buf) {
            LLAMA_LOG_ERROR("%s: failed to allocate buffer for control vector\n", __func__);
            return false;
        }
        ggml_backend_buffer_clear(buf, 0);
        bufs.emplace_back(buf);
    }

    return true;
}

bool llama_adapter_cvec::apply(
        const llama_model & model,
        const float * data,
        size_t len,
        int32_t n_embd,
        int32_t il_start,
        int32_t il_end) {
    const auto & hparams = model.hparams;

    if (data == nullptr) {
        // disable the current control vector (but leave allocated for later)
        layer_start = -1;
        layer_end   = -1;
        return true;
    }

    if (n_embd != (int) hparams.n_embd) {
        LLAMA_LOG_ERROR("%s: control vector n_embd does not match model\n", __func__);
        return false;
    }

    if (tensors.empty()) {
        if (!init(model)) {
            return false;
        }
    }

    layer_start = il_start;
    layer_end   = il_end;

    for (size_t il = 1; il < hparams.n_layer(); il++) {
        assert(tensors[il] != nullptr);

        const size_t off = n_embd * (il - 1); // buffer doesn't have data for layer 0, since it's never present
        if (off + n_embd <= len) {
            ggml_backend_tensor_set(tensors[il], data + off, 0, n_embd * ggml_element_size(tensors[il]));
        }
    }

    return true;
}

// lora

llama_adapter_lora_weight * llama_adapter_lora::get_weight(ggml_tensor * w) {
    const std::string name(w->name);

    const auto pos = ab_map.find(name);
    if (pos != ab_map.end()) {
        return &pos->second;
    }

    return nullptr;
}

// buffer type for the LoRA tensors of a model weight: the weight's own, except for extra buffer types
// of the CPU (i.e. bufts for repacking), for which the plain CPU buffer type is used
// TODO: a more general solution for non-CPU extra buft should be implemented in the future
//       ref: https://github.com/ggml-org/llama.cpp/pull/12593#pullrequestreview-2718659948
static ggml_backend_buffer_type_t llama_adapter_lora_buft(const ggml_tensor * model_tensor) {
    auto * buft = ggml_backend_buffer_get_type(model_tensor->buffer);

    auto * cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (!cpu_dev) {
        throw std::runtime_error(format("%s: no CPU backend found", __func__));
    }
    auto * cpu_reg = ggml_backend_dev_backend_reg(cpu_dev);

    auto ggml_backend_dev_get_extra_bufts_fn = (ggml_backend_dev_get_extra_bufts_t)
        ggml_backend_reg_get_proc_address(cpu_reg, "ggml_backend_dev_get_extra_bufts");

    if (ggml_backend_dev_get_extra_bufts_fn) {
        ggml_backend_buffer_type_t * extra_bufts = ggml_backend_dev_get_extra_bufts_fn(cpu_dev);
        while (extra_bufts && *extra_bufts) {
            if (*extra_bufts == buft) {
                LLAMA_LOG_WARN("%s: lora for '%s' cannot use buft '%s', fallback to CPU\n", __func__, model_tensor->name, ggml_backend_buft_name(buft));
                return ggml_backend_dev_buffer_type(cpu_dev);
            }
            ++extra_bufts;
        }
    }

    return buft;
}

static void llama_adapter_lora_init_impl(llama_model & model, FILE * file, llama_adapter_lora & adapter) {
    ggml_context * ctx_init;
    gguf_init_params meta_gguf_params = {
        /* .no_alloc = */ true,
        /* .ctx      = */ &ctx_init,
    };

    gguf_context_ptr ctx_gguf { gguf_init_from_file_ptr(file, meta_gguf_params) };
    if (!ctx_gguf) {
        throw std::runtime_error("failed to load lora adapter from file");
    }

    ggml_context_ptr ctx { ctx_init };

    // must come after gguf_init_from_file_ptr, the llama_file constructor moves the file position
    llama_file gguf_file(file);

    // check metadata
    {
        const gguf_context * gguf_ctx = ctx_gguf.get();

        LLAMA_LOG_INFO("%s: Dumping metadata keys/values.\n", __func__);

        // get metadata as string
        for (int i = 0; i < gguf_get_n_kv(gguf_ctx); i++) {
            gguf_type type = gguf_get_kv_type(gguf_ctx, i);
            const std::string type_name =
                type == GGUF_TYPE_ARRAY
                ? format("%s[%s,%zu]", gguf_type_name(type), gguf_type_name(gguf_get_arr_type(gguf_ctx, i)), gguf_get_arr_n(gguf_ctx, i))
                : gguf_type_name(type);
            const char * name = gguf_get_key(gguf_ctx, i);
            const size_t MAX_VALUE_LEN = 40;
            const std::string value = gguf_kv_to_str(gguf_ctx, i, MAX_VALUE_LEN);

            if (type != GGUF_TYPE_ARRAY) {
                adapter.gguf_kv.emplace(name, value);
            }

            std::string print_value = value.size() > MAX_VALUE_LEN ? format("%s...", value.substr(0, MAX_VALUE_LEN - 3).c_str()) : value;
            replace_all(print_value, "\n", "\\n");

            LLAMA_LOG_INFO("%s: - kv %3d: %42s %-16s = %s\n", __func__, i, name, type_name.c_str(), print_value.c_str());
        }

        auto get_kv_str = [&](const std::string & key) -> std::string {
            int id = gguf_find_key(gguf_ctx, key.c_str());
            return id < 0 ? "" : std::string(gguf_get_val_str(gguf_ctx, id));
        };
        auto get_kv_f32 = [&](const std::string & key) -> float {
            int id = gguf_find_key(gguf_ctx, key.c_str());
            return id < 0 ? 0.0f : gguf_get_val_f32(gguf_ctx, id);
        };
        LLM_KV llm_kv = LLM_KV(LLM_ARCH_UNKNOWN);

        auto general_type = get_kv_str(llm_kv(LLM_KV_GENERAL_TYPE));
        if (general_type != "adapter") {
            throw std::runtime_error("expect general.type to be 'adapter', but got: " + general_type);
        }

        auto general_arch_str = get_kv_str(llm_kv(LLM_KV_GENERAL_ARCHITECTURE));
        auto general_arch = llm_arch_from_string(general_arch_str);
        if (general_arch != model.arch) {
            throw std::runtime_error("model arch and LoRA arch mismatch");
        }

        auto adapter_type = get_kv_str(llm_kv(LLM_KV_ADAPTER_TYPE));
        if (adapter_type != "lora") {
            throw std::runtime_error("expect adapter.type to be 'lora', but got: " + adapter_type);
        }

        adapter.alpha = get_kv_f32(llm_kv(LLM_KV_ADAPTER_LORA_ALPHA));

        // parse alora invocation sequence vector
        const auto & key = llm_kv(LLM_KV_ADAPTER_ALORA_INVOCATION_TOKENS);
        const int kid = gguf_find_key(ctx_gguf.get(), key.c_str());
        if (kid >= 0) {
            if (gguf_get_kv_type(ctx_gguf.get(), kid) != GGUF_TYPE_ARRAY) {
                throw std::runtime_error("invalid gguf type for " + key);
            }
            const auto arr_type = gguf_get_arr_type(ctx_gguf.get(), kid);
            if (arr_type != GGUF_TYPE_UINT32) {
                throw std::runtime_error("invalid gguf element type for " + key);
            }
            const size_t seq_len = gguf_get_arr_n(ctx_gguf.get(), kid);
            const void * data = gguf_get_arr_data(ctx_gguf.get(), kid);
            adapter.alora_invocation_tokens.resize(seq_len);
            std::copy(
                (const llama_token *)data,
                (const llama_token *)data + seq_len,
                adapter.alora_invocation_tokens.begin());
        }
    }

    int n_tensors = gguf_get_n_tensors(ctx_gguf.get());

    // contexts for each buffer type
    std::map<ggml_backend_buffer_type_t, ggml_context *> ctx_map;
    auto ctx_for_buft = [&](ggml_backend_buffer_type_t buft) -> ggml_context * {
        auto it = ctx_map.find(buft);
        if (it == ctx_map.end()) {
            // add a new context
            ggml_init_params params = {
                /*.mem_size   =*/ n_tensors*ggml_tensor_overhead(),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };
            ggml_context * buft_ctx = ggml_init(params);
            if (!buft_ctx) {
                return nullptr;
            }
            ctx_map[buft] = buft_ctx;
            adapter.ctxs.emplace_back(buft_ctx);
            return buft_ctx;
        };
        return it->second;
    };

    // bundle lora_a and lora_b into pairs
    std::map<std::string, llama_adapter_lora_weight> ab_map;
    auto str_endswith = [](const std::string & str, const std::string & suffix) {
        return str.size() >= suffix.size() && str.compare(str.size()-suffix.size(), suffix.size(), suffix) == 0;
    };

    for (ggml_tensor * cur = ggml_get_first_tensor(ctx.get()); cur; cur = ggml_get_next_tensor(ctx.get(), cur)) {
        std::string name(cur->name);
        if (str_endswith(name, ".lora_a")) {
            replace_all(name, ".lora_a", "");
            if (ab_map.find(name) == ab_map.end()) {
                ab_map[name] = llama_adapter_lora_weight(cur, nullptr);
            } else {
                ab_map[name].a = cur;
            }
        } else if (str_endswith(name, ".lora_b")) {
            replace_all(name, ".lora_b", "");
            if (ab_map.find(name) == ab_map.end()) {
                ab_map[name] = llama_adapter_lora_weight(nullptr, cur);
            } else {
                ab_map[name].b = cur;
            }
        } else if (str_endswith(name, "_norm.weight")) {
            // TODO: add support for norm vector
            // for now, we don't really care because most adapters still work fine without it
            continue;
        } else {
            throw std::runtime_error("LoRA tensor '" + name + "' has unexpected suffix");
        }
    }

    // Some converters fuse two weights that read the same input into one (Qwen3.5/3.6 family: attn_qkv + attn_gate
    // -> attn_qkv_gate, ssm_beta + ssm_alpha -> ssm_beta_alpha, rows [first | second]), but adapters keep the parts.
    // When the base has only the fused weight, build one exact LoRA pair for it on the host:
    //   A = [A1; A2] (rank r1 + r2), B = diag(B1 * R/r1, B2 * R/r2), R = r1 + r2,
    // the B blocks scaled so that get_scale()'s alpha / R gives each part its own alpha / r_i.
    // A part missing from the adapter gets zero rows in B and no rank.
    struct fused_lora_data {
        int64_t n_in = 0, rank = 0, n_out = 0;
        std::vector<float> a; // [rank][n_in]
        std::vector<float> b; // [n_out][rank]
    };
    std::map<std::string, fused_lora_data> fused_data;
    {
        static const std::pair<const char *, std::pair<const char *, const char *>> shared_input_merges[] = {
            { "attn_qkv_gate.weight",  { "attn_qkv.weight", "attn_gate.weight"  } },
            { "ssm_beta_alpha.weight", { "ssm_beta.weight", "ssm_alpha.weight"  } },
        };
        auto read_f32 = [&](const ggml_tensor * t) {
            const size_t offs = gguf_get_data_offset(ctx_gguf.get()) + gguf_get_tensor_offset(ctx_gguf.get(), gguf_find_tensor(ctx_gguf.get(), t->name));
            const size_t size = ggml_nbytes(t);
            if (offs + size < offs || offs + size > gguf_file.size()) {
                throw std::runtime_error(format("LoRA tensor '%s' data is not within the file bounds, file is corrupted or incomplete", t->name));
            }
            const auto * traits = ggml_get_type_traits(t->type);
            if (t->type != GGML_TYPE_F32 && !traits->to_float) {
                throw std::runtime_error(format("LoRA tensor '%s' has type %s, which cannot be fused", t->name, ggml_type_name(t->type)));
            }
            std::vector<uint8_t> raw(size);
            gguf_file.seek(offs, SEEK_SET);
            gguf_file.read_raw(raw.data(), size);
            std::vector<float> out(ggml_nelements(t));
            if (t->type == GGML_TYPE_F32) {
                memcpy(out.data(), raw.data(), size);
            } else {
                traits->to_float(raw.data(), out.data(), ggml_nelements(t));
            }
            return out;
        };
        std::vector<std::string> unmatched;
        for (const auto & it : ab_map) {
            if (!model.get_tensor(it.first.c_str())) {
                unmatched.push_back(it.first);
            }
        }
        for (const std::string & name : unmatched) {
            if (ab_map.find(name) == ab_map.end()) {
                continue; // consumed as the other half of an earlier merge
            }
            for (const auto & m : shared_input_merges) {
                const char * parts[2] = { m.second.first, m.second.second };
                int idx = str_endswith(name, std::string(".") + parts[0]) ? 0 : str_endswith(name, std::string(".") + parts[1]) ? 1 : -1;
                if (idx < 0) {
                    continue;
                }
                const std::string prefix = name.substr(0, name.size() - strlen(parts[idx]));
                const std::string merged = prefix + m.first;
                const ggml_tensor * mt = model.get_tensor(merged.c_str());
                if (!mt) {
                    break; // the base has neither layout: the usual error below
                }
                const std::string part_names[2] = { prefix + parts[0], prefix + parts[1] };
                const llama_adapter_lora_weight * pw[2] = { nullptr, nullptr };
                for (int i = 0; i < 2; ++i) {
                    auto pit = ab_map.find(part_names[i]);
                    if (pit != ab_map.end()) {
                        if (!pit->second.a || !pit->second.b) {
                            throw std::runtime_error("LoRA tensor pair for '" + part_names[i] + "' is missing one component");
                        }
                        if (model.get_tensor(part_names[i].c_str())) {
                            throw std::runtime_error("base model has both '" + merged + "' and '" + part_names[i] + "'");
                        }
                        pw[i] = &pit->second;
                    }
                }
                fused_lora_data fd;
                fd.n_in  = mt->ne[0];
                fd.n_out = mt->ne[1];
                if (mt->ne[2] != 1) {
                    throw std::runtime_error("cannot fuse LoRA parts into expert tensor '" + merged + "'");
                }
                int64_t out_i[2] = { 0, 0 };
                for (int i = 0; i < 2; ++i) {
                    if (pw[i]) {
                        const ggml_tensor * a = pw[i]->a;
                        const ggml_tensor * b = pw[i]->b;
                        if (a->ne[0] != fd.n_in || a->ne[1] != b->ne[0] || a->ne[2] != 1 || b->ne[2] != 1) {
                            throw std::runtime_error("tensor '" + part_names[i] + "' has incorrect shape for fusing into '" + merged + "'");
                        }
                        out_i[i] = b->ne[1];
                        fd.rank += a->ne[1];
                    }
                }
                // a part the adapter lacks takes the rows the other one leaves
                for (int i = 0; i < 2; ++i) {
                    if (!pw[i]) {
                        out_i[i] = fd.n_out - out_i[1 - i];
                    }
                }
                if (out_i[0] + out_i[1] != fd.n_out || out_i[0] < 0 || out_i[1] < 0) {
                    throw std::runtime_error("LoRA parts of '" + merged + "' do not add up to its rows (hint: maybe wrong base model?)");
                }
                fd.a.assign(fd.rank * fd.n_in, 0.0f);
                fd.b.assign(fd.n_out * fd.rank, 0.0f);
                int64_t r0 = 0, row0 = 0;
                for (int i = 0; i < 2; ++i) {
                    if (pw[i]) {
                        const int64_t r = pw[i]->a->ne[1];
                        const std::vector<float> a = read_f32(pw[i]->a);
                        const std::vector<float> b = read_f32(pw[i]->b);
                        memcpy(fd.a.data() + r0 * fd.n_in, a.data(), a.size() * sizeof(float));
                        const float s = (float) fd.rank / (float) r;
                        for (int64_t row = 0; row < out_i[i]; ++row) {
                            for (int64_t k = 0; k < r; ++k) {
                                fd.b[(row0 + row) * fd.rank + r0 + k] = b[row * r + k] * s;
                            }
                        }
                        r0 += r;
                        ab_map.erase(part_names[i]);
                    }
                    row0 += out_i[i];
                }
                LLAMA_LOG_INFO("%s: fused LoRA for '%s' and '%s' into '%s' (rank %lld)\n", __func__,
                        part_names[0].c_str(), part_names[1].c_str(), merged.c_str(), (long long) fd.rank);
                fused_data[merged] = std::move(fd);
                break;
            }
        }
    }

    // add tensors
    for (auto & it : fused_data) {
        const std::string & name = it.first;
        const fused_lora_data & fd = it.second;
        const auto * model_tensor = model.get_tensor(name.c_str());
        if (model.hdmd.inverse_blocks.count(name)) {
            throw std::runtime_error("LoRA tensor '" + name + "' targets a prism.hadamard latent lookup table, which is not supported");
        }
        ggml_context * dev_ctx = ctx_for_buft(llama_adapter_lora_buft(model_tensor));
        ggml_tensor * tensor_a = ggml_new_tensor_2d(dev_ctx, GGML_TYPE_F32, fd.n_in, fd.rank);
        ggml_tensor * tensor_b = ggml_new_tensor_2d(dev_ctx, GGML_TYPE_F32, fd.rank, fd.n_out);
        ggml_format_name(tensor_a, "%s.lora_a", name.c_str());
        ggml_format_name(tensor_b, "%s.lora_b", name.c_str());
        adapter.ab_map[name] = llama_adapter_lora_weight(tensor_a, tensor_b);
    }
    for (auto & it : ab_map) {
        const std::string & name = it.first;
        llama_adapter_lora_weight & w = it.second;
        bool is_token_embd = str_endswith(name, "token_embd.weight");

        if (!w.a || !w.b) {
            throw std::runtime_error("LoRA tensor pair for '" + name + "' is missing one component");
        }

        // device buft and device ctx
        const auto * model_tensor = model.get_tensor(name.c_str());
        if (!model_tensor) {
            throw std::runtime_error("LoRA tensor '" + name + "' does not exist in base model (hint: maybe wrong base model?)");
        }
        // build_lora_mm feeds a folded weight's LoRA delta the primal input, so folded matmul weights are fine;
        // a latent lookup table (token_embd, also the head when the output is tied) stores rotated rows, refuse it
        if (model.hdmd.inverse_blocks.count(name)) {
            throw std::runtime_error("LoRA tensor '" + name + "' targets a prism.hadamard latent lookup table, which is not supported");
        }

        auto * buft = llama_adapter_lora_buft(model_tensor);

        LLAMA_LOG_DEBUG("%s: lora for '%s' -> '%s'\n", __func__, model_tensor->name, ggml_backend_buft_name(buft));

        ggml_context * dev_ctx = ctx_for_buft(buft);
        // validate tensor shape
        if (is_token_embd) {
            // expect B to be non-transposed, A and B are flipped; see llm_build_inp_embd()
            if (model_tensor->ne[0] != w.b->ne[1] || model_tensor->ne[1] != w.a->ne[1]) {
                throw std::runtime_error("tensor '" + name + "' has incorrect shape (hint: maybe wrong base model?)");
            }
        } else {
            if (model_tensor->ne[0] != w.a->ne[0] || model_tensor->ne[1] != w.b->ne[1]) {
                throw std::runtime_error("tensor '" + name + "' has incorrect shape (hint: maybe wrong base model?)");
            }
            if (w.a->ne[1] != w.b->ne[0]) {
                throw std::runtime_error("lora_a tensor is not transposed (hint: adapter from \"finetune\" example is no longer supported)");
            }
            // the expert ids of the base tensor are reused for the lora tensors, see build_lora_mm_id()
            if (model_tensor->ne[2] != w.a->ne[2] || model_tensor->ne[2] != w.b->ne[2]) {
                throw std::runtime_error("tensor '" + name + "' has incorrect expert count (hint: maybe wrong base model?)");
            }
        }

        // save tensor to adapter
        ggml_tensor * tensor_a = ggml_dup_tensor(dev_ctx, w.a);
        ggml_tensor * tensor_b = ggml_dup_tensor(dev_ctx, w.b);
        ggml_set_name(tensor_a, w.a->name);
        ggml_set_name(tensor_b, w.b->name);
        adapter.ab_map[name] = llama_adapter_lora_weight(tensor_a, tensor_b);
    }

    // allocate tensors / buffers and zero
    {
        adapter.ctxs.reserve(ctx_map.size());
        adapter.bufs.reserve(ctx_map.size());
        for (auto & it : ctx_map) {
            ggml_backend_buffer_type_t buft = it.first;
            ggml_context * ctx_dev = it.second;
            ggml_backend_buffer_ptr buf { ggml_backend_alloc_ctx_tensors_from_buft(ctx_dev, buft) };
            if (!buf) {
                throw std::runtime_error("failed to allocate buffer for lora adapter\n");
            }
            LLAMA_LOG_INFO("%s: %10s LoRA buffer size = %8.2f MiB\n", __func__, ggml_backend_buffer_name(buf.get()), ggml_backend_buffer_get_size(buf.get())/1024.0/1024.0);
            adapter.bufs.emplace_back(std::move(buf));
        }
    }

    // set tensor data
    {
        std::vector<uint8_t> read_buf;
        auto set_tensor = [&](ggml_tensor * orig, ggml_tensor * dev) {
            const size_t offs = gguf_get_data_offset(ctx_gguf.get()) + gguf_get_tensor_offset(ctx_gguf.get(), gguf_find_tensor(ctx_gguf.get(), orig->name));
            const size_t size = ggml_nbytes(orig);
            if (offs + size < offs || offs + size > gguf_file.size()) {
                throw std::runtime_error(format("LoRA tensor '%s' data is not within the file bounds, file is corrupted or incomplete", orig->name));
            }
            read_buf.resize(size);
            gguf_file.seek(offs, SEEK_SET);
            gguf_file.read_raw(read_buf.data(), size);
            ggml_backend_tensor_set(dev, read_buf.data(), 0, size);
        };
        for (auto & it : adapter.ab_map) {
            auto dev = it.second;
            auto fit = fused_data.find(it.first);
            if (fit != fused_data.end()) {
                ggml_backend_tensor_set(dev.a, fit->second.a.data(), 0, ggml_nbytes(dev.a));
                ggml_backend_tensor_set(dev.b, fit->second.b.data(), 0, ggml_nbytes(dev.b));
                continue;
            }
            auto orig = ab_map[it.first];
            set_tensor(orig.a, dev.a);
            set_tensor(orig.b, dev.b);
        }
    }

    // register adapter with model
    model.loras.insert(&adapter);

    LLAMA_LOG_INFO("%s: loaded %zu tensors from lora file\n", __func__, adapter.ab_map.size()*2);
}

llama_adapter_lora * llama_adapter_lora_init(llama_model * model, const char * path_lora) {
    LLAMA_LOG_INFO("%s: loading lora adapter from '%s' ...\n", __func__, path_lora);

    FILE * file = ggml_fopen(path_lora, "rb");
    if (!file) {
        LLAMA_LOG_ERROR("%s: failed to open '%s': %s\n", __func__, path_lora, strerror(errno));
        return nullptr;
    }

    llama_adapter_lora * adapter = llama_adapter_lora_init_from_file_ptr(model, file);
    fclose(file);

    return adapter;
}

llama_adapter_lora * llama_adapter_lora_init_from_file_ptr(llama_model * model, FILE * file) {
    if (!file) {
        LLAMA_LOG_ERROR("%s: file is NULL\n", __func__);
        return nullptr;
    }

    llama_adapter_lora * adapter = new llama_adapter_lora(model);

    try {
        llama_adapter_lora_init_impl(*model, file, *adapter);
        return adapter;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: failed to apply lora adapter: %s\n", __func__, err.what());

        delete adapter;
    }

    return nullptr;
}

int32_t llama_adapter_meta_val_str(const llama_adapter_lora * adapter, const char * key, char * buf, size_t buf_size) {
    const auto & it = adapter->gguf_kv.find(key);
    if (it == adapter->gguf_kv.end()) {
        if (buf_size > 0) {
            buf[0] = '\0';
        }
        return -1;
    }
    return snprintf(buf, buf_size, "%s", it->second.c_str());
}

int32_t llama_adapter_meta_count(const llama_adapter_lora * adapter) {
    return (int)adapter->gguf_kv.size();
}

int32_t llama_adapter_meta_key_by_index(const llama_adapter_lora * adapter, int i, char * buf, size_t buf_size) {
    if (i < 0 || i >= (int)adapter->gguf_kv.size()) {
        if (buf_size > 0) {
            buf[0] = '\0';
        }
        return -1;
    }
    auto it = adapter->gguf_kv.begin();
    std::advance(it, i);
    return snprintf(buf, buf_size, "%s", it->first.c_str());
}

int32_t llama_adapter_meta_val_str_by_index(const llama_adapter_lora * adapter, int32_t i, char * buf, size_t buf_size) {
    if (i < 0 || i >= (int)adapter->gguf_kv.size()) {
        if (buf_size > 0) {
            buf[0] = '\0';
        }
        return -1;
    }
    auto it = adapter->gguf_kv.begin();
    std::advance(it, i);
    return snprintf(buf, buf_size, "%s", it->second.c_str());
}

void llama_adapter_lora_free(llama_adapter_lora * adapter) {
    if (adapter == nullptr) {
        return;
    }

    if (adapter->model != nullptr) {
        adapter->model->loras.erase(adapter);
        adapter->model = nullptr;
    }

    delete adapter;
}

uint64_t llama_adapter_get_alora_n_invocation_tokens(const struct llama_adapter_lora * adapter) {
    if (!adapter) {
        return 0;
    }
    return adapter->alora_invocation_tokens.size();
}

const llama_token * llama_adapter_get_alora_invocation_tokens(const llama_adapter_lora * adapter) {
    GGML_ASSERT(adapter);
    return adapter->alora_invocation_tokens.data();
}

//
// LoRA training
//

llama_adapter_lora * llama_adapter_lora_init_trainable(llama_model * model, llama_adapter_lora_train_params params) {
    if (!model || params.rank <= 0) {
        LLAMA_LOG_ERROR("%s: a model and rank > 0 are required\n", __func__);
        return nullptr;
    }

    std::vector<std::string> targets;
    {
        std::stringstream ss(params.targets ? params.targets : "attn_q,attn_k,attn_v,attn_output,ffn_gate,ffn_up,ffn_down");
        std::string t;
        while (std::getline(ss, t, ',')) {
            if (!t.empty()) {
                targets.push_back(t);
            }
        }
    }

    llama_adapter_lora * adapter = new llama_adapter_lora(model);

    try {
        adapter->alpha = params.alpha > 0.0f ? params.alpha : (float) params.rank;

        std::map<ggml_backend_buffer_type_t, ggml_context *> ctx_map;
        auto ctx_for_buft = [&](ggml_backend_buffer_type_t buft) -> ggml_context * {
            auto it = ctx_map.find(buft);
            if (it != ctx_map.end()) {
                return it->second;
            }
            ggml_init_params ip = {
                /*.mem_size   =*/ 2*model->tensors_by_name.size()*ggml_tensor_overhead(),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };
            ggml_context * buft_ctx = ggml_init(ip);
            if (!buft_ctx) {
                throw std::runtime_error("failed to create ggml context");
            }
            ctx_map[buft] = buft_ctx;
            adapter->ctxs.emplace_back(buft_ctx);
            return buft_ctx;
        };

        // in model order, so that the initialisation is deterministic
        std::vector<std::string> names;
        for (const auto & it : model->tensors_by_name) {
            const std::string & name = it.first;
            const ggml_tensor * w = it.second;
            if (ggml_n_dims(w) != 2 || name.rfind("blk.", 0) != 0) {
                continue;
            }
            const size_t p = name.find('.', 4);
            if (p == std::string::npos) {
                continue;
            }
            const std::string rest = name.substr(p + 1);
            if (std::none_of(targets.begin(), targets.end(), [&](const std::string & t) { return rest == t + ".weight"; })) {
                continue;
            }

            ggml_context * ctx = ctx_for_buft(llama_adapter_lora_buft(w));
            ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, w->ne[0], params.rank);
            ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, params.rank, w->ne[1]);
            ggml_format_name(a, "%s.lora_a", name.c_str());
            ggml_format_name(b, "%s.lora_b", name.c_str());
            adapter->ab_map[name] = llama_adapter_lora_weight(a, b);
            names.push_back(name);
        }
        if (names.empty()) {
            throw std::runtime_error("no model weight matches the LoRA targets");
        }

        size_t n_bytes = 0;
        for (auto & it : ctx_map) {
            ggml_backend_buffer_ptr buf { ggml_backend_alloc_ctx_tensors_from_buft(it.second, it.first) };
            if (!buf) {
                throw std::runtime_error("failed to allocate buffer for lora adapter");
            }
            ggml_backend_buffer_clear(buf.get(), 0); // B = 0
            n_bytes += ggml_backend_buffer_get_size(buf.get());
            adapter->bufs.emplace_back(std::move(buf));
        }

        // A: kaiming-uniform with a = sqrt(5) as in PEFT, i.e. uniform in +-1/sqrt(n_in)
        std::mt19937 rng(params.seed);
        std::vector<float> data;
        for (const std::string & name : names) {
            ggml_tensor * a = adapter->ab_map[name].a;
            const float bound = 1.0f / std::sqrt((float) a->ne[0]);
            std::uniform_real_distribution<float> dist(-bound, bound);
            data.resize(ggml_nelements(a));
            for (float & x : data) {
                x = dist(rng);
            }
            ggml_backend_tensor_set(a, data.data(), 0, ggml_nbytes(a));
        }

        model->loras.insert(adapter);

        LLAMA_LOG_INFO("%s: %zu weights, rank %d, alpha %.1f, %.2f MiB\n", __func__,
                names.size(), params.rank, adapter->alpha, n_bytes/1024.0/1024.0);
        return adapter;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: failed to create lora adapter: %s\n", __func__, err.what());
        delete adapter;
    }

    return nullptr;
}

bool llama_adapter_lora_save(const llama_adapter_lora * adapter, const char * path) {
    if (!adapter || !adapter->model) {
        LLAMA_LOG_ERROR("%s: invalid adapter\n", __func__);
        return false;
    }

    gguf_context_ptr ctx_gguf { gguf_init_empty() };
    const LLM_KV kv = LLM_KV(LLM_ARCH_UNKNOWN);
    gguf_set_val_str(ctx_gguf.get(), kv(LLM_KV_GENERAL_TYPE).c_str(),         "adapter");
    gguf_set_val_str(ctx_gguf.get(), kv(LLM_KV_GENERAL_ARCHITECTURE).c_str(), llm_arch_name(adapter->model->arch));
    gguf_set_val_str(ctx_gguf.get(), kv(LLM_KV_ADAPTER_TYPE).c_str(),         "lora");
    gguf_set_val_f32(ctx_gguf.get(), kv(LLM_KV_ADAPTER_LORA_ALPHA).c_str(),   adapter->alpha);

    std::vector<std::string> names;
    size_t n_bytes = 0;
    for (const auto & it : adapter->ab_map) {
        names.push_back(it.first);
        n_bytes += ggml_nbytes(it.second.a) + ggml_nbytes(it.second.b);
    }
    std::sort(names.begin(), names.end());

    // host copies of the tensors
    ggml_init_params ip = {
        /*.mem_size   =*/ 2*names.size()*ggml_tensor_overhead() + n_bytes + 2*names.size()*GGML_MEM_ALIGN,
        /*.mem_buffer =*/ NULL,
        /*.no_alloc   =*/ false,
    };
    ggml_context_ptr ctx_host { ggml_init(ip) };
    if (!ctx_host) {
        LLAMA_LOG_ERROR("%s: failed to allocate %zu bytes\n", __func__, n_bytes);
        return false;
    }
    for (const std::string & name : names) {
        const llama_adapter_lora_weight & w = adapter->ab_map.at(name);
        for (ggml_tensor * t : { w.a, w.b }) {
            ggml_tensor * h = ggml_dup_tensor(ctx_host.get(), t);
            ggml_set_name(h, t->name);
            ggml_backend_tensor_get(t, h->data, 0, ggml_nbytes(t));
            gguf_add_tensor(ctx_gguf.get(), h);
        }
    }

    if (!gguf_write_to_file(ctx_gguf.get(), path, false)) {
        LLAMA_LOG_ERROR("%s: failed to write '%s'\n", __func__, path);
        return false;
    }
    LLAMA_LOG_INFO("%s: saved %zu tensors to '%s'\n", __func__, 2*names.size(), path);
    return true;
}
