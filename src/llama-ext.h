#pragma once

// this is a staging header for new llama.cpp API
// breaking changes and C++ are allowed. everything here should be considered WIP
// try as much as possible to not include this header in the rest of the codebase

#include "llama.h"
#include "llama-arch.h"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

// One request per active sequence. pos is the position of the anchor after rollback.
struct llama_dfly_request {
    llama_seq_id seq_id;
    llama_token  anchor;
    llama_pos    pos;
    std::vector<llama_token> tokens;
    std::vector<float> confidence;
};

LLAMA_API bool llama_dfly_draft(llama_context * ctx, std::vector<llama_dfly_request> & requests, int32_t n_draft);

//
// llama architecture queries
//

// all the LLM architectures known to the library
LLAMA_API std::vector<llm_arch> llama_arch_all();

// the canonical name of an architecture (e.g. "llama"), or "unknown"
LLAMA_API const char * llama_arch_name(llm_arch arch);

// the architecture with the given canonical name, or LLM_ARCH_UNKNOWN
LLAMA_API llm_arch llama_arch_from_string(const std::string & name);

// the arch-resolved GGUF key of a KV id, e.g. LLM_KV_CONTEXT_LENGTH -> "llama.context_length"
LLAMA_API std::string llama_arch_kv_name(llm_arch arch, llm_kv key);

LLAMA_API bool llama_arch_supports_sm_tensor(llm_arch arch);

LLAMA_API bool llama_arch_supports_mixed_batch(llm_arch arch);

// TODO: remove this soon when mtmd moves into libllama
// copy n_tokens rows from a contiguous F32 tensor [n_embd, n_rows], starting at offset
// src must be ready to read and can be freed on return. Set positions separately
// returns the first batch index, a llama_batch_ext_add() error code or -4 (allocation failed)
LLAMA_API int32_t llama_batch_ext_add_embd_tensor(
        llama_batch_ext * batch,
        llama_seq_id seq_id,
        const ggml_tensor * src,
        int32_t offset,
        int32_t n_tokens);

// FIXME temporary function for better error messages
LLAMA_API bool llama_arch_supports_save(llm_arch arch);

LLAMA_API bool llama_uses_kv_rows(const struct llama_context * ctx);

// Make the layer inputs enabled with llama_set_embeddings_layer_inp() read the input of the layer's attention
// instead of the layer input. Returns false if the model has no such tap (only hyper-connection models do).
LLAMA_API bool llama_set_embeddings_layer_inp_attn(struct llama_context * ctx, bool value);

// Reserve a new compute graph. It is valid until the next call to llama_graph_reserve.
LLAMA_API struct ggml_cgraph * llama_graph_reserve(
        struct llama_context * ctx,
        uint32_t n_tokens,
        uint32_t n_seqs,
        uint32_t n_outputs);

// Get the default ggml_type for a given ftype.
LLAMA_API ggml_type llama_ftype_get_default_type(llama_ftype ftype);

struct quantize_state_impl;

LLAMA_API quantize_state_impl * llama_quant_init(
        const llama_model * model,
        const llama_model_quantize_params * params);

LLAMA_API void llama_quant_free(const quantize_state_impl * qs);

// Descriptor for constructing a mock model for quantization testing.
struct llama_quant_model_desc {
    const char * architecture;
    uint32_t n_embd;
    uint32_t n_ff;
    uint32_t n_layer;
    uint32_t n_head;
    uint32_t n_head_kv;
    uint32_t n_expert;
    uint32_t n_embd_head_k;
    uint32_t n_embd_head_v;
};

// Create a mock model from a metadata descriptor (for testing).
// The returned model must be freed with llama_model_free().
LLAMA_API llama_model * llama_quant_model_from_metadata(const llama_quant_model_desc * desc);

// Returns true if this tensor should be quantized (based on name, dims, params).
LLAMA_API bool llama_quant_tensor_allows_quantization(
        const quantize_state_impl * qs,
        const ggml_tensor * tensor);

// The type that target_bpw_type() uses for this tensor
// It will be removed as part of the quantization refactor (https://github.com/ggml-org/llama.cpp/issues/34801)
LLAMA_API ggml_type llama_quant_get_fallback_type(const ggml_tensor * tensor, ggml_type type);

// Compute quantization type assignments for a list of tensors.
// All tensors should be quantizable (use llama_quant_tensor_allows_quantization to filter).
// result_types: caller-allocated array of n_tensors elements, filled with assigned types.
LLAMA_API void llama_quant_compute_types(
        quantize_state_impl * qs,
        llama_ftype ftype,
        ggml_tensor ** tensors,
        ggml_type * result_types,
        size_t n_tensors);

//
// device memory querying
//

// "memory" as in physical memory for a buffer type, in bytes
struct llama_memory_breakdown_data {
    size_t model   = 0; // memory allocated for the model
    size_t context = 0; // memory allocated for the context
    size_t compute = 0; // memory allocated for temporary compute buffers

    size_t total() const {
        return model + context + compute;
    }
};

struct llama_device_memory_data {
    int64_t total;
    int64_t free;
    llama_memory_breakdown_data mb;
    size_t model_lazy = 0; // part of mb.model that is read on demand from the mapped file and not loaded (host only)
    size_t moe_host_experts = 0; // see llama_model_moe_cache_host_experts_size (host only)
    uint32_t moe_borrow_n_tokens = 0; // see llama_model_moe_cache_borrow_n_tokens (devices only)
    size_t moe_borrow = 0; // see llama_get_moe_cache_borrow_size (devices only)
    bool compute_shareable = false; // see llama_get_compute_shareable
};

// TODO: convert to C-style data structure
using llama_memory_breakdown = std::map<ggml_backend_buffer_type_t, llama_memory_breakdown_data>;

LLAMA_API int32_t llama_model_n_expert (const struct llama_model * model);
LLAMA_API int32_t llama_model_n_devices(const struct llama_model * model);

// Number of weight layers for device placement, including NextN and excluding extra KV slots.
LLAMA_API uint32_t llama_model_n_layer_offload(const struct llama_model * model);

// bytes of the host tensors that are read on demand from the mapped file (--lazy-mode), whatever the load mode
LLAMA_API size_t llama_model_lazy_size(const struct llama_model * model);

LLAMA_API ggml_backend_dev_t llama_model_get_device(const struct llama_model * model, int i);

LLAMA_API llama_memory_breakdown llama_get_memory_breakdown(const struct llama_context * ctx);

// RAM that the system can give without swapping: MemAvailable, or less under a cgroup memory limit, 0 if unknown
LLAMA_API size_t llama_get_memory_available();

// bytes of the host experts that a MoE cache of the model would cache: those of the layers that keep all of their experts in CPU memory
// and are assigned to a GPU, once for layers that share their experts, with their scales
LLAMA_API size_t llama_model_moe_cache_host_experts_size(const struct llama_model * model);

// the ubatches of up to this many tokens leave the compute buffer of dev to the MoE cache of the model, which keeps experts in it until a larger ubatch runs
// 0 if dev does not lend its compute buffer
LLAMA_API uint32_t llama_model_moe_cache_borrow_n_tokens(const struct llama_model * model, ggml_backend_dev_t dev);

// size of the experts that the MoE cache of the context keeps in the compute buffer of dev while only small ubatches run, 0 if none
// for a model that is loaded without allocations: of those that it would keep there
LLAMA_API size_t llama_get_moe_cache_borrow_size(const struct llama_context * ctx, ggml_backend_dev_t dev);

// whether the context and one that is paired with it (llama_context_params::ctx_other) on the same devices use the same compute buffers
// e.g. a draft context and its target, false if the MoE cache keeps experts in them
LLAMA_API bool llama_get_compute_shareable(const struct llama_context * ctx);

// the MoE cache layers that a device keeps in its compute buffer while only small ubatches run
// Useful for testing purposes.
struct llama_test_moe_cache_borrow_info {
    int32_t  n_layers; // 0 if none
    uint32_t n_tokens; // the ubatches of up to this many tokens keep them
    int64_t  n_fill;   // times they were filled
};

LLAMA_API llama_test_moe_cache_borrow_info llama_test_get_moe_cache_borrow_info(const struct llama_context * ctx, ggml_backend_dev_t dev);

struct llama_test_moe_cache_host_info {
    int64_t n_slots;       // slots of the host tier, 0 if none
    size_t  device_misses; // experts uploaded by the lookups on the host
    size_t  hits;          // of those, served by the host tier
    size_t  misses;        // of those, read into the host tier
    size_t  fallback;      // of those, read without the host tier
    size_t  large_hits;    // expert tensors that large batches uploaded from the host tier
    size_t  large_misses;  // and from the model files
};

LLAMA_API llama_test_moe_cache_host_info llama_test_get_moe_cache_host_info(const struct llama_context * ctx);

LLAMA_API std::vector<ggml_tensor *> llama_memory_get_tensors(const llama_memory_t mem);

// the backend buffers that a state write of this memory would touch - empty caches report none
LLAMA_API std::vector<ggml_backend_buffer_t> llama_memory_get_buffers(const llama_memory_t mem);

// sequence state layout and RoPE settings, independent of the tokens in the context
// callers must also check the model weights and adapters
LLAMA_API uint64_t llama_state_seq_compat_id(const llama_context * ctx);

// Turn the KV cache attention rotation on or off for the contexts created from this model.
// Useful for testing purposes.
LLAMA_API void llama_model_set_attn_rot(struct llama_model * model, bool value);

// span id of an entry, 0 (default) = no span
// a span is one run of entries in one sequence, a batch with spans must fit in one ubatch
// with mean, cls or last pooling, each span is pooled instead of each sequence
// note: spans cannot overlap
// to pool overlapping or disjoint ranges, cut them into spans, then join the results:
//   mean       = sum(n_tokens(span) * mean(span)) / sum(n_tokens(span)), before normalization
//   cls / last = result of the first / last span
LLAMA_API bool llama_batch_ext_set_pool_span(struct llama_batch_ext * batch, int32_t idx, int32_t span);

// Early exit: n > 0 builds the trunk graph only up to n layers (then output_norm, pooling /
// LM head as usual), e.g. for a classifier context sharing the model's weights. 0 (or n >= n_layer)
// = all layers. The memory (KV / recurrent state) of layers >= n is not updated while n is set, so when
// n rises (more layers will run) on a context whose memory holds tokens, the memory is cleared (with a
// warning); lowering n keeps it.
LLAMA_API void llama_set_n_layer_exit(struct llama_context * ctx, int32_t n);

// Per-layer expert selection bias for MoE layers whose model has no bias of its own: bias[il * n_expert + e] is
// added to the router probabilities of layer il for choosing the top-k experts only (the expert weights stay the
// unbiased probabilities), as DeepSeek-V3's exp_probs_b. bias = NULL clears it. Returns 0, or -1 if the sizes do not
// match the model.
LLAMA_API int32_t llama_set_moe_selection_bias(struct llama_context * ctx, const float * bias, int32_t n_layer, int32_t n_expert);

// Tail skip for MoE layers: of the top-k experts a token selects, those at rank >= rank_from (0-based, by router
// probability) that are not resident (resident[il * n_expert + e] <= 0) get weight 0 (the others keep their weights,
// not renormalised), as Strata's route tail skip. resident = NULL or rank_from < 0 turns it off. Returns 0 or -1.
LLAMA_API int32_t llama_set_moe_tail_skip(struct llama_context * ctx, const float * resident, int32_t n_layer, int32_t n_expert, int32_t rank_from);

// Per-token sparse FFN (CPU): from a side GGUF of fsp.w1/b1/w2/b2/down_t.<il> (research/fsp_train.py), a predictor
// picks round(keep * n_ff) units per token in each listed layer >= first_layer, and only those rows of ffn_gate,
// ffn_up and the transposed ffn_down are read. Used for ubatches of at most max_tokens tokens; dense otherwise and
// where the FFN weights are offloaded or repacked (run with -ngl 0 --no-repack). path = NULL turns it off.
// Returns the number of sparse layers, or -1.
LLAMA_API int32_t llama_set_ffn_sparse(struct llama_context * ctx, const char * path, float keep, int32_t first_layer, int32_t max_tokens);

// Residual cut after layer il (where control vectors are added): a = U^T (h - mu), h -= U (a * (|a| < thr)), i.e. the
// component along k orthonormal directions is projected out (centred on mu) only for tokens whose coordinate lies
// within thr; outlier tokens keep it (thr = FLT_MAX gives a plain centred projection). U holds the k directions one
// after another (U[j * n_embd + i]), mu n_embd values, thr k values. One call per layer; U = NULL clears every layer.
// Returns 0, or -1 if the sizes do not match the model.
LLAMA_API int32_t llama_set_resid_cut(struct llama_context * ctx, int32_t il, const float * U, const float * mu, const float * thr, int32_t n_embd, int32_t k);

// A separate threshold (k values) for tokens at sequence position 0 (the attention sink) under layer il's residual
// cut, e.g. 0 to spare the sink along a direction and FLT_MAX to project it; thr0 = NULL removes it. Call after
// llama_set_resid_cut for that layer. Returns 0 or -1.
LLAMA_API int32_t llama_set_resid_cut_first(struct llama_context * ctx, int32_t il, const float * thr0, int32_t k);

// Directional clamp after layer il: a = U^T (h - mu), then each of the k coordinates is bounded to [cmin, cmax] and the
// bounded part written back scaled by cstr, h += U ((clamp(a, cmin, cmax) - a) * cstr). Unlike steering, which shifts
// every token equally, this leaves a token inside the band untouched and only pulls back tokens whose projection runs
// past it. U, mu as in llama_set_resid_cut; cmin, cmax, cstr hold k values each. U = NULL clears every layer. 0 / -1.
LLAMA_API int32_t llama_set_resid_clamp(struct llama_context * ctx, int32_t il, const float * U, const float * mu, const float * cmin, const float * cmax, const float * cstr, int32_t n_embd, int32_t k);

// Dynamic, activation-conditioned steer after layer il: the residual's own projection on a probe decides the strength,
// h += sigmoid(sharp (probe . h - sthr)) * steer, per token. probe and steer hold n_embd values; sharp (gate sharpness)
// and sthr (gate threshold) are scalars. probe = NULL clears every layer. Returns 0 or -1 if the sizes do not match.
LLAMA_API int32_t llama_set_resid_dyn(struct llama_context * ctx, int32_t il, const float * probe, const float * steer, float sharp, float sthr, int32_t n_embd);

// LoRA training: a new adapter with trainable F32 tensors. For every 2D weight of the repeating
// layers whose name matches one of the targets ("blk.N.<target>.weight"), A [n_in, rank] is
// initialised like PEFT (uniform in +-1/sqrt(n_in)) and B [rank, n_out] is zero, so the adapter
// starts as a no-op. Its output is scaled by alpha / rank, as for loaded adapters.
// Set it on the context (llama_set_adapters_lora), then train it with llama_opt_init using
// llama_opt_param_filter_lora, and save it with llama_adapter_lora_save.
struct llama_adapter_lora_train_params {
    int32_t      rank;    // > 0
    float        alpha;   // 0 = rank (scale 1)
    const char * targets; // comma-separated, NULL = "attn_q,attn_k,attn_v,attn_output,ffn_gate,ffn_up,ffn_down"
    uint32_t     seed;
};

LLAMA_API struct llama_adapter_lora * llama_adapter_lora_init_trainable(
        struct llama_model * model,
        struct llama_adapter_lora_train_params params);

// write the adapter as a GGUF LoRA (loadable with llama_adapter_lora_init / --lora)
LLAMA_API bool llama_adapter_lora_save(const struct llama_adapter_lora * adapter, const char * path);

// param filter for llama_opt_init: only the tensors of the adapters set on the context.
// Note: llama_opt_init offers the F32 tensors of the adapters set on the context to any filter, so with
// llama_opt_param_filter_all a loaded F32 adapter is trained along with the model.
// The parameter flags are cleared again when the training context is freed.
LLAMA_API bool llama_opt_param_filter_lora(const struct ggml_tensor * tensor, void * userdata);

// Questions packed after a shared state in one sequence, contexts without memory only
// 0 (default) is the state, k > 0 the k-th question; full attention layers hide other questions from a question
LLAMA_API bool llama_batch_ext_set_decision_group(struct llama_batch_ext * batch, int32_t idx, int32_t group);
// role of a span, read by a decision head (clef, vllm-decision2)
// See https://github.com/ggml-org/llama.cpp/pull/29831 for details
// An option belongs to the last question before it
enum llama_pool_span_type {
    LLAMA_POOL_SPAN_TYPE_DEFAULT                  = 0, // pooled with the context pooling type
    LLAMA_POOL_SPAN_TYPE_DECISION_QUESTION_NOUL   = 1, // text of a question
    LLAMA_POOL_SPAN_TYPE_DECISION_QUESTION_CHOICE = 2,
    LLAMA_POOL_SPAN_TYPE_DECISION_QUESTION_SCORE  = 3,
    LLAMA_POOL_SPAN_TYPE_DECISION_OPTION          = 4, // text of an option
};
LLAMA_API bool llama_batch_ext_set_pool_span_type(struct llama_batch_ext * batch, int32_t span, enum llama_pool_span_type type);

// result of a span of the last batch, nullptr if none
// n_embd_out pooled values, or 1 score for an option span of a decision head
LLAMA_API float * llama_get_embeddings_pool_span(struct llama_context * ctx, int32_t span);

// max spans accepted in one ubatch: 64 when pooling, 1024 for decision heads
LLAMA_API uint32_t llama_n_spans_max(const struct llama_context * ctx);

// max number of spans pooled in one batch
#define LLAMA_MAX_POOL_SPANS 64

// entries packed after a shared prefix in one sequence, contexts without memory only
// 0 (default) is seen by all, scope k > 0 is hidden from other scopes in full attn layers
LLAMA_API bool llama_batch_ext_set_attn_scope(struct llama_batch_ext * batch, int32_t idx, int32_t scope);

// Label of option i of a decision model ("<arch>.decision.labels"), nullptr past the last one
LLAMA_API const char * llama_model_decision_label(const struct llama_model * model, uint32_t i);

// Calibration table of a decision model ("<arch>.decision.calibration.<name>"): raw, calibrated, raw, calibrated, ...; empty if none
LLAMA_API std::vector<float> llama_model_decision_calibration(const struct llama_model * model, const char * name);

//
// model/context data extraction
//

// retrieves the whole token embedding matrix in F32 format (n_embd * n_vocab)
// returns total number of elements or 0 on error
// if out is nullptr, returns the number of tokens without writing to out
// caller must allocate enough memory for out before calling
LLAMA_API uint32_t llama_model_get_tok_embd(const struct llama_model * model, float * out);

// same as above, but only the rows of the given tokens, in order (n_tokens * n_embd elements)
// returns the number of elements written or 0 on error
LLAMA_API uint32_t llama_model_get_tok_embd_rows(const struct llama_model * model, const llama_token * tokens, uint32_t n_tokens, float * out);

// weights of the loaded model with this name, writing to them changes the model
// can be more than one, e.g. tied embeddings loaded in 2 buffers
// It will be removed as part of the quantization refactor (https://github.com/ggml-org/llama.cpp/issues/34801)
LLAMA_API std::vector<ggml_tensor *> llama_quant_get_tensors(const llama_model * model, const char * name);

// realtime models: number of tokens the output lags behind the audio input, used by mtmd; 0 if not applicable
LLAMA_API uint32_t llama_model_n_tokens_delay(const struct llama_model * model);

// each sequence is paired with an unconditional one at n_seq_max / 2 + seq_id, in a unified KV cache
LLAMA_API bool llama_model_classifier_free_guidance(const struct llama_model * model);
