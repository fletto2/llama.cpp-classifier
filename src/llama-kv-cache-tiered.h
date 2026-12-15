#pragma once

#include "llama-kv-cache.h"

#include <vector>

//
// llama_kv_cache_tiered
//
// Two KV caches over the same layers (design: docs/kv-tier.md):
//   - the device tier holds the most recent n_recent positions of each sequence, in the main KV types, on the
//     layer's device; it is a sliding-window cache, so older cells are reused when new tokens need room
//   - the host tier holds every position, in its own (4-bit) types, in CPU memory
// Every new token is written to both tiers. Attention runs once per tier with complementary masks and the two
// results are merged with their log-sum-exp (ggml_flash_attn_ext_lse), see llm_graph_context::build_attn.
//

class llama_kv_cache_tiered : public llama_memory_i {
public:
    llama_kv_cache_tiered(
            const llama_model & model,
                         bool   no_alloc,
          const llama_hparams & hparams,
                    ggml_type   type_k,
                    ggml_type   type_v,
                    ggml_type   type_k_host,
                    ggml_type   type_v_host,
                         bool   offload,
                         bool   unified,
                     uint32_t   kv_size,
                     uint32_t   n_seq_max,
                     uint32_t   n_ubatch,
                     uint32_t   n_recent,
        const layer_filter_cb & filter);

    ~llama_kv_cache_tiered() = default;

    //
    // llama_memory_i
    //

    llama_memory_context_ptr init_batch(
            llama_batch_allocr & balloc,
            uint32_t n_ubatch,
            bool embd_all) override;

    llama_memory_context_ptr init_full() override;

    llama_memory_context_ptr init_update(llama_context * lctx, bool optimize) override;

    bool get_can_shift() const override;

    void clear(bool data) override;

    bool seq_rm  (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1) override;
    void seq_cp  (llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) override;
    void seq_keep(llama_seq_id seq_id)                                                          override;
    void seq_add (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, llama_pos shift) override;
    void seq_div (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, int d) override;

    llama_pos seq_pos_min(llama_seq_id seq_id) const override;
    llama_pos seq_pos_max(llama_seq_id seq_id) const override;

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const override;

    // state write/load

    void state_write(llama_io_write_i & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) const override;
    void state_read (llama_io_read_i  & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) override;

    //
    // llama_kv_cache_tiered specific API
    //

    llama_kv_cache * get_dev () const;
    llama_kv_cache * get_host() const;

    uint32_t get_n_recent() const { return n_recent; }

private:
    const bool     unified;
    const uint32_t n_recent;

    std::unique_ptr<llama_kv_cache> kv_dev;
    std::unique_ptr<llama_kv_cache> kv_host;
};

class llama_kv_cache_tiered_context : public llama_memory_context_i {
public:
    using slot_info_vec_t = llama_kv_cache::slot_info_vec_t;

    // used for errors
    llama_kv_cache_tiered_context(llama_memory_status status);

    // used to create a full-cache context
    llama_kv_cache_tiered_context(
            llama_kv_cache_tiered * kv);

    // used to create an update context
    llama_kv_cache_tiered_context(
            llama_kv_cache_tiered * kv,
            llama_context * lctx,
            bool optimize);

    // used to create a batch processing context from a batch
    llama_kv_cache_tiered_context(
            llama_kv_cache_tiered * kv,
            slot_info_vec_t sinfos_dev,
            slot_info_vec_t sinfos_host,
            std::vector<llama_ubatch> ubatches);

    virtual ~llama_kv_cache_tiered_context();

    //
    // llama_memory_context_i
    //

    bool next()  override;
    bool apply() override;

    llama_memory_status  get_status() const override;
    const llama_ubatch & get_ubatch() const override;

    //
    // llama_kv_cache_tiered_context specific API
    //

    const llama_kv_cache_context * get_dev () const;
    const llama_kv_cache_context * get_host() const;

    uint32_t get_n_recent() const { return n_recent; }

private:
    //llama_kv_cache_tiered * kv;

    // the index of the next ubatch to process
    size_t i_next = 0;

    std::vector<llama_ubatch> ubatches;

    const uint32_t n_recent = 0;

    const llama_memory_context_ptr ctx_dev;
    const llama_memory_context_ptr ctx_host;

    const llama_memory_status status;
};
