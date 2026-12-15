#include "llama-kv-cache-tiered.h"

#include "llama-impl.h"
#include "llama-batch.h"
#include "llama-model.h"

#include <algorithm>
#include <cassert>

//
// llama_kv_cache_tiered
//

llama_kv_cache_tiered::llama_kv_cache_tiered(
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
    const layer_filter_cb & filter) : unified(unified), n_recent(n_recent) {
    GGML_ASSERT(n_recent > 0);
    GGML_ASSERT(hparams.swa_type == LLAMA_SWA_TYPE_NONE && "the tiered KV cache supports models without SWA layers only");

    // the device tier is a sliding-window cache: n_recent positions per sequence plus room for one ubatch,
    // padded to 256 like the SWA cache of llama_kv_cache_iswa
    const uint32_t size_dev = std::min(kv_size, GGML_PAD(n_recent*(unified ? n_seq_max : 1) + n_ubatch, 256));

    LLAMA_LOG_INFO("%s: device tier: %u cells (%u recent positions), %s K, %s V\n", __func__,
            size_dev, n_recent, ggml_type_name(type_k), ggml_type_name(type_v));

    // V is never transposed: the tiers are read by flash attention only
    kv_dev = std::make_unique<llama_kv_cache>(
            model, no_alloc, hparams, type_k, type_v,
            /*v_trans*/ false, offload, unified, size_dev, n_seq_max,
            n_recent, LLAMA_SWA_TYPE_STANDARD, nullptr, filter, nullptr, nullptr, "dev_");

    LLAMA_LOG_INFO("%s: host tier:   %u cells in CPU memory, %s K, %s V\n", __func__,
            kv_size, ggml_type_name(type_k_host), ggml_type_name(type_v_host));

    kv_host = std::make_unique<llama_kv_cache>(
            model, no_alloc, hparams, type_k_host, type_v_host,
            /*v_trans*/ false, /*offload*/ false, unified, kv_size, n_seq_max,
            0, LLAMA_SWA_TYPE_NONE, nullptr, filter, nullptr, nullptr, "host_");
}

void llama_kv_cache_tiered::clear(bool data) {
    kv_dev ->clear(data);
    kv_host->clear(data);
}

bool llama_kv_cache_tiered::seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    bool res = true;

    res = res & kv_dev ->seq_rm(seq_id, p0, p1);
    res = res & kv_host->seq_rm(seq_id, p0, p1);

    return res;
}

void llama_kv_cache_tiered::seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) {
    kv_dev ->seq_cp(seq_id_src, seq_id_dst, p0, p1);
    kv_host->seq_cp(seq_id_src, seq_id_dst, p0, p1);
}

void llama_kv_cache_tiered::seq_keep(llama_seq_id seq_id) {
    kv_dev ->seq_keep(seq_id);
    kv_host->seq_keep(seq_id);
}

void llama_kv_cache_tiered::seq_add(llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos shift) {
    kv_dev ->seq_add(seq_id, p0, p1, shift);
    kv_host->seq_add(seq_id, p0, p1, shift);
}

void llama_kv_cache_tiered::seq_div(llama_seq_id seq_id, llama_pos p0, llama_pos p1, int d) {
    kv_dev ->seq_div(seq_id, p0, p1, d);
    kv_host->seq_div(seq_id, p0, p1, d);
}

llama_pos llama_kv_cache_tiered::seq_pos_min(llama_seq_id seq_id) const {
    // the host tier holds every position
    return kv_host->seq_pos_min(seq_id);
}

llama_pos llama_kv_cache_tiered::seq_pos_max(llama_seq_id seq_id) const {
    return kv_host->seq_pos_max(seq_id);
}

std::map<ggml_backend_buffer_type_t, size_t> llama_kv_cache_tiered::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> mb = kv_dev->memory_breakdown();
    for (const auto & buft_size : kv_host->memory_breakdown()) {
        mb[buft_size.first] += buft_size.second;
    }
    return mb;
}

llama_memory_context_ptr llama_kv_cache_tiered::init_batch(llama_batch_allocr & balloc, uint32_t n_ubatch, bool embd_all) {
    // first try simple split
    do {
        if (!unified) {
            // requires equal splits, so we skip the simple split
            break;
        }

        balloc.split_reset();

        std::vector<llama_ubatch> ubatches;
        while (true) {
            auto ubatch = balloc.split_simple(n_ubatch);

            if (ubatch.n_tokens == 0) {
                break;
            }

            ubatches.push_back(std::move(ubatch)); // NOLINT
        }

        if (balloc.get_n_used() < balloc.get_n_tokens()) {
            // failed to find a suitable split
            break;
        }

        auto sinfos_host = kv_host->prepare(ubatches);
        if (sinfos_host.empty()) {
            break;
        }

        auto sinfos_dev = kv_dev->prepare(ubatches);
        if (sinfos_dev.empty()) {
            break;
        }

        assert(sinfos_host.size() == sinfos_dev.size());

        return std::make_unique<llama_kv_cache_tiered_context>(
                this, std::move(sinfos_dev), std::move(sinfos_host), std::move(ubatches));
    } while (false);

    // if it fails, try equal split
    do {
        balloc.split_reset();

        std::vector<llama_ubatch> ubatches;
        while (true) {
            auto ubatch = embd_all ? balloc.split_seq(n_ubatch) : balloc.split_equal(n_ubatch, !unified, 0);

            if (ubatch.n_tokens == 0) {
                break;
            }

            ubatches.push_back(std::move(ubatch)); // NOLINT
        }

        if (balloc.get_n_used() < balloc.get_n_tokens()) {
            // failed to find a suitable split
            break;
        }

        auto sinfos_host = kv_host->prepare(ubatches);
        if (sinfos_host.empty()) {
            break;
        }

        auto sinfos_dev = kv_dev->prepare(ubatches);
        if (sinfos_dev.empty()) {
            break;
        }

        assert(sinfos_host.size() == sinfos_dev.size());

        return std::make_unique<llama_kv_cache_tiered_context>(
                this, std::move(sinfos_dev), std::move(sinfos_host), std::move(ubatches));
    } while (false);

    // TODO: if we fail again, we should attempt different splitting strategies
    //       but to do that properly, we first have to refactor the batches to be more flexible

    return std::make_unique<llama_kv_cache_tiered_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
}

llama_memory_context_ptr llama_kv_cache_tiered::init_full() {
    return std::make_unique<llama_kv_cache_tiered_context>(this);
}

llama_memory_context_ptr llama_kv_cache_tiered::init_update(llama_context * lctx, bool optimize) {
    return std::make_unique<llama_kv_cache_tiered_context>(this, lctx, optimize);
}

bool llama_kv_cache_tiered::get_can_shift() const {
    return kv_dev->get_can_shift() && kv_host->get_can_shift();
}

void llama_kv_cache_tiered::state_write(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) const {
    kv_dev ->state_write(io, seq_id, flags);
    kv_host->state_write(io, seq_id, flags);
}

void llama_kv_cache_tiered::state_read(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    kv_dev ->state_read(io, seq_id, flags);
    kv_host->state_read(io, seq_id, flags);
}

llama_kv_cache * llama_kv_cache_tiered::get_dev() const {
    return kv_dev.get();
}

llama_kv_cache * llama_kv_cache_tiered::get_host() const {
    return kv_host.get();
}

//
// llama_kv_cache_tiered_context
//

llama_kv_cache_tiered_context::llama_kv_cache_tiered_context(llama_memory_status status) : status(status) {}

llama_kv_cache_tiered_context::llama_kv_cache_tiered_context(
        llama_kv_cache_tiered * kv) :
    n_recent(kv->get_n_recent()),
    ctx_dev (kv->get_dev ()->init_full()),
    ctx_host(kv->get_host()->init_full()),
    status(llama_memory_status_combine(ctx_dev->get_status(), ctx_host->get_status())) {
}

llama_kv_cache_tiered_context::llama_kv_cache_tiered_context(
        llama_kv_cache_tiered * kv,
        llama_context * lctx,
        bool optimize) :
    n_recent(kv->get_n_recent()),
    ctx_dev (kv->get_dev ()->init_update(lctx, optimize)),
    ctx_host(kv->get_host()->init_update(lctx, optimize)),
    status(llama_memory_status_combine(ctx_dev->get_status(), ctx_host->get_status())) {
}

llama_kv_cache_tiered_context::llama_kv_cache_tiered_context(
        llama_kv_cache_tiered * kv,
        slot_info_vec_t sinfos_dev,
        slot_info_vec_t sinfos_host,
        std::vector<llama_ubatch> ubatches) :
    ubatches(std::move(ubatches)),
    n_recent(kv->get_n_recent()),
    // note: here we copy the ubatches. not sure if this is ideal
    ctx_dev (new llama_kv_cache_context(kv->get_dev (), std::move(sinfos_dev),  this->ubatches)),
    ctx_host(new llama_kv_cache_context(kv->get_host(), std::move(sinfos_host), this->ubatches)),
    status(llama_memory_status_combine(ctx_dev->get_status(), ctx_host->get_status())) {
}

llama_kv_cache_tiered_context:: ~llama_kv_cache_tiered_context() = default;

bool llama_kv_cache_tiered_context::next() {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    ctx_dev ->next();
    ctx_host->next();

    if (++i_next >= ubatches.size()) {
        return false;
    }

    return true;
}

bool llama_kv_cache_tiered_context::apply() {
    assert(!llama_memory_status_is_fail(status));

    bool res = true;

    res = res & ctx_dev ->apply();
    res = res & ctx_host->apply();

    return res;
}

llama_memory_status llama_kv_cache_tiered_context::get_status() const {
    return status;
}

const llama_ubatch & llama_kv_cache_tiered_context::get_ubatch() const {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    return ubatches[i_next];
}

const llama_kv_cache_context * llama_kv_cache_tiered_context::get_dev() const {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    return static_cast<const llama_kv_cache_context *>(ctx_dev.get());
}

const llama_kv_cache_context * llama_kv_cache_tiered_context::get_host() const {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    return static_cast<const llama_kv_cache_context *>(ctx_host.get());
}
