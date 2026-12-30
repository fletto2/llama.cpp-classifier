#pragma once

// attention-scored context compaction (--ctx-compact-at > 0)
//
// When a slot reaches P% of its context, the last W positions of the prompt are decoded with an eval callback
// that sums their attention weights over the heads and the full-attention layers into one score per token.
// The context is cut into units (lines, words or chunks); the system / tool prefix, the last N user turns, the
// window and every unit with a role marker are kept, and the other units are kept by score until Q% of n_ctx.
// The compacted tokens replace the slot's tokens and are re-prefilled from the first dropped unit.
//
// A map from the hash of an original token prefix to its compacted tokens lets a client that resends the full
// history hit the prompt cache of the compacted sequence.

#include "chat.h"
#include "common.h"
#include "llama.h"

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

struct ggml_tensor;

struct server_compact_result {
    llama_tokens tokens;             // the compacted sequence
    int32_t      n_first_drop = -1;  // index of the first dropped token, tokens[0, n_first_drop) are unchanged
    int32_t      n_dropped    = 0;
};

struct server_compact {
    common_params_ctx_compact params;

    llama_context     * ctx   = nullptr;
    const llama_vocab * vocab = nullptr;

    int32_t n_chunk  = 16;     // max unit length (line mode) or chunk length (chunk:N)
    int     n_thread = 4;
    bool    enabled  = false;

    common_chat_msg_delimiters delims; // tokenized; only the USER entries are used
    bool has_user_delim = false;

    FILE * flog = nullptr;

    // capture state, used by cb_eval during score()
    bool                   capturing = false;
    llama_seq_id           cap_seq   = 0;
    int32_t                cap_n_layers = 0; // layers x ubatches that contributed
    std::vector<double>    cap_score;        // per token position
    std::vector<llama_pos> cell_pos;
    std::vector<char>      buf_q, buf_k, buf_m;
    std::vector<float>     kf;

    // prefix map
    struct map_entry {
        uint64_t     hash;
        int32_t      n_orig;
        llama_tokens comp;
    };
    std::vector<map_entry> map;

    // per slot: the token count at which the last attempt found nothing to drop (generation-time trigger)
    std::vector<int32_t> n_fail;

    ~server_compact();

    // the eval callback; install it (with this as user data) before the context is created
    static bool cb_eval(ggml_tensor * t, bool ask, void * user_data);

    // call once the context and the chat templates exist; returns false if compaction cannot be used
    bool init(llama_context * ctx, const common_chat_templates * tmpls, bool use_jinja,
              const std::map<std::string, std::string> & tmpl_kwargs, int n_threads);

    int32_t n_at(int32_t n_ctx) const;
    int32_t n_to(int32_t n_ctx) const;

    // replace mapped original prefixes by their compacted tokens; returns the number of tokens removed
    int32_t apply_map(llama_tokens & toks) const;

    // decode toks[n_cached, n) for seq_id, capturing the attention of toks[n_win0, n) (n_win0 >= n_cached);
    // toks[0, n_cached) must already be in the memory. Fills score (size n). Returns false on a decode error.
    bool score(llama_seq_id seq_id, const llama_tokens & toks, int32_t n_cached, int32_t n_win0,
               std::vector<double> & score_out);

    // decode toks[p0, p1) for seq_id without outputs
    bool decode(llama_seq_id seq_id, const llama_tokens & toks, int32_t p0, int32_t p1);

    // the always-kept regions: [0, prefix_end) up to the first user turn, [tail0, n) the last N user turns and the window
    void bounds(const llama_tokens & toks, int32_t n_win, std::vector<int32_t> & user_pos, int32_t & prefix_end,
                int32_t & tail0) const;

    // choose the units to keep; returns false if nothing can be dropped. Writes the log entry and adds the map entry.
    bool select(const llama_tokens & toks, const std::vector<double> & score, int32_t n_ctx, int32_t n_win,
                int id_slot, const char * when, server_compact_result & res);
};
