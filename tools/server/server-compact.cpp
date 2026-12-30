#include "server-compact.h"

#include "log.h"

#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <numeric>
#include <thread>

#define CMP_INF(fmt, ...) LOG_INF("compact: " fmt, __VA_ARGS__)
#define CMP_WRN(fmt, ...) LOG_WRN("compact: " fmt, __VA_ARGS__)

static constexpr size_t MAP_MAX = 64;

static uint64_t fnv1a(const llama_tokens & toks, int32_t n) {
    uint64_t h = 0xcbf29ce484222325ULL;
    for (int32_t i = 0; i < n; ++i) {
        uint32_t v = (uint32_t) toks[i];
        for (int b = 0; b < 4; ++b) {
            h ^= (v >> (8*b)) & 0xff;
            h *= 0x100000001b3ULL;
        }
    }
    return h;
}

// host copy (or pointer) of the bytes of a possibly strided tensor
static const char * tensor_bytes(const ggml_tensor * t, std::vector<char> & buf) {
    if (t->buffer && !ggml_backend_buffer_is_host(t->buffer)) {
        buf.resize(ggml_nbytes(t));
        ggml_backend_tensor_get(t, buf.data(), 0, buf.size());
        return buf.data();
    }
    return (const char *) t->data;
}

static void row_to_float(const char * src, ggml_type type, float * dst, int64_t n) {
    if (type == GGML_TYPE_F32) {
        memcpy(dst, src, n*sizeof(float));
        return;
    }
    const auto * tt = ggml_get_type_traits(type);
    GGML_ASSERT(tt->to_float);
    tt->to_float(src, dst, n);
}

static inline float dot_f32(const float * a, const float * b, int64_t n) {
    float s[8] = { 0 };
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        for (int u = 0; u < 8; ++u) {
            s[u] += a[i + u]*b[i + u];
        }
    }
    float r = 0.0f;
    for (int u = 0; u < 8; ++u) {
        r += s[u];
    }
    for (; i < n; ++i) {
        r += a[i]*b[i];
    }
    return r;
}

// layer index of a K cache view ("cache_k_l<il>" at the root of the view chain), -1 if not a cache tensor
static int kv_layer(const ggml_tensor * k) {
    while (k->view_src) {
        k = k->view_src;
    }
    if (strncmp(k->name, "cache_", 6) != 0) {
        return -1;
    }
    const char * p = strstr(k->name, "k_l");
    if (!p) {
        return -1;
    }
    return atoi(p + 3);
}

static bool is_target(const ggml_tensor * t) {
    if (t->op == GGML_OP_FLASH_ATTN_EXT) {
        // src[5] = kv_rows (gathered rows, cell indices differ): not supported
        return t->src[3] != nullptr && t->src[5] == nullptr && kv_layer(t->src[1]) >= 0;
    }
    return t->op == GGML_OP_SOFT_MAX && strncmp(t->name, "kq_soft_max-", 12) == 0;
}

bool server_compact::cb_eval(ggml_tensor * t, bool ask, void * user_data) {
    auto * self = (server_compact *) user_data;
    if (ask) {
        return self && self->capturing && is_target(t);
    }
    if (!self || !self->capturing || !is_target(t)) {
        return true;
    }

    llama_memory_t mem = llama_get_memory(self->ctx);
    std::vector<double> acc;   // per cell
    int64_t n_kv = 0;

    if (t->op == GGML_OP_SOFT_MAX) {
        // the attention weights themselves: [n_kv, n_tokens, n_head, n_stream]
        const int il = atoi(t->name + 12);
        n_kv = t->ne[0];
        if (t->type != GGML_TYPE_F32 || t->ne[3] != 1) {
            return true;
        }
        self->cell_pos.resize(n_kv);
        if (llama_memory_seq_cells_pos(mem, self->cap_seq, il, self->cell_pos.data(), (int32_t) n_kv) != n_kv) {
            return true;
        }
        const char * d = tensor_bytes(t, self->buf_q);
        acc.assign(n_kv, 0.0);
        for (int64_t h = 0; h < t->ne[2]; ++h) {
            for (int64_t j = 0; j < t->ne[1]; ++j) {
                const float * w = (const float *) (d + j*t->nb[1] + h*t->nb[2]);
                for (int64_t c = 0; c < n_kv; ++c) {
                    acc[c] += w[c];
                }
            }
        }
    } else {
        // flash attention: recompute softmax(q.k*scale + mask) for the window queries
        const ggml_tensor * q = t->src[0];
        const ggml_tensor * k = t->src[1];
        const ggml_tensor * m = t->src[3];

        const int il = kv_layer(k);

        const int64_t D         = q->ne[0];
        const int64_t n_tok     = q->ne[1];
        const int64_t n_head    = q->ne[2];
        const int64_t n_head_kv = k->ne[2];
        n_kv = k->ne[1];

        if (q->ne[3] != 1 || k->ne[3] != 1 || k->ne[0] != D || n_head % n_head_kv != 0 || m->type != GGML_TYPE_F16) {
            return true;
        }
        self->cell_pos.resize(n_kv);
        if (llama_memory_seq_cells_pos(mem, self->cap_seq, il, self->cell_pos.data(), (int32_t) n_kv) != n_kv) {
            return true;
        }

        float op[3];
        memcpy(op, t->op_params, sizeof(op));
        const float scale   = op[0];
        const float softcap = op[2]; // op[1] = max_bias (ALiBi) is ignored: slope 1

        const char * qd = tensor_bytes(q, self->buf_q);
        const char * kd = tensor_bytes(k, self->buf_k);
        const char * md = tensor_bytes(m, self->buf_m);

        // the keys of this sequence as F32
        auto & kf = self->kf;
        kf.resize((size_t) n_kv*n_head_kv*D);
        for (int64_t c = 0; c < n_kv; ++c) {
            if (self->cell_pos[c] < 0) {
                continue;
            }
            for (int64_t hk = 0; hk < n_head_kv; ++hk) {
                row_to_float(kd + c*k->nb[1] + hk*k->nb[2], k->type, kf.data() + (c*n_head_kv + hk)*D, D);
            }
        }

        // visible cells of each query (mask != -inf), and the queries as F32
        std::vector<std::vector<int32_t>> vis(n_tok);
        for (int64_t j = 0; j < n_tok; ++j) {
            const ggml_fp16_t * mr = (const ggml_fp16_t *) (md + j*m->nb[1]);
            for (int64_t c = 0; c < n_kv; ++c) {
                if (self->cell_pos[c] >= 0 && std::isfinite(ggml_fp16_to_fp32(mr[c]))) {
                    vis[j].push_back((int32_t) c);
                }
            }
        }
        std::vector<float> qf((size_t) n_tok*n_head*D);
        for (int64_t h = 0; h < n_head; ++h) {
            for (int64_t j = 0; j < n_tok; ++j) {
                row_to_float(qd + j*q->nb[1] + h*q->nb[2], q->type, qf.data() + (h*n_tok + j)*D, D);
            }
        }

        const int64_t gqa = n_head/n_head_kv;
        const int nth = std::max(1, std::min<int>(self->n_thread, (int) n_head));
        std::vector<std::vector<double>> part(nth, std::vector<double>(n_kv, 0.0));
        auto work = [&](int ith) {
            std::vector<float> s;
            for (int64_t h = ith; h < n_head; h += nth) {
                const int64_t hk = h/gqa;
                for (int64_t j = 0; j < n_tok; ++j) {
                    const auto & vj = vis[j];
                    if (vj.empty()) {
                        continue;
                    }
                    const float * qr = qf.data() + (h*n_tok + j)*D;
                    const ggml_fp16_t * mr = (const ggml_fp16_t *) (md + j*m->nb[1]);
                    s.resize(vj.size());
                    float smax = -INFINITY;
                    for (size_t i = 0; i < vj.size(); ++i) {
                        const int32_t c = vj[i];
                        float x = dot_f32(qr, kf.data() + (c*n_head_kv + hk)*D, D)*scale;
                        if (softcap != 0.0f) {
                            x = softcap*tanhf(x/softcap);
                        }
                        x += ggml_fp16_to_fp32(mr[c]);
                        s[i] = x;
                        smax = std::max(smax, x);
                    }
                    double sum = 0.0;
                    for (auto & x : s) {
                        x = expf(x - smax);
                        sum += x;
                    }
                    for (size_t i = 0; i < vj.size(); ++i) {
                        part[ith][vj[i]] += s[i]/sum;
                    }
                }
            }
        };
        std::vector<std::thread> threads;
        for (int i = 1; i < nth; ++i) {
            threads.emplace_back(work, i);
        }
        work(0);
        for (auto & th : threads) {
            th.join();
        }
        acc.assign(n_kv, 0.0);
        for (const auto & p : part) {
            for (int64_t c = 0; c < n_kv; ++c) {
                acc[c] += p[c];
            }
        }
    }

    for (int64_t c = 0; c < n_kv; ++c) {
        const llama_pos p = self->cell_pos[c];
        if (p >= 0 && p < (llama_pos) self->cap_score.size()) {
            self->cap_score[p] += acc[c];
        }
    }
    self->cap_n_layers++;

    return true;
}

server_compact::~server_compact() {
    if (flog) {
        fclose(flog);
    }
}

bool server_compact::init(llama_context * ctx_, const common_chat_templates * tmpls, bool use_jinja,
                          const std::map<std::string, std::string> & tmpl_kwargs, int n_threads) {
    ctx      = ctx_;
    vocab    = llama_model_get_vocab(llama_get_model(ctx));
    n_thread = std::max(1, n_threads);

    if (params.unit.rfind("chunk:", 0) == 0) {
        n_chunk = std::max(1, atoi(params.unit.c_str() + 6));
    }

    // the user turn delimiter, from the chat template
    delims = {};
    has_user_delim = false;
    try {
        common_chat_templates_inputs in;
        in.use_jinja            = use_jinja;
        in.chat_template_kwargs = tmpl_kwargs;
        in.add_generation_prompt = true;
        auto add = [&](const char * role, const char * content) {
            common_chat_msg msg;
            msg.role    = role;
            msg.content = content;
            in.messages.push_back(msg);
        };
        add("system",    "You are a helpful assistant");
        add("user",      "Hello");
        add("assistant", "Hi there");
        add("user",      "How are you?");
        auto out = common_chat_templates_apply(tmpls, in);

        for (const auto & d : out.message_delimiters.delimiters) {
            if (d.role == COMMON_CHAT_ROLE_USER && !d.delimiter.empty()) {
                delims.delimiters.push_back(d);
            }
        }
        delims.tokenize(vocab);
        has_user_delim = !delims.delimiters.empty() && !delims.delimiters[0].tokens.empty();

        if (!has_user_delim) {
            // the text between an assistant message and the next user message, from its last role marker shared with
            // the text before an assistant message (e.g. "<|im_start|>" of "<|im_end|>\n<|im_start|>user\n")
            const std::string s = out.prompt.str();
            const size_t a  = s.find("Hi there");
            const size_t u2 = a == std::string::npos ? a : s.find("How are you?", a);
            if (u2 != std::string::npos) {
                const auto tu = common_tokenize(vocab, s.substr(a + 8, u2 - a - 8), false, true);
                const auto ta = common_tokenize(vocab, s.substr(u2 + 12),           false, true);
                size_t cp = 0;
                while (cp < tu.size() && cp < ta.size() && tu[cp] == ta[cp]) {
                    cp++;
                }
                int k = -1;
                for (size_t i = 0; i < cp; ++i) {
                    if (llama_vocab_is_control(vocab, tu[i])) {
                        k = (int) i;
                    }
                }
                if (k >= 0 && cp < tu.size()) {
                    common_chat_msg_delimiter d;
                    d.role   = COMMON_CHAT_ROLE_USER;
                    d.tokens = llama_tokens(tu.begin() + k, tu.end());
                    for (auto tok : d.tokens) {
                        d.delimiter += common_token_to_piece(vocab, tok, true);
                    }
                    delims.delimiters = { d };
                    has_user_delim = true;
                }
            }
        }
    } catch (const std::exception & e) {
        CMP_WRN("chat template probe failed: %s\n", e.what());
    }

    if (has_user_delim) {
        CMP_INF("user turn marker: '%s' (%zu tokens)\n", delims.delimiters[0].delimiter.c_str(), delims.delimiters[0].tokens.size());
    } else {
        CMP_WRN("%s", "no user turn marker found in the chat template: only the first token and the window are always kept\n");
    }

    if (!params.log.empty()) {
        flog = fopen(params.log.c_str(), "a");
        if (!flog) {
            CMP_WRN("cannot open the log file '%s'\n", params.log.c_str());
        }
    }

    CMP_INF("enabled: at %d%%, to %d%%, window %d, unit %s, keep-turns %d, rank %s, prefix map %s\n",
            params.at, params.to, params.window, params.unit.c_str(), params.keep_turns, params.rank.c_str(),
            params.map ? "on" : "off");

    enabled = true;
    return true;
}

int32_t server_compact::n_at(int32_t n_ctx) const {
    return std::max<int32_t>(1, (int32_t) ((int64_t) n_ctx*params.at/100));
}

int32_t server_compact::n_to(int32_t n_ctx) const {
    return std::max<int32_t>(1, (int32_t) ((int64_t) n_ctx*params.to/100));
}

int32_t server_compact::apply_map(llama_tokens & toks) const {
    int32_t removed = 0;
    for (size_t round = 0; round < map.size(); ++round) {
        const map_entry * best = nullptr;
        for (const auto & e : map) {
            if (e.n_orig <= (int32_t) toks.size() && (!best || e.n_orig > best->n_orig) && fnv1a(toks, e.n_orig) == e.hash) {
                best = &e;
            }
        }
        if (!best) {
            break;
        }
        llama_tokens out = best->comp;
        out.insert(out.end(), toks.begin() + best->n_orig, toks.end());
        removed += (int32_t) (toks.size() - out.size());
        toks.swap(out);
    }
    return removed;
}

bool server_compact::decode(llama_seq_id seq_id, const llama_tokens & toks, int32_t p0, int32_t p1) {
    const int32_t n_batch = (int32_t) llama_n_batch(ctx);
    llama_batch_ext * batch = llama_batch_ext_init(ctx);
    bool ok = batch != nullptr;
    for (int32_t p = p0; p < p1 && ok; p += n_batch) {
        llama_batch_ext_clear(batch);
        const int32_t n = std::min(n_batch, p1 - p);
        for (int32_t i = 0; i < n && ok; ++i) {
            const int32_t   idx = llama_batch_ext_add_token(batch, seq_id, toks[p + i]);
            const llama_pos pos = p + i;
            ok = idx >= 0 && llama_batch_ext_set_pos(batch, idx, &pos);
        }
        ok = ok && llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) == 0;
    }
    if (batch) {
        llama_batch_ext_free(batch);
    }
    return ok;
}

bool server_compact::score(llama_seq_id seq_id, const llama_tokens & toks, int32_t n_cached, int32_t n_win0,
                           std::vector<double> & score_out) {
    const int32_t n = (int32_t) toks.size();
    if (!decode(seq_id, toks, n_cached, n_win0)) {
        return false;
    }
    cap_score.assign(n, 0.0);
    cap_seq      = seq_id;
    cap_n_layers = 0;
    capturing    = true;
    const bool ok = decode(seq_id, toks, n_win0, n);
    capturing    = false;
    score_out    = std::move(cap_score);
    cap_score.clear();
    if (ok && cap_n_layers == 0) {
        CMP_WRN("%s", "no attention layer could be scored (unsupported cache or attention type)\n");
    }
    return ok && cap_n_layers > 0;
}

static std::string json_str(const std::string & s) {
    std::string r = "\"";
    for (unsigned char c : s) {
        switch (c) {
            case '"':  r += "\\\""; break;
            case '\\': r += "\\\\"; break;
            case '\n': r += "\\n";  break;
            case '\r': r += "\\r";  break;
            case '\t': r += "\\t";  break;
            default:
                if (c < 0x20) {
                    char b[8];
                    snprintf(b, sizeof(b), "\\u%04x", c);
                    r += b;
                } else {
                    r += (char) c;
                }
        }
    }
    return r + "\"";
}

void server_compact::bounds(const llama_tokens & toks, int32_t n_win, std::vector<int32_t> & user_pos,
                            int32_t & prefix_end, int32_t & tail0) const {
    const int32_t n = (int32_t) toks.size();
    user_pos.clear();
    if (has_user_delim) {
        for (const auto & sp : delims.split(toks).spans) {
            if (sp.role == COMMON_CHAT_ROLE_USER) {
                user_pos.push_back((int32_t) sp.pos);
            }
        }
    }
    prefix_end = user_pos.empty() ? 1 : std::max<int32_t>(1, user_pos[0]);
    tail0 = n - n_win;
    if (params.keep_turns > 0 && !user_pos.empty()) {
        const size_t k = std::min<size_t>(params.keep_turns, user_pos.size());
        tail0 = std::min(tail0, user_pos[user_pos.size() - k]);
    }
    tail0 = std::max(tail0, std::min(prefix_end, n));
}

bool server_compact::select(const llama_tokens & toks, const std::vector<double> & score, int32_t n_ctx, int32_t n_win,
                            int id_slot, const char * when, server_compact_result & res) {
    const int32_t n = (int32_t) toks.size();

    std::vector<std::string> piece(n);
    std::vector<uint8_t>     marker(n);
    for (int32_t i = 0; i < n; ++i) {
        piece[i]  = common_token_to_piece(vocab, toks[i], true);
        marker[i] = (llama_vocab_get_attr(vocab, toks[i]) & (LLAMA_TOKEN_ATTR_CONTROL | LLAMA_TOKEN_ATTR_USER_DEFINED)) != 0;
    }

    // units
    struct unit { int32_t b, e; double s; bool forced, keep; };
    std::vector<unit> units;
    {
        const bool word  = params.unit == "word";
        const bool chunk = params.unit.rfind("chunk:", 0) == 0;
        int32_t b = 0;
        for (int32_t i = 0; i < n; ++i) {
            if (word && i > b) {
                const unsigned char c0 = piece[i].empty() ? 0 : (unsigned char) piece[i][0];
                if (c0 == ' ' || c0 == '\n' || c0 == '\t' || marker[i] || marker[i - 1]) {
                    units.push_back({ b, i, 0.0, false, false });
                    b = i;
                }
            }
            const int32_t len = i + 1 - b;
            bool end = i == n - 1 || len >= n_chunk;
            if (!word && !chunk) {
                end = end || piece[i].find('\n') != std::string::npos;
            }
            if (end) {
                units.push_back({ b, i + 1, 0.0, false, false });
                b = i + 1;
            }
        }
    }

    // always kept: up to the first user turn, the last N user turns, the window, role markers
    std::vector<int32_t> user_pos;
    int32_t prefix_end = 1;
    int32_t tail0      = n;
    bounds(toks, n_win, user_pos, prefix_end, tail0);

    int32_t n_forced = 0;
    for (auto & u : units) {
        u.s = std::accumulate(score.begin() + u.b, score.begin() + u.e, 0.0);
        u.forced = u.b < prefix_end || u.e > tail0 ||
                   std::any_of(marker.begin() + u.b, marker.begin() + u.e, [](uint8_t x) { return x != 0; });
        u.keep = u.forced;
        if (u.forced) {
            n_forced += u.e - u.b;
        }
    }

    std::vector<size_t> order;
    for (size_t i = 0; i < units.size(); ++i) {
        if (!units[i].forced) {
            order.push_back(i);
        }
    }
    if (order.empty()) {
        return false;
    }
    auto key = [&](const unit & u) {
        if (params.rank == "recent") {
            return (double) u.b;
        }
        if (params.rank == "sum") {
            return u.s;
        }
        return u.s/(u.e - u.b);
    };
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return key(units[a]) > key(units[b]); });

    int32_t avail = std::max(0, n_to(n_ctx) - n_forced);
    for (size_t i : order) {
        const int32_t len = units[i].e - units[i].b;
        if (len <= avail) {
            units[i].keep = true;
            avail -= len;
        }
    }

    res = {};
    int32_t drop_end = 0;
    for (const auto & u : units) {
        if (u.keep) {
            res.tokens.insert(res.tokens.end(), toks.begin() + u.b, toks.begin() + u.e);
        } else {
            if (res.n_first_drop < 0) {
                res.n_first_drop = u.b;
            }
            res.n_dropped += u.e - u.b;
            drop_end = u.e;
        }
    }
    if (res.n_dropped == 0) {
        return false;
    }

    // map entry: the original prefix up to the first user turn after the last dropped unit (or that unit's end),
    // so that a re-rendered generation prompt or reply after it does not matter
    int32_t n_key = drop_end;
    for (int32_t p : user_pos) {
        if (p >= drop_end) {
            n_key = p;
            break;
        }
    }
    if (params.map) {
        map_entry e;
        e.hash   = fnv1a(toks, n_key);
        e.n_orig = n_key;
        e.comp.assign(res.tokens.begin(), res.tokens.begin() + (n_key - res.n_dropped));
        map.erase(std::remove_if(map.begin(), map.end(), [&](const map_entry & x) { return x.hash == e.hash; }), map.end());
        map.push_back(std::move(e));
        if (map.size() > MAP_MAX) {
            map.erase(map.begin());
        }
    }

    CMP_INF("slot %d (%s): %d -> %d tokens, dropped %d in %zu units, forced %d, first drop at %d, map key %d tokens, %d user turns\n",
            id_slot, when, n, (int32_t) res.tokens.size(), res.n_dropped,
            (size_t) std::count_if(units.begin(), units.end(), [](const unit & u) { return !u.keep; }),
            n_forced, res.n_first_drop, n_key, (int32_t) user_pos.size());

    if (flog) {
        std::string s = "{\"time\":" + std::to_string((long long) time(nullptr)) +
            ",\"slot\":" + std::to_string(id_slot) + ",\"when\":" + json_str(when) +
            ",\"n_ctx\":" + std::to_string(n_ctx) + ",\"n_before\":" + std::to_string(n) +
            ",\"n_after\":" + std::to_string(res.tokens.size()) + ",\"n_dropped\":" + std::to_string(res.n_dropped) +
            ",\"n_forced\":" + std::to_string(n_forced) + ",\"window\":" + std::to_string(n_win) +
            ",\"prefix_end\":" + std::to_string(prefix_end) + ",\"tail0\":" + std::to_string(tail0) +
            ",\"rank\":" + json_str(params.rank) + ",\"unit\":" + json_str(params.unit) + ",\"units\":[";
        for (size_t i = 0; i < units.size(); ++i) {
            const auto & u = units[i];
            std::string text;
            for (int32_t t = u.b; t < u.e; ++t) {
                text += piece[t];
            }
            char num[64];
            snprintf(num, sizeof(num), "%.6g", u.s);
            s += std::string(i ? "," : "") + "{\"b\":" + std::to_string(u.b) + ",\"e\":" + std::to_string(u.e) +
                 ",\"score\":" + num + ",\"keep\":" + (u.keep ? "1" : "0") + ",\"forced\":" + (u.forced ? "1" : "0") +
                 ",\"text\":" + json_str(text) + "}";
        }
        s += "]}\n";
        fputs(s.c_str(), flog);
        fflush(flog);
    }

    return true;
}
