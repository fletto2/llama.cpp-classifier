// llama-probe: the meaning direction of a phrase and its neighbours, as a measure of what the model knows about it.
//
// It automates the pooled "late-readout" step of the definition-replacement experiments (a phrase such as the Z80
// "XOR A" definition -> a direction -> the tokens it reads out as): the residual stream l_out over a late band of
// layers, mean-pooled over the phrase's tokens without position 0 (the attention sink), optionally centred on a
// corpus mean, then read out by cosine against the output (unembedding) rows. The last-token logit lens reads what
// comes next, not the phrase's meaning; the pooled band state reads its semantic field and separates controls.
//
//   llama-probe -m model.gguf (-p "text" | --prompts in.jsonl) [--controls ctl.jsonl] [--band LO-HI] [--topk K]
//               [--mean-text corpus.txt [--mean-cache file] [--mean-chunks N]] [--no-gamma] [--out out.jsonl]
//               [--vectors prefix] [-ngl N] [-t N] [-c N]
//
// JSONL items: {"id": ..., "text": "..."}. Per item, one JSON line:
//   n_tok, nll (mean nats per predicted token of the item itself: how familiar the text is),
//   readout (top-k tokens by cosine, item tokens and control tokens excluded), sharp (z of the top-k cosines against
//   all rows: a concentrated readout), echo (how many of the item's own tokens are in the raw top-k: lexical echo),
//   layer_agree (mean cosine between the band layers' pooled states: a stable direction), ctrl (cosine with each
//   control's direction), and the band used.
// --vectors writes prefix.f32 (n x n_embd, the centred pooled directions) and prefix.ids.txt.
// Band default: layers round(0.56 n_layer) .. round(0.75 n_layer) (Qwen3-8B: 20-27, the band of the experiments).

#include "arg.h"
#include "classifier.h"
#include "common.h"
#include "llama.h"

#include "../../src/llama-model.h"   // output / output_norm / tok_embd tensors

#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

using json = nlohmann::ordered_json;

[[noreturn]] static void fatal(const std::string & msg) {
    fprintf(stderr, "llama-probe: %s\n", msg.c_str());
    exit(1);
}

struct args_t {
    std::string model, prompt, prompts, controls, mean_text, mean_cache, out, vectors, band;
    int32_t ngl = 0, threads = 4, n_ctx = 512, topk = 20, mean_chunks = 32;
    bool gamma = true, latin = false;
};

static void usage() {
    fprintf(stderr,
        "usage: llama-probe -m model.gguf (-p TEXT | --prompts in.jsonl) [--controls ctl.jsonl] [--band LO-HI] [--topk K]\n"
        "                   [--mean-text corpus.txt [--mean-cache file] [--mean-chunks N]] [--no-gamma] [--latin] [--out out.jsonl]\n"
        "                   [--vectors prefix] [-ngl N] [-t N] [-c N]\n");
    exit(1);
}

static args_t parse(int argc, char ** argv) {
    args_t a;
    for (int i = 1; i < argc; i++) {
        const std::string k = argv[i];
        auto val = [&]() -> std::string { if (i + 1 >= argc) usage(); return argv[++i]; };
        if (k == "-m" || k == "--model") a.model = val();
        else if (k == "-p" || k == "--prompt") a.prompt = val();
        else if (k == "--prompts") a.prompts = val();
        else if (k == "--controls") a.controls = val();
        else if (k == "--band") a.band = val();
        else if (k == "--topk") a.topk = std::stoi(val());
        else if (k == "--mean-text") a.mean_text = val();
        else if (k == "--mean-cache") a.mean_cache = val();
        else if (k == "--mean-chunks") a.mean_chunks = std::stoi(val());
        else if (k == "--no-gamma") a.gamma = false;
        else if (k == "--latin") a.latin = true;
        else if (k == "--out") a.out = val();
        else if (k == "--vectors") a.vectors = val();
        else if (k == "-ngl" || k == "--n-gpu-layers") a.ngl = std::stoi(val());
        else if (k == "-t" || k == "--threads") a.threads = std::stoi(val());
        else if (k == "-c" || k == "--ctx-size") a.n_ctx = std::stoi(val());
        else usage();
    }
    if (a.model.empty() || (a.prompt.empty() && a.prompts.empty())) usage();
    return a;
}

struct item { std::string id, text; };

static std::vector<item> read_jsonl(const std::string & path) {
    std::ifstream f(path);
    if (!f) fatal("cannot read " + path);
    std::vector<item> out;
    std::string line;
    while (std::getline(f, line)) {
        if (line.empty()) continue;
        const json j = json::parse(line);
        item it;
        it.text = j.at("text").get<std::string>();
        it.id = j.contains("id") ? (j["id"].is_string() ? j["id"].get<std::string>() : j["id"].dump()) : std::to_string(out.size());
        out.push_back(it);
    }
    return out;
}

// one tensor to host floats, rows of ne[0]
static std::vector<float> to_f32(const ggml_tensor * t) {
    std::vector<uint8_t> raw(ggml_nbytes(t));
    ggml_backend_tensor_get(t, raw.data(), 0, raw.size());
    const int64_t n = ggml_nelements(t);
    std::vector<float> out(n);
    if (t->type == GGML_TYPE_F32) {
        memcpy(out.data(), raw.data(), n * sizeof(float));
        return out;
    }
    const auto * tr = ggml_get_type_traits(t->type);
    if (!tr->to_float) fatal(std::string("no dequantizer for ") + ggml_type_name(t->type));
    const int64_t ne0 = t->ne[0], nrows = n / ne0;
    for (int64_t r = 0; r < nrows; r++) {
        tr->to_float(raw.data() + r * t->nb[1], out.data() + r * ne0, ne0);
    }
    return out;
}

// every code point ASCII or Latin-1 / Latin Extended-A/B (U+0000..U+024F), and valid UTF-8
static bool latin_piece(const std::string & p) {
    size_t i = 0;
    bool any = false;
    while (i < p.size()) {
        const unsigned char c = p[i];
        uint32_t cp; int n;
        if (c < 0x80) { cp = c; n = 1; }
        else if ((c & 0xE0) == 0xC0) { cp = c & 0x1F; n = 2; }
        else if ((c & 0xF0) == 0xE0) { cp = c & 0x0F; n = 3; }
        else if ((c & 0xF8) == 0xF0) { cp = c & 0x07; n = 4; }
        else return false;
        if (i + n > p.size()) return false;
        for (int k = 1; k < n; k++) { if ((p[i + k] & 0xC0) != 0x80) return false; cp = (cp << 6) | (p[i + k] & 0x3F); }
        if (cp > 0x24F) return false;
        if (cp > ' ') any = true;
        i += n;
    }
    return any;
}

static double dot(const float * a, const float * b, int64_t n) {
    double s = 0;
    for (int64_t i = 0; i < n; i++) s += (double) a[i] * b[i];
    return s;
}

struct prober {
    llama_model * model = nullptr;
    llama_context * ctx = nullptr;
    const llama_vocab * vocab = nullptr;
    common_classifier_capture cap;
    int32_t n_embd = 0, n_vocab = 0, n_ctx = 0;
    std::vector<int32_t> layers;          // feature after L layers (l_out-<L-1>)
    bool all_rows = false;                // the band reaches the last layer, where only output rows are kept
    std::vector<float> U;                 // n_vocab x n_embd, centred on the mean row
    std::vector<float> Unorm;             // row norms of the centred U
    std::vector<float> gamma;             // output_norm weight (or empty)
    std::vector<float> mean;              // corpus mean of the band-pooled state (or empty)

    prober(const args_t & a) {
        llama_model_params mp = llama_model_default_params();
        mp.n_gpu_layers = a.ngl;
        model = llama_model_load_from_file(a.model.c_str(), mp);
        if (!model) fatal("cannot load " + a.model);
        vocab = llama_model_get_vocab(model);
        n_embd = llama_model_n_embd(model);
        n_vocab = llama_vocab_n_tokens(vocab);
        const int32_t n_layer = llama_model_n_layer(model);
        int32_t lo = (int32_t) std::lround(0.56 * n_layer), hi = (int32_t) std::lround(0.75 * n_layer);
        if (!a.band.empty()) {
            const auto p = a.band.find('-');
            if (p == std::string::npos) fatal("--band LO-HI");
            lo = std::stoi(a.band.substr(0, p)); hi = std::stoi(a.band.substr(p + 1));
        }
        if (lo < 1 || hi > n_layer || lo > hi) fatal("band outside 1.." + std::to_string(n_layer));
        for (int32_t L = lo; L <= hi; L++) layers.push_back(L);
        all_rows = hi == n_layer;
        cap.set_layers(n_embd, layers);
        n_ctx = a.n_ctx;
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx = n_ctx; cp.n_batch = n_ctx; cp.n_ubatch = n_ctx; cp.n_seq_max = 1;
        cp.n_threads = a.threads; cp.n_threads_batch = a.threads;
        cp.cb_eval = common_classifier_capture::cb_eval;
        cp.cb_eval_user_data = &cap;
        ctx = llama_init_from_model(model, cp);
        if (!ctx) fatal("cannot create a context");

        const ggml_tensor * out_t = model->output ? model->output : model->tok_embd;
        if (!out_t || out_t->ne[0] != n_embd) fatal("no output matrix of width n_embd");
        fprintf(stderr, "llama-probe: band %d-%d of %d layers, readout rows %s (%s), %d x %d\n", lo, hi, n_layer,
                out_t->name, ggml_type_name(out_t->type), n_vocab, n_embd);
        U = to_f32(out_t);
        if ((int64_t) U.size() < (int64_t) n_vocab * n_embd) fatal("output matrix smaller than the vocabulary");
        std::vector<double> mu(n_embd, 0.0);
        for (int32_t v = 0; v < n_vocab; v++) for (int32_t j = 0; j < n_embd; j++) mu[j] += U[(int64_t) v * n_embd + j];
        for (auto & m : mu) m /= n_vocab;
        Unorm.resize(n_vocab);
        for (int32_t v = 0; v < n_vocab; v++) {
            float * r = U.data() + (int64_t) v * n_embd;
            for (int32_t j = 0; j < n_embd; j++) r[j] -= (float) mu[j];
            Unorm[v] = (float) std::sqrt(dot(r, r, n_embd)) + 1e-9f;
        }
        if (a.gamma && model->output_norm) gamma = to_f32(model->output_norm);
        if (a.latin) {
            nonlatin.assign(n_vocab, 0);
            int nl = 0;
            for (int32_t v = 0; v < n_vocab; v++) if (!latin_piece(common_token_to_piece(vocab, v, true))) { nonlatin[v] = 1; nl++; }
            fprintf(stderr, "llama-probe: --latin drops %d of %d tokens from the readout\n", nl, n_vocab);
        }
    }
    ~prober() { llama_free(ctx); llama_model_free(model); }

    llama_tokens tokens_of(const std::string & text) {
        llama_tokens t = common_tokenize(vocab, text, true, true);
        if ((int32_t) t.size() > n_ctx) t.resize(n_ctx);
        return t;
    }

    // forward with logits for every position; returns mean NLL of tokens 1..n-1
    double run(const llama_tokens & t, bool logits = true) {
        cap.reset();
        llama_memory_clear(llama_get_memory(ctx), true);
        common_batch b(ctx);
        for (size_t i = 0; i < t.size(); i++) b.add(t[i], (llama_pos) i, 0, logits || all_rows || i + 1 == t.size());
        const int32_t ret = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b.get());
        if (!cap.error.empty()) fatal(cap.error);
        if (ret != 0) fatal("decode failed");
        double nll = 0; int n = 0;
        for (size_t i = 0; logits && i + 1 < t.size(); i++) {
            const float * lg = llama_get_logits_ith(ctx, (int32_t) i);
            float mx = lg[0];
            for (int32_t v = 1; v < n_vocab; v++) mx = std::max(mx, lg[v]);
            double s = 0;
            for (int32_t v = 0; v < n_vocab; v++) s += std::exp((double) lg[v] - mx);
            nll += (std::log(s) + mx) - lg[t[i + 1]];
            n++;
        }
        return n ? nll / n : NAN;
    }

    // band-pooled state (mean1 per layer, averaged over the band), and the per-layer states
    std::vector<float> pooled(std::vector<std::vector<float>> * per_layer = nullptr) {
        std::vector<float> s(n_embd, 0.0f), v;
        for (int32_t L : layers) {
            cap.get(L, COMMON_CLASSIFIER_POOL_MEAN1, v);
            for (int32_t j = 0; j < n_embd; j++) s[j] += v[j] / layers.size();
            if (per_layer) per_layer->push_back(v);
        }
        return s;
    }

    void build_mean(const args_t & a) {
        if (!a.mean_cache.empty()) {
            std::ifstream f(a.mean_cache, std::ios::binary);
            if (f) {
                int32_t d = 0, lo = 0, hi = 0;
                f.read((char *) &d, 4); f.read((char *) &lo, 4); f.read((char *) &hi, 4);
                if (d == n_embd && lo == layers.front() && hi == layers.back()) {
                    mean.resize(n_embd);
                    f.read((char *) mean.data(), n_embd * sizeof(float));
                    fprintf(stderr, "llama-probe: corpus mean from %s\n", a.mean_cache.c_str());
                    return;
                }
            }
        }
        std::ifstream f(a.mean_text);
        if (!f) fatal("cannot read " + a.mean_text);
        std::stringstream ss; ss << f.rdbuf();
        const llama_tokens all = common_tokenize(vocab, ss.str(), false, false);
        std::vector<double> acc(n_embd, 0.0);
        int n = 0;
        for (size_t off = 0; off + 64 < all.size() && n < a.mean_chunks; off += n_ctx - 1, n++) {
            llama_tokens t{llama_vocab_bos(vocab)};
            t.insert(t.end(), all.begin() + off, all.begin() + std::min(all.size(), off + n_ctx - 1));
            run(t, false);   // the mean needs the band states only
            const auto p = pooled();
            for (int32_t j = 0; j < n_embd; j++) acc[j] += p[j];
        }
        if (n == 0) fatal("--mean-text is too short");
        mean.resize(n_embd);
        for (int32_t j = 0; j < n_embd; j++) mean[j] = (float) (acc[j] / n);
        fprintf(stderr, "llama-probe: corpus mean over %d chunks of %d tokens\n", n, n_ctx);
        if (!a.mean_cache.empty()) {
            std::ofstream o(a.mean_cache, std::ios::binary);
            const int32_t hdr[3] = {n_embd, layers.front(), layers.back()};
            o.write((const char *) hdr, sizeof(hdr));
            o.write((const char *) mean.data(), n_embd * sizeof(float));
        }
    }

    std::vector<float> centred(std::vector<float> v) const {
        if (!mean.empty()) for (int32_t j = 0; j < n_embd; j++) v[j] -= mean[j];
        return v;
    }
    std::vector<float> readout_vec(const std::vector<float> & c) const {
        std::vector<float> r = c;
        if (!gamma.empty()) for (int32_t j = 0; j < n_embd; j++) r[j] *= gamma[j];
        return r;
    }
    std::vector<float> scores(const std::vector<float> & r) const {
        const double rn = std::sqrt(dot(r.data(), r.data(), n_embd)) + 1e-12;
        std::vector<float> s(n_vocab);
        for (int32_t v = 0; v < n_vocab; v++) s[v] = (float) (dot(U.data() + (int64_t) v * n_embd, r.data(), n_embd) / (Unorm[v] * rn));
        return s;
    }
    std::vector<uint8_t> nonlatin;        // --latin: tokens whose piece is not Latin script
    bool skip(llama_token v) const {
        if (!nonlatin.empty() && nonlatin[v]) return true;
        return llama_vocab_get_attr(vocab, v) & (LLAMA_TOKEN_ATTR_CONTROL | LLAMA_TOKEN_ATTR_UNUSED | LLAMA_TOKEN_ATTR_UNKNOWN);
    }
};

static double cosine(const std::vector<float> & a, const std::vector<float> & b) {
    const double na = std::sqrt(dot(a.data(), a.data(), a.size())), nb = std::sqrt(dot(b.data(), b.data(), b.size()));
    return dot(a.data(), b.data(), a.size()) / (na * nb + 1e-12);
}

int main(int argc, char ** argv) {
    const args_t a = parse(argc, argv);
    llama_backend_init();
    prober pr(a);
    if (!a.mean_text.empty()) pr.build_mean(a);

    std::vector<item> items = a.prompt.empty() ? read_jsonl(a.prompts) : std::vector<item>{{"0", a.prompt}};
    std::vector<item> ctrls = a.controls.empty() ? std::vector<item>{} : read_jsonl(a.controls);

    // control directions first (their tokens are excluded from every readout too)
    std::vector<std::vector<float>> cdir;
    std::vector<llama_token> ctoks;
    for (const auto & c : ctrls) {
        const auto t = pr.tokens_of(c.text);
        pr.run(t);
        cdir.push_back(pr.centred(pr.pooled()));
        ctoks.insert(ctoks.end(), t.begin(), t.end());
    }

    FILE * out = a.out.empty() ? stdout : fopen(a.out.c_str(), "w");
    if (!out) fatal("cannot write " + a.out);
    FILE * vf = nullptr; std::ofstream vid;
    if (!a.vectors.empty()) {
        vf = fopen((a.vectors + ".f32").c_str(), "wb");
        vid.open(a.vectors + ".ids.txt");
        if (!vf || !vid) fatal("cannot write " + a.vectors);
    }
    for (const auto & it : items) {
        const auto t = pr.tokens_of(it.text);
        if (t.size() < 2) { fprintf(stderr, "skip %s: fewer than 2 tokens\n", it.id.c_str()); continue; }
        const double nll = pr.run(t);
        std::vector<std::vector<float>> per;
        const auto c = pr.centred(pr.pooled(&per));
        const auto r = pr.readout_vec(c);
        const auto s = pr.scores(r);

        std::vector<int32_t> idx(pr.n_vocab);
        std::iota(idx.begin(), idx.end(), 0);
        const int32_t K = std::min<int32_t>(a.topk, pr.n_vocab);
        // raw top-k (only control/unused tokens removed): how many of the item's own tokens it echoes
        std::vector<int32_t> raw;
        {
            std::vector<int32_t> cand;
            for (int32_t v = 0; v < pr.n_vocab; v++) if (!pr.skip(v)) cand.push_back(v);
            std::partial_sort(cand.begin(), cand.begin() + K, cand.end(), [&](int32_t x, int32_t y) { return s[x] > s[y]; });
            raw.assign(cand.begin(), cand.begin() + K);
        }
        int echo = 0;
        for (int32_t v : raw) if (std::find(t.begin(), t.end(), v) != t.end()) echo++;
        // readout without the item's and the controls' tokens
        std::vector<int32_t> cand;
        for (int32_t v = 0; v < pr.n_vocab; v++) {
            if (pr.skip(v) || std::find(t.begin(), t.end(), v) != t.end() || std::find(ctoks.begin(), ctoks.end(), v) != ctoks.end()) continue;
            cand.push_back(v);
        }
        std::partial_sort(cand.begin(), cand.begin() + K, cand.end(), [&](int32_t x, int32_t y) { return s[x] > s[y]; });
        double m = 0, m2 = 0;
        for (int32_t v = 0; v < pr.n_vocab; v++) { m += s[v]; m2 += (double) s[v] * s[v]; }
        m /= pr.n_vocab; const double sd = std::sqrt(std::max(1e-12, m2 / pr.n_vocab - m * m));
        double topm = 0;
        json ro = json::array();
        for (int32_t i = 0; i < K; i++) {
            const int32_t v = cand[i];
            topm += s[v] / K;
            ro.push_back(json::array({common_token_to_piece(pr.ctx, v), std::round(s[v] * 1000) / 1000}));
        }
        double agree = 0; int np = 0;
        for (size_t i = 0; i < per.size(); i++) for (size_t j = i + 1; j < per.size(); j++) {
            agree += cosine(pr.centred(per[i]), pr.centred(per[j])); np++;
        }
        json cj = json::object();
        for (size_t k = 0; k < cdir.size(); k++) cj[ctrls[k].id] = std::round(cosine(c, cdir[k]) * 1000) / 1000;
        json o = {
            {"id", it.id}, {"n_tok", t.size()}, {"nll", std::round(nll * 1000) / 1000},
            {"sharp", std::round((topm - m) / sd * 100) / 100}, {"echo", echo},
            {"layer_agree", np ? std::round(agree / np * 1000) / 1000 : 1.0},
            {"band", json::array({pr.layers.front(), pr.layers.back()})},
            {"centred", !pr.mean.empty()}, {"readout", ro},
        };
        if (!cdir.empty()) o["ctrl"] = cj;
        fprintf(out, "%s\n", o.dump(-1, ' ', false, json::error_handler_t::replace).c_str());
        fflush(out);
        if (vf) { fwrite(c.data(), sizeof(float), c.size(), vf); vid << it.id << "\n"; }
    }
    if (out != stdout) fclose(out);
    if (vf) fclose(vf);
    llama_backend_free();
    return 0;
}
