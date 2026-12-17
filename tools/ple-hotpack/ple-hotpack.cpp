// llama-ple-hotpack: rewrite a cut-table qwen4exp GGUF with its kept n-gram rows stored in order of use (most hits first).
//
// The PLE table is mapped lazily, so each gathered row faults in its own page. With the kept rows in id order the rows
// that take most lookups are spread over the whole table; stored first, they fill a few MB and a prefix of the table
// can be warmed at load (--ple-warm). The model output does not change: the key <arch>.ple.cut_pos tells the lookup
// where each kept row is stored (kept row cut_rows[i] at table row cut_pos[i]).
//
// usage: llama-ple-hotpack IN.gguf COUNTS.npy OUT.gguf
//   COUNTS.npy: one hit count per ORIGINAL table row id (1-D, little-endian i4/u4/i8/u8/f4/f8), e.g. lookup counts of
//   the n-gram hashes over domain text. Ties keep id order. Every other key and tensor is copied byte for byte.

#include "gguf.h"
#include "ggml.h"

#include <algorithm>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

static std::vector<double> load_npy_1d(const char * path, size_t & n_out) {
    FILE * f = fopen(path, "rb");
    if (!f) throw std::runtime_error(std::string("cannot open ") + path);
    char magic[6]; unsigned char ver[2];
    if (fread(magic, 1, 6, f) != 6 || memcmp(magic, "\x93NUMPY", 6) != 0 || fread(ver, 1, 2, f) != 2) {
        throw std::runtime_error("not a .npy file");
    }
    uint32_t hlen = 0;
    if (ver[0] == 1) { uint16_t h; if (fread(&h, 2, 1, f) != 1) throw std::runtime_error("npy header"); hlen = h; }
    else             { if (fread(&hlen, 4, 1, f) != 1) throw std::runtime_error("npy header"); }
    std::string hdr(hlen, '\0');
    if (fread(hdr.data(), 1, hlen, f) != hlen) throw std::runtime_error("npy header");
    if (hdr.find("'fortran_order': False") == std::string::npos) throw std::runtime_error("npy: fortran order not supported");
    const size_t d = hdr.find("'descr': '");
    if (d == std::string::npos) throw std::runtime_error("npy: no descr");
    const std::string descr = hdr.substr(d + 10, 3);
    const size_t s = hdr.find("'shape': (");
    if (s == std::string::npos) throw std::runtime_error("npy: no shape");
    const size_t n = strtoull(hdr.c_str() + s + 10, nullptr, 10);
    {   // shape "(n,)" is 1-D; "(n, m)" has a digit after the comma
        const std::string shp = hdr.substr(s + 10, hdr.find(')', s + 10) - (s + 10));
        const size_t c = shp.find(',');
        if (c != std::string::npos && shp.find_first_of("0123456789", c) != std::string::npos) {
            throw std::runtime_error("npy: counts must be 1-D");
        }
    }
    std::vector<double> out(n);
    auto rd = [&](auto tag) {
        using T = decltype(tag);
        std::vector<T> buf(1 << 20);
        for (size_t i = 0; i < n; i += buf.size()) {
            const size_t m = std::min(buf.size(), n - i);
            if (fread(buf.data(), sizeof(T), m, f) != m) throw std::runtime_error("npy: short read");
            for (size_t j = 0; j < m; ++j) out[i + j] = (double) buf[j];
        }
    };
    if      (descr == "<i4") rd(int32_t{});
    else if (descr == "<u4") rd(uint32_t{});
    else if (descr == "<i8") rd(int64_t{});
    else if (descr == "<u8") rd(uint64_t{});
    else if (descr == "<f4") rd(float{});
    else if (descr == "<f8") rd(double{});
    else throw std::runtime_error("npy: unsupported dtype " + descr);
    fclose(f);
    n_out = n;
    return out;
}

static void copy_range(FILE * in, FILE * out, size_t off, size_t len, std::vector<char> & buf) {
    if (fseeko(in, (off_t) off, SEEK_SET) != 0) throw std::runtime_error("seek failed");
    while (len > 0) {
        const size_t m = std::min(len, buf.size());
        if (fread(buf.data(), 1, m, in) != m) throw std::runtime_error("short read");
        if (fwrite(buf.data(), 1, m, out) != m) throw std::runtime_error("short write");
        len -= m;
    }
}

int main(int argc, char ** argv) {
    if (argc != 4) {
        fprintf(stderr, "usage: %s IN.gguf COUNTS.npy OUT.gguf\n", argv[0]);
        return 1;
    }
    const char * fin = argv[1]; const char * fcounts = argv[2]; const char * fout = argv[3];
    try {
        ggml_context * meta = nullptr;
        gguf_init_params ip = { /*.no_alloc =*/ true, /*.ctx =*/ &meta };
        gguf_context * ctx = gguf_init_from_file(fin, ip);
        if (!ctx) throw std::runtime_error("cannot read GGUF");
        const size_t data_off_in = gguf_get_data_offset(ctx);

        const int64_t ka = gguf_find_key(ctx, "general.architecture");
        if (ka < 0) throw std::runtime_error("no general.architecture");
        const std::string arch = gguf_get_val_str(ctx, ka);
        const std::string k_rows = arch + ".ple.cut_rows", k_pos = arch + ".ple.cut_pos";
        if (gguf_find_key(ctx, k_pos.c_str()) >= 0) throw std::runtime_error("input already has " + k_pos);
        const int64_t kr = gguf_find_key(ctx, k_rows.c_str());
        if (kr < 0 || gguf_get_arr_type(ctx, kr) != GGUF_TYPE_UINT32) throw std::runtime_error("no u32 " + k_rows + ": not a cut table");
        const size_t K = gguf_get_arr_n(ctx, kr);
        const uint32_t * rows = (const uint32_t *) gguf_get_arr_data(ctx, kr);
        for (size_t i = 1; i < K; ++i) if (rows[i] <= rows[i - 1]) throw std::runtime_error("cut_rows not sorted/unique");

        size_t n_counts = 0;
        const std::vector<double> counts = load_npy_1d(fcounts, n_counts);
        if (rows[K - 1] >= n_counts) throw std::runtime_error("counts shorter than the original row ids");

        // storage slot s holds kept index order[s]: most hits first, ties in id order (stable sort over id-sorted indices)
        std::vector<uint32_t> order(K);
        std::iota(order.begin(), order.end(), 0u);
        std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return counts[rows[a]] > counts[rows[b]]; });
        std::vector<uint32_t> pos(K);
        for (size_t s = 0; s < K; ++s) pos[order[s]] = (uint32_t) s;
        {
            double tot = 0; for (size_t i = 0; i < K; ++i) tot += counts[rows[i]];
            const double fr[3] = {0.5, 0.9, 0.99}; int fi = 0; double cum = 0;
            for (size_t s = 0; s < K && fi < 3; ++s) {
                cum += counts[rows[order[s]]];
                while (fi < 3 && cum >= fr[fi] * tot) { printf("%.0f%% of counted hits on kept rows: first %zu stored rows\n", fr[fi]*100, s + 1); ++fi; }
            }
        }

        const int64_t ti = gguf_find_tensor(ctx, "per_layer_token_embd.weight");
        if (ti < 0) throw std::runtime_error("no per_layer_token_embd.weight");
        const ggml_tensor * tt = ggml_get_tensor(meta, "per_layer_token_embd.weight");
        const size_t t_off = gguf_get_tensor_offset(ctx, ti), t_size = gguf_get_tensor_size(ctx, ti);
        const size_t n_rows = (size_t) tt->ne[1], rb = t_size / n_rows;
        if (rb * n_rows != t_size || n_rows < K) throw std::runtime_error("unexpected table shape");
        printf("table %s rows %zu kept %zu bytes/row %zu\n", ggml_type_name(tt->type), n_rows, K, rb);

        gguf_set_arr_data(ctx, k_pos.c_str(), GGUF_TYPE_UINT32, pos.data(), K);

        FILE * in = fopen(fin, "rb"); FILE * out = fopen(fout, "wb");
        if (!in || !out) throw std::runtime_error("cannot open input/output file");
        if (!gguf_write_to_file_ptr(ctx, out, /*only_meta =*/ true)) throw std::runtime_error("meta write failed");

        // data section: verbatim, except the kept rows of the table, which are written in storage order
        fseeko(in, 0, SEEK_END); const size_t fsize = (size_t) ftello(in);
        std::vector<char> buf(64u << 20);
        copy_range(in, out, data_off_in, t_off, buf);                               // tensors before the table
        std::vector<char> kept(K * rb);
        if (fseeko(in, (off_t) (data_off_in + t_off), SEEK_SET) != 0 || fread(kept.data(), 1, kept.size(), in) != kept.size()) {
            throw std::runtime_error("table read failed");
        }
        std::vector<char> row_buf(rb * 65536);
        for (size_t s = 0; s < K; s += 65536) {
            const size_t m = std::min<size_t>(65536, K - s);
            for (size_t j = 0; j < m; ++j) memcpy(row_buf.data() + j * rb, kept.data() + (size_t) order[s + j] * rb, rb);
            if (fwrite(row_buf.data(), 1, m * rb, out) != m * rb) throw std::runtime_error("short write");
        }
        copy_range(in, out, data_off_in + t_off + K * rb, fsize - (data_off_in + t_off + K * rb), buf); // fallback rows, later tensors
        fclose(in); fclose(out);
        gguf_free(ctx); ggml_free(meta);

        // check: reopen, cut_pos round-trips, and 100k kept rows sit where cut_pos says
        ggml_context * m2 = nullptr;
        gguf_init_params ip2 = { true, &m2 };
        gguf_context * c2 = gguf_init_from_file(fout, ip2);
        if (!c2) throw std::runtime_error("output does not parse");
        const int64_t kp = gguf_find_key(c2, k_pos.c_str());
        const uint32_t * p2 = (const uint32_t *) gguf_get_arr_data(c2, kp);
        FILE * o2 = fopen(fout, "rb");
        const size_t base2 = gguf_get_data_offset(c2) + gguf_get_tensor_offset(c2, gguf_find_tensor(c2, "per_layer_token_embd.weight"));
        std::vector<char> r2(rb); size_t bad = 0;
        for (size_t c = 0; c < 100000; ++c) {
            const size_t i = (size_t) ((c * 2654435761ull) % K);
            fseeko(o2, (off_t) (base2 + (size_t) p2[i] * rb), SEEK_SET);
            if (fread(r2.data(), 1, rb, o2) != rb || memcmp(r2.data(), kept.data() + i * rb, rb) != 0) ++bad;
        }
        fclose(o2); gguf_free(c2); ggml_free(m2);
        printf("check: 100000 kept rows %s; wrote %s\n", bad ? "MISMATCH" : "OK", fout);
        return bad ? 2 : 0;
    } catch (const std::exception & e) {
        fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
