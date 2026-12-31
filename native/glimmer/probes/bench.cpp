#include "llama.h"

#include <algorithm>
#include <chrono>
#include <clocale>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

namespace {

struct Config {
    std::string model_path;
    uint32_t n_ctx = 4096;
    bool ctx_explicit = false;
    uint32_t n_batch = 512;
    std::vector<int32_t> prefills = {512, 2048};
    bool prefills_explicit = false;
    bool include_8192 = false;
    std::vector<int32_t> widths = {1, 2, 4, 8, 16};
    int32_t repeats = 6;
    int32_t warmup = 2;
    int32_t n_threads = 4;
    int32_t n_gpu_layers = -1;
    bool swa_full = true;
    ggml_type kv_type = GGML_TYPE_F16;
    bool check_serial = false;
    llama_flash_attn_type flash_attn = LLAMA_FLASH_ATTN_TYPE_AUTO;
};

struct SampleRow {
    int32_t prefill_len = 0;
    int32_t round = 0;
    bool reversed = false;
    int32_t width = 0;
    double elapsed_ms = 0.0;
};

struct SummaryRow {
    int32_t prefill_len = 0;
    int32_t width = 0;
    int32_t n = 0;
    double min_ms = 0.0;
    double median_ms = 0.0;
    double mean_ms = 0.0;
    double max_ms = 0.0;
    double stddev_ms = 0.0;
    double fwd_median_ms = std::numeric_limits<double>::quiet_NaN();
    double rev_median_ms = std::numeric_limits<double>::quiet_NaN();
    double ratio_vs_w1 = std::numeric_limits<double>::quiet_NaN();
};

void print_usage(const char * prog) {
    fprintf(stderr,
        "Usage: %s MODEL_PATH [OPTIONS]\n"
        "\n"
        "Native llama.cpp speculative-verification microbenchmark (mmap, all GPU, no mmproj).\n"
        "Prefills a synthetic ordinary sequence, then times decode passes across verification widths\n"
        "with logits enabled on ALL batch positions and explicit llama_synchronize().\n"
        "\n"
        "Options:\n"
        "  --ctx N             Context size (default: 4096; auto 8704 with --include-8192)\n"
        "  --batch N           n_batch and n_ubatch (default: 512)\n"
        "  --prefills CSV      Prefill lengths (default: 512,2048)\n"
        "  --include-8192      Append 8192 prefill and raise default ctx to >= 8704\n"
        "  --widths CSV        Verification widths (default: 1,2,4,8,16)\n"
        "  --repeats N         Timed repeats per width, alternating fwd/rev orders (default: 6)\n"
        "  --warmup N          Untimed warmup sweeps per width at each prefill (default: 2)\n"
        "  --threads N         CPU thread count (default: 4)\n"
        "  --fa MODE           Flash attention: auto|on|off (default: auto)\n"
        "  --swa-full 0|1      Full-size SWA KV cache for lossless rollback (default: 1)\n"
        "  --kv TYPE           K and V cache format: f16, q8_0, q4_0 (default: f16)\n"
        "  --check-serial      Check all logits against one-token passes outside timing\n"
        "  -h, --help          Show this help and exit\n",
        prog);
}

bool parse_positive_int(const char * s, int32_t & out) {
    if (!s || *s == '\0') {
        return false;
    }
    char * end = nullptr;
    long long v = std::strtoll(s, &end, 10);
    if (!end || *end != '\0' || v <= 0 || v > std::numeric_limits<int32_t>::max()) {
        return false;
    }
    out = static_cast<int32_t>(v);
    return true;
}

bool parse_nonneg_int(const char * s, int32_t & out) {
    if (!s || *s == '\0') {
        return false;
    }
    char * end = nullptr;
    long long v = std::strtoll(s, &end, 10);
    if (!end || *end != '\0' || v < 0 || v > std::numeric_limits<int32_t>::max()) {
        return false;
    }
    out = static_cast<int32_t>(v);
    return true;
}

bool parse_csv_positive_ints(const char * s, std::vector<int32_t> & out) {
    out.clear();
    if (!s || *s == '\0') {
        return false;
    }
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        int32_t val = 0;
        if (!parse_positive_int(item.c_str(), val)) {
            return false;
        }
        out.push_back(val);
    }
    return !out.empty();
}

std::string join_ints(const std::vector<int32_t> & vals) {
    std::ostringstream oss;
    for (size_t i = 0; i < vals.size(); ++i) {
        if (i > 0) {
            oss << ',';
        }
        oss << vals[i];
    }
    return oss.str();
}

double compute_median(std::vector<double> vals) {
    if (vals.empty()) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    std::sort(vals.begin(), vals.end());
    const size_t n = vals.size();
    if (n % 2 == 1) {
        return vals[n / 2];
    }
    return 0.5 * (vals[n / 2 - 1] + vals[n / 2]);
}

double compute_mean(const std::vector<double> & vals) {
    if (vals.empty()) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    const double sum = std::accumulate(vals.begin(), vals.end(), 0.0);
    return sum / static_cast<double>(vals.size());
}

double compute_stddev(const std::vector<double> & vals, double mean) {
    if (vals.size() < 2) {
        return 0.0;
    }
    double sq = 0.0;
    for (double v : vals) {
        const double d = v - mean;
        sq += d * d;
    }
    return std::sqrt(sq / static_cast<double>(vals.size() - 1));
}

bool build_synthetic_tokens(
        const llama_vocab * vocab,
        int32_t total_needed,
        std::vector<llama_token> & out_tokens,
        bool & bos_prepended,
        int32_t & pool_len) {
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);
    if (n_vocab <= 0 || total_needed <= 0) {
        fprintf(stderr, "error: invalid vocab size (%d) or token count (%d)\n", n_vocab, total_needed);
        return false;
    }

    static const char * kSeedText =
        "The verification benchmark measures how quickly a language model evaluates candidate "
        "token blocks after establishing an ordinary prefix in the key-value cache. "
        "Modern inference engines balance memory bandwidth, compute throughput, and cache layout "
        "across layers so that checking several candidate tokens together can amortize weight reads. "
        "When speculative decoding proposes a short sequence of continuations, the target model must "
        "score every position in the proposed block and return full vocabulary logits for each step. "
        "Comparing single-token evaluation against wider blocks at multiple prefix lengths shows where "
        "verification remains bandwidth-bound and where attention or matrix multiplication begins to scale. "
        "Consistent synthetic text without control markers keeps tokenization deterministic across runs "
        "while exercising normal vocabulary entries, positional encodings, and residual pathways. ";

    const int32_t seed_len = static_cast<int32_t>(std::strlen(kSeedText));
    int32_t n_tok = -llama_tokenize(vocab, kSeedText, seed_len, nullptr, 0, false, false);
    std::vector<llama_token> pool;
    if (n_tok > 0) {
        std::vector<llama_token> raw(static_cast<size_t>(n_tok));
        const int32_t got = llama_tokenize(vocab, kSeedText, seed_len, raw.data(), n_tok, false, false);
        if (got > 0) {
            for (int32_t i = 0; i < got; ++i) {
                const llama_token t = raw[static_cast<size_t>(i)];
                if (t >= 0 && t < n_vocab && !llama_vocab_is_control(vocab, t) && !llama_vocab_is_eog(vocab, t)) {
                    pool.push_back(t);
                }
            }
        }
    }

    if (pool.size() < 16) {
        pool.clear();
        for (llama_token t = 0; t < n_vocab && pool.size() < 256; ++t) {
            const llama_token_attr attr = llama_vocab_get_attr(vocab, t);
            if (!llama_vocab_is_control(vocab, t) && !llama_vocab_is_eog(vocab, t) &&
                (attr & LLAMA_TOKEN_ATTR_NORMAL) != 0) {
                pool.push_back(t);
            }
        }
    }

    if (pool.empty()) {
        fprintf(stderr, "error: failed to construct ordinary token pool from model vocabulary\n");
        return false;
    }

    out_tokens.clear();
    out_tokens.reserve(static_cast<size_t>(total_needed));
    bos_prepended = false;

    if (llama_vocab_get_add_bos(vocab)) {
        const llama_token bos = llama_vocab_bos(vocab);
        if (bos >= 0 && bos < n_vocab) {
            out_tokens.push_back(bos);
            bos_prepended = true;
        }
    }

    size_t idx = 0;
    while (static_cast<int32_t>(out_tokens.size()) < total_needed) {
        out_tokens.push_back(pool[idx % pool.size()]);
        ++idx;
    }

    pool_len = static_cast<int32_t>(pool.size());
    return true;
}

bool decode_prefill(
        llama_context * ctx,
        llama_batch_ext * batch,
        const std::vector<llama_token> & tokens,
        int32_t prefill_len,
        int32_t n_batch,
        double & out_elapsed_ms) {
    llama_memory_t mem = llama_get_memory(ctx);
    if (!mem) {
        fprintf(stderr, "error: context has no llama_memory\n");
        return false;
    }

    llama_memory_clear(mem, true);
    const llama_pos cleared_pos = llama_memory_seq_pos_max(mem, 0);
    if (cleared_pos != -1) {
        fprintf(stderr, "error: memory clear failed (pos_max=%d, expected -1)\n", cleared_pos);
        return false;
    }

    const auto t0 = std::chrono::steady_clock::now();
    for (int32_t pos0 = 0; pos0 < prefill_len; pos0 += n_batch) {
        const int32_t chunk = std::min(n_batch, prefill_len - pos0);
        llama_batch_ext_clear(batch);
        for (int32_t i = 0; i < chunk; ++i) {
            const int32_t idx = llama_batch_ext_add_token(batch, 0, tokens[static_cast<size_t>(pos0 + i)]);
            if (idx < 0) {
                fprintf(stderr, "error: llama_batch_ext_add_token failed during prefill (rc=%d)\n", idx);
                return false;
            }
            const llama_pos p = pos0 + i;
            if (!llama_batch_ext_set_pos(batch, idx, &p)) {
                fprintf(stderr, "error: llama_batch_ext_set_pos failed during prefill at pos=%d\n", p);
                return false;
            }
        }
        if (!llama_batch_ext_set_output_logits(batch, chunk - 1, true)) {
            fprintf(stderr, "error: llama_batch_ext_set_output_logits failed during prefill\n");
            return false;
        }
        const int32_t rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
        if (rc != 0) {
            fprintf(stderr, "error: prefill llama_process failed at pos0=%d chunk=%d (rc=%d)\n", pos0, chunk, rc);
            return false;
        }
    }
    llama_synchronize(ctx);
    const auto t1 = std::chrono::steady_clock::now();
    out_elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    const llama_pos pmax = llama_memory_seq_pos_max(mem, 0);
    if (pmax != prefill_len - 1) {
        fprintf(stderr, "error: prefill pos_max mismatch (got %d, expected %d)\n", pmax, prefill_len - 1);
        return false;
    }
    return true;
}

bool run_verify_step(
        llama_context * ctx,
        llama_batch_ext * batch,
        const std::vector<llama_token> & tokens,
        int32_t prefill_len,
        int32_t width,
        int32_t n_vocab,
        double & out_elapsed_ms,
        std::vector<float> * record = nullptr,
        const std::vector<float> * reference = nullptr) {
    llama_memory_t mem = llama_get_memory(ctx);
    if (!mem) {
        fprintf(stderr, "error: context has no llama_memory\n");
        return false;
    }

    llama_batch_ext_clear(batch);
    for (int32_t i = 0; i < width; ++i) {
        const int32_t idx = llama_batch_ext_add_token(batch, 0, tokens[static_cast<size_t>(prefill_len + i)]);
        if (idx < 0) {
            fprintf(stderr, "error: llama_batch_ext_add_token failed for width=%d i=%d (rc=%d)\n", width, i, idx);
            return false;
        }
        const llama_pos p = prefill_len + i;
        if (!llama_batch_ext_set_pos(batch, idx, &p)) {
            fprintf(stderr, "error: llama_batch_ext_set_pos failed for width=%d pos=%d\n", width, p);
            return false;
        }
        if (!llama_batch_ext_set_output_logits(batch, idx, true)) {
            fprintf(stderr, "error: llama_batch_ext_set_output_logits failed for width=%d idx=%d\n", width, idx);
            return false;
        }
    }

    llama_synchronize(ctx);
    const auto t0 = std::chrono::steady_clock::now();
    const int32_t rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
    if (rc != 0) {
        fprintf(stderr, "error: verify llama_process failed at prefill=%d width=%d (rc=%d)\n", prefill_len, width, rc);
        return false;
    }
    llama_synchronize(ctx);
    const auto t1 = std::chrono::steady_clock::now();
    out_elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    const llama_pos pmax_after = llama_memory_seq_pos_max(mem, 0);
    if (pmax_after != prefill_len + width - 1) {
        fprintf(stderr, "error: post-verify pos_max mismatch at prefill=%d width=%d (got %d, expected %d)\n",
                prefill_len, width, pmax_after, prefill_len + width - 1);
        return false;
    }

    for (int32_t i = 0; i < width; ++i) {
        const float * logits = llama_get_logits_ith(ctx, i);
        if (!logits) {
            fprintf(stderr, "error: llama_get_logits_ith returned NULL for prefill=%d width=%d i=%d\n",
                    prefill_len, width, i);
            return false;
        }
        static std::vector<int32_t> seen;
        const char * dir = getenv("LOGIT_DIR");
        if (!record && dir && *dir && std::find(seen.begin(), seen.end(), width) == seen.end()) {
            std::string name = std::string(dir) + "/" + std::to_string(width);
            FILE * f = fopen(name.c_str(), i == 0 ? "wb" : "ab");
            if (!f || fwrite(logits, sizeof(float), n_vocab, f) != size_t(n_vocab) || fclose(f)) return false;
            if (i == width-1) seen.push_back(width);
        }
        if (record) record->insert(record->end(), logits, logits + n_vocab);
        if (reference && std::memcmp(reference->data() + size_t(i)*n_vocab, logits, sizeof(float)*n_vocab)) {
            fprintf(stderr, "serial mismatch at prefill=%d width=%d row=%d\n", prefill_len, width, i);
            return false;
        }
        for (int32_t v = 0; v < n_vocab; ++v) {
            if (!std::isfinite(logits[v])) {
                fprintf(stderr, "error: non-finite logit detected at prefill=%d width=%d pos_idx=%d vocab=%d\n",
                        prefill_len, width, i, v);
                return false;
            }
        }
    }

    if (record) return true;
    if (!llama_memory_seq_rm(mem, 0, prefill_len, -1)) {
        fprintf(stderr, "error: llama_memory_seq_rm(seq=0, p0=%d, p1=-1) failed (model memory does not support partial rollback)\n",
                prefill_len);
        return false;
    }

    const llama_pos pmax_restored = llama_memory_seq_pos_max(mem, 0);
    if (pmax_restored != prefill_len - 1) {
        fprintf(stderr, "error: post-rollback pos_max mismatch at prefill=%d width=%d (got %d, expected %d)\n",
                prefill_len, width, pmax_restored, prefill_len - 1);
        return false;
    }
    return true;
}

bool parse_args(int argc, char ** argv, Config & cfg, bool & help_only) {
    help_only = false;
    for (int i = 1; i < argc; ++i) {
        const char * arg = argv[i];
        if (std::strcmp(arg, "-h") == 0 || std::strcmp(arg, "--help") == 0) {
            help_only = true;
            return true;
        } else if (std::strcmp(arg, "--ctx") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "error: --ctx requires a value\n");
                return false;
            }
            int32_t v = 0;
            if (!parse_positive_int(argv[++i], v)) {
                fprintf(stderr, "error: invalid --ctx value: %s\n", argv[i]);
                return false;
            }
            cfg.n_ctx = static_cast<uint32_t>(v);
            cfg.ctx_explicit = true;
        } else if (std::strcmp(arg, "--batch") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "error: --batch requires a value\n");
                return false;
            }
            int32_t v = 0;
            if (!parse_positive_int(argv[++i], v)) {
                fprintf(stderr, "error: invalid --batch value: %s\n", argv[i]);
                return false;
            }
            cfg.n_batch = static_cast<uint32_t>(v);
        } else if (std::strcmp(arg, "--prefills") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "error: --prefills requires a CSV value\n");
                return false;
            }
            if (!parse_csv_positive_ints(argv[++i], cfg.prefills)) {
                fprintf(stderr, "error: invalid --prefills value: %s\n", argv[i]);
                return false;
            }
            cfg.prefills_explicit = true;
        } else if (std::strcmp(arg, "--include-8192") == 0) {
            cfg.include_8192 = true;
        } else if (std::strcmp(arg, "--widths") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "error: --widths requires a CSV value\n");
                return false;
            }
            if (!parse_csv_positive_ints(argv[++i], cfg.widths)) {
                fprintf(stderr, "error: invalid --widths value: %s\n", argv[i]);
                return false;
            }
        } else if (std::strcmp(arg, "--repeats") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "error: --repeats requires a value\n");
                return false;
            }
            if (!parse_positive_int(argv[++i], cfg.repeats)) {
                fprintf(stderr, "error: invalid --repeats value: %s\n", argv[i]);
                return false;
            }
        } else if (std::strcmp(arg, "--warmup") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "error: --warmup requires a value\n");
                return false;
            }
            if (!parse_nonneg_int(argv[++i], cfg.warmup)) {
                fprintf(stderr, "error: invalid --warmup value: %s\n", argv[i]);
                return false;
            }
        } else if (std::strcmp(arg, "--threads") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "error: --threads requires a value\n");
                return false;
            }
            if (!parse_positive_int(argv[++i], cfg.n_threads)) {
                fprintf(stderr, "error: invalid --threads value: %s\n", argv[i]);
                return false;
            }
        } else if (std::strcmp(arg, "--fa") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "error: --fa requires auto|on|off\n");
                return false;
            }
            const char * mode = argv[++i];
            if (std::strcmp(mode, "auto") == 0) {
                cfg.flash_attn = LLAMA_FLASH_ATTN_TYPE_AUTO;
            } else if (std::strcmp(mode, "on") == 0) {
                cfg.flash_attn = LLAMA_FLASH_ATTN_TYPE_ENABLED;
            } else if (std::strcmp(mode, "off") == 0) {
                cfg.flash_attn = LLAMA_FLASH_ATTN_TYPE_DISABLED;
            } else {
                fprintf(stderr, "error: invalid --fa value: %s (expected auto|on|off)\n", mode);
                return false;
            }
        } else if (std::strcmp(arg, "--check-serial") == 0) {
            cfg.check_serial = true;
        } else if (std::strcmp(arg, "--kv") == 0) {
            const std::string value = i+1 < argc ? argv[++i] : "";
            if (value == "f16") cfg.kv_type = GGML_TYPE_F16;
            else if (value == "q8_0") cfg.kv_type = GGML_TYPE_Q8_0;
            else if (value == "q4_0") cfg.kv_type = GGML_TYPE_Q4_0;
            else {
                fprintf(stderr, "error: --kv requires f16, q8_0 or q4_0\n");
                return false;
            }
        } else if (std::strcmp(arg, "--swa-full") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "error: --swa-full requires 0 or 1\n");
                return false;
            }
            const char * val = argv[++i];
            if (std::strcmp(val, "0") == 0) {
                cfg.swa_full = false;
            } else if (std::strcmp(val, "1") == 0) {
                cfg.swa_full = true;
            } else {
                fprintf(stderr, "error: invalid --swa-full value: %s (expected 0 or 1)\n", val);
                return false;
            }
        } else if (arg[0] == '-') {
            fprintf(stderr, "error: unknown option: %s\n", arg);
            return false;
        } else if (cfg.model_path.empty()) {
            cfg.model_path = arg;
        } else {
            fprintf(stderr, "error: unexpected positional argument: %s\n", arg);
            return false;
        }
    }

    if (cfg.model_path.empty()) {
        fprintf(stderr, "error: missing required MODEL_PATH\n");
        return false;
    }

    if (cfg.include_8192) {
        if (std::find(cfg.prefills.begin(), cfg.prefills.end(), 8192) == cfg.prefills.end()) {
            cfg.prefills.push_back(8192);
        }
    }

    auto has_dups = [](std::vector<int32_t> vals) {
        std::sort(vals.begin(), vals.end());
        return std::adjacent_find(vals.begin(), vals.end()) != vals.end();
    };
    if (has_dups(cfg.prefills)) {
        fprintf(stderr, "error: duplicate values in --prefills\n");
        return false;
    }
    if (has_dups(cfg.widths)) {
        fprintf(stderr, "error: duplicate values in --widths\n");
        return false;
    }

    int32_t max_prefill = 0;
    for (int32_t p : cfg.prefills) {
        max_prefill = std::max(max_prefill, p);
    }
    int32_t max_width = 0;
    for (int32_t w : cfg.widths) {
        max_width = std::max(max_width, w);
    }

    if (static_cast<uint32_t>(max_width) > cfg.n_batch) {
        fprintf(stderr, "error: max width (%d) exceeds --batch (%u)\n", max_width, cfg.n_batch);
        return false;
    }

    const uint32_t min_ctx_needed = static_cast<uint32_t>(max_prefill + max_width);
    if (!cfg.ctx_explicit && cfg.include_8192 && cfg.n_ctx < min_ctx_needed) {
        const uint32_t padded = ((min_ctx_needed + 511u) / 512u) * 512u;
        cfg.n_ctx = std::max<uint32_t>(8704u, padded);
    }

    if (cfg.n_ctx < min_ctx_needed) {
        fprintf(stderr, "error: --ctx (%u) is smaller than max_prefill + max_width (%u)\n",
                cfg.n_ctx, min_ctx_needed);
        return false;
    }

    return true;
}

} // namespace

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");

    Config cfg;
    bool help_only = false;
    if (!parse_args(argc, argv, cfg, help_only)) {
        print_usage(argv[0]);
        return 2;
    }
    if (help_only) {
        print_usage(argv[0]);
        return 0;
    }

    llama_backend_init();

    if (!llama_supports_mmap()) {
        fprintf(stderr, "error: llama.cpp build does not support mmap\n");
        llama_backend_free();
        return 1;
    }
    if (!llama_supports_gpu_offload()) {
        fprintf(stderr, "error: GPU offload unavailable (build lacks GPU support or no GPU device is visible; check CUDA_VISIBLE_DEVICES / driver)\n");
        llama_backend_free();
        return 1;
    }

    ggml_backend_dev_t gpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (!gpu_dev) {
        fprintf(stderr, "error: all-GPU mode requested but no GPU backend device is available (check CUDA_VISIBLE_DEVICES / driver)\n");
        llama_backend_free();
        return 1;
    }

    size_t gpu_free_before = 0;
    size_t gpu_total = 0;
    ggml_backend_dev_memory(gpu_dev, &gpu_free_before, &gpu_total);

    llama_model_params mparams = llama_model_default_params();
    mparams.load_mode = LLAMA_LOAD_MODE_MMAP;
    mparams.n_gpu_layers = cfg.n_gpu_layers;

    const auto t_load_0 = std::chrono::steady_clock::now();
    llama_model * model = llama_model_load_from_file(cfg.model_path.c_str(), mparams);
    const auto t_load_1 = std::chrono::steady_clock::now();
    const double model_load_ms = std::chrono::duration<double, std::milli>(t_load_1 - t_load_0).count();

    if (!model) {
        fprintf(stderr, "error: failed to load model from %s\n", cfg.model_path.c_str());
        llama_backend_free();
        return 1;
    }

    if (llama_model_has_encoder(model) || !llama_model_has_decoder(model)) {
        fprintf(stderr, "error: model must be decoder-only (has_encoder=%d, has_decoder=%d)\n",
                llama_model_has_encoder(model) ? 1 : 0, llama_model_has_decoder(model) ? 1 : 0);
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }

    int32_t max_prefill = 0;
    for (int32_t p : cfg.prefills) {
        max_prefill = std::max(max_prefill, p);
    }
    int32_t max_width = 0;
    for (int32_t w : cfg.widths) {
        max_width = std::max(max_width, w);
    }

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = cfg.n_ctx;
    cparams.n_batch = cfg.n_batch;
    cparams.n_ubatch = cfg.n_batch;
    cparams.n_seq_max = 1;
    cparams.n_outputs_max = static_cast<uint32_t>(max_width);
    cparams.n_outputs_max_per_seq = static_cast<uint32_t>(max_width);
    cparams.n_threads = cfg.n_threads;
    cparams.n_threads_batch = cfg.n_threads;
    cparams.offload_kqv = true;
    cparams.op_offload = true;
    cparams.swa_full = cfg.swa_full;
    cparams.type_k = cparams.type_v = cfg.kv_type;
    cparams.flash_attn_type = cfg.flash_attn;
    cparams.no_perf = true;
    if (llama_model_is_hybrid(model) || llama_model_is_recurrent(model)) {
        cparams.n_rs_seq = 1;
    }

    const auto t_ctx_0 = std::chrono::steady_clock::now();
    llama_context * ctx = llama_init_from_model(model, cparams);
    const auto t_ctx_1 = std::chrono::steady_clock::now();
    const double ctx_init_ms = std::chrono::duration<double, std::milli>(t_ctx_1 - t_ctx_0).count();

    if (!ctx) {
        fprintf(stderr, "error: llama_init_from_model failed (n_ctx=%u, n_batch=%u)\n", cfg.n_ctx, cfg.n_batch);
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }

    const uint32_t actual_ctx = llama_n_ctx(ctx);
    const uint32_t actual_batch = llama_n_batch(ctx);
    const uint32_t actual_ubatch = llama_n_ubatch(ctx);
    if (actual_ctx < static_cast<uint32_t>(max_prefill + max_width)) {
        fprintf(stderr, "error: actual n_ctx (%u) < max_prefill + max_width (%d)\n",
                actual_ctx, max_prefill + max_width);
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }
    if (actual_batch < static_cast<uint32_t>(max_width)) {
        fprintf(stderr, "error: actual n_batch (%u) < max_width (%d)\n", actual_batch, max_width);
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }

    size_t gpu_free_after = 0;
    size_t gpu_total_after = 0;
    ggml_backend_dev_memory(gpu_dev, &gpu_free_after, &gpu_total_after);

    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);

    std::vector<llama_token> tokens;
    bool bos_prepended = false;
    int32_t pool_len = 0;
    if (!build_synthetic_tokens(vocab, max_prefill + max_width, tokens, bos_prepended, pool_len)) {
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }

    llama_batch_ext * batch = llama_batch_ext_init(ctx);
    if (!batch) {
        fprintf(stderr, "error: llama_batch_ext_init failed\n");
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }

    char model_desc[256] = {0};
    llama_model_desc(model, model_desc, sizeof(model_desc));
    char model_arch[128] = "unknown";
    if (llama_model_meta_val_str(model, "general.architecture", model_arch, sizeof(model_arch)) < 0) {
        std::snprintf(model_arch, sizeof(model_arch), "unknown");
    }

    printf("# CONFIG\n");
    printf("model_path=%s\n", cfg.model_path.c_str());
    printf("model_desc=%s\n", model_desc);
    printf("model_arch=%s\n", model_arch);
    printf("model_ftype=%s\n", llama_ftype_name(llama_model_ftype(model)));
    printf("model_params=%llu\n", static_cast<unsigned long long>(llama_model_n_params(model)));
    printf("model_size_mib=%.2f\n", static_cast<double>(llama_model_size(model)) / (1024.0 * 1024.0));
    printf("n_layer=%d\n", llama_model_n_layer(model));
    printf("n_embd=%d\n", llama_model_n_embd(model));
    printf("n_head=%d\n", llama_model_n_head(model));
    printf("n_head_kv=%d\n", llama_model_n_head_kv(model));
    printf("n_swa=%d\n", llama_model_n_swa(model));
    printf("n_vocab=%d\n", n_vocab);
    printf("n_ctx_train=%d\n", llama_model_n_ctx_train(model));
    printf("is_recurrent=%d\n", llama_model_is_recurrent(model) ? 1 : 0);
    printf("is_hybrid=%d\n", llama_model_is_hybrid(model) ? 1 : 0);
    printf("llama_version=%s\n", llama_version());
    printf("gpu_device=%s (%s)\n", ggml_backend_dev_name(gpu_dev), ggml_backend_dev_description(gpu_dev));
    printf("gpu_vram_free_before_mib=%.2f\n", static_cast<double>(gpu_free_before) / (1024.0 * 1024.0));
    printf("gpu_vram_free_after_ctx_mib=%.2f\n", static_cast<double>(gpu_free_after) / (1024.0 * 1024.0));
    printf("gpu_vram_total_mib=%.2f\n", static_cast<double>(gpu_total) / (1024.0 * 1024.0));
    printf("load_mode=%s\n", llama_load_mode_name(mparams.load_mode));
    printf("n_gpu_layers=%d\n", mparams.n_gpu_layers);
    printf("mmproj=none\n");
    printf("n_ctx_req=%u\n", cfg.n_ctx);
    printf("n_ctx_actual=%u\n", actual_ctx);
    printf("n_batch_actual=%u\n", actual_batch);
    printf("n_ubatch_actual=%u\n", actual_ubatch);
    printf("n_outputs_max=%u\n", cparams.n_outputs_max);
    printf("n_rs_seq_actual=%u\n", llama_n_rs_seq(ctx));
    printf("swa_full=%d\n", cfg.swa_full ? 1 : 0);
    printf("kv_type=%s\n", ggml_type_name(cfg.kv_type));
    printf("flash_attn=%s\n", llama_flash_attn_type_name(cfg.flash_attn));
    printf("threads=%d\n", cfg.n_threads);
    printf("warmup=%d\n", cfg.warmup);
    printf("repeats=%d\n", cfg.repeats);
    printf("prefills=%s\n", join_ints(cfg.prefills).c_str());
    printf("widths=%s\n", join_ints(cfg.widths).c_str());
    printf("seq_total_tokens=%zu\n", tokens.size());
    printf("seq_bos_prepended=%d\n", bos_prepended ? 1 : 0);
    printf("seq_pool_len=%d\n", pool_len);
    printf("seq_first8=");
    for (size_t i = 0; i < std::min<size_t>(8, tokens.size()); ++i) {
        printf("%s%d", i > 0 ? "," : "", tokens[i]);
    }
    printf("\n");
    printf("model_load_ms=%.3f\n", model_load_ms);
    printf("ctx_init_ms=%.3f\n", ctx_init_ms);
    fflush(stdout);

    std::vector<SampleRow> all_samples;
    std::vector<SummaryRow> all_summaries;
    bool ok = true;

    struct PrefillResult {
        int32_t prefill_len;
        double prefill_ms;
    };
    std::vector<PrefillResult> prefill_results;

    printf("\n# SAMPLES\n");
    printf("prefill_len\tround\torder\twidth\telapsed_ms\tms_per_tok\teff_tok_per_s\tlogits_ok\n");
    fflush(stdout);

    for (int32_t prefill_len : cfg.prefills) {
        double prefill_ms = 0.0;
        if (!decode_prefill(ctx, batch, tokens, prefill_len, static_cast<int32_t>(actual_batch), prefill_ms)) {
            ok = false;
            break;
        }
        prefill_results.push_back({prefill_len, prefill_ms});
        const double prefill_tps = prefill_ms > 0.0 ? (1000.0 * static_cast<double>(prefill_len) / prefill_ms) : 0.0;
        fprintf(stderr, "[bench] prefill=%d done in %.3f ms (%.2f tok/s)\n", prefill_len, prefill_ms, prefill_tps);
        fflush(stderr);

        std::vector<float> serial;
        if (cfg.check_serial) {
            double unused_ms;
            for (int32_t j = 0; j < max_width && ok; ++j) {
                ok = run_verify_step(ctx, batch, tokens, prefill_len+j, 1, n_vocab, unused_ms, &serial);
            }
            if (!ok || !llama_memory_seq_rm(llama_get_memory(ctx), 0, prefill_len, -1)) {
                ok = false;
                break;
            }
        }

        for (int32_t w_round = 0; w_round < cfg.warmup; ++w_round) {
            const bool rev = (w_round % 2) == 1;
            std::vector<int32_t> order = cfg.widths;
            if (rev) {
                std::reverse(order.begin(), order.end());
            }
            for (int32_t width : order) {
                double dummy_ms = 0.0;
                if (!run_verify_step(ctx, batch, tokens, prefill_len, width, n_vocab, dummy_ms,
                                     nullptr, cfg.check_serial ? &serial : nullptr)) {
                    ok = false;
                    break;
                }
            }
            if (!ok) {
                break;
            }
        }
        if (!ok) {
            break;
        }

        for (int32_t round = 0; round < cfg.repeats; ++round) {
            const bool rev = (round % 2) == 1;
            std::vector<int32_t> order = cfg.widths;
            if (rev) {
                std::reverse(order.begin(), order.end());
            }
            for (int32_t width : order) {
                double elapsed_ms = 0.0;
                if (!run_verify_step(ctx, batch, tokens, prefill_len, width, n_vocab, elapsed_ms,
                                     nullptr, cfg.check_serial ? &serial : nullptr)) {
                    ok = false;
                    break;
                }
                all_samples.push_back({prefill_len, round, rev, width, elapsed_ms});
                const double ms_per_tok = elapsed_ms / static_cast<double>(width);
                const double eff_tps = elapsed_ms > 0.0 ? (1000.0 * static_cast<double>(width) / elapsed_ms) : 0.0;
                printf("%d\t%d\t%s\t%d\t%.3f\t%.3f\t%.2f\t1\n",
                       prefill_len, round, rev ? "rev" : "fwd", width, elapsed_ms, ms_per_tok, eff_tps);
                fflush(stdout);
            }
            if (!ok) {
                break;
            }
        }
        if (!ok) {
            break;
        }
    }

    if (ok) {
        printf("\n# PREFILL\n");
        printf("prefill_len\tprefill_ms\tprefill_tok_per_s\tpos_max_after\n");
        for (const PrefillResult & pr : prefill_results) {
            const double prefill_tps = pr.prefill_ms > 0.0 ? (1000.0 * static_cast<double>(pr.prefill_len) / pr.prefill_ms) : 0.0;
            printf("%d\t%.3f\t%.2f\t%d\n", pr.prefill_len, pr.prefill_ms, prefill_tps, pr.prefill_len - 1);
        }
        for (int32_t prefill_len : cfg.prefills) {
            double w1_median = std::numeric_limits<double>::quiet_NaN();
            std::vector<SummaryRow> rows_for_prefill;
            for (int32_t width : cfg.widths) {
                std::vector<double> vals;
                std::vector<double> fwd_vals;
                std::vector<double> rev_vals;
                for (const SampleRow & s : all_samples) {
                    if (s.prefill_len == prefill_len && s.width == width) {
                        vals.push_back(s.elapsed_ms);
                        if (s.reversed) {
                            rev_vals.push_back(s.elapsed_ms);
                        } else {
                            fwd_vals.push_back(s.elapsed_ms);
                        }
                    }
                }
                SummaryRow row;
                row.prefill_len = prefill_len;
                row.width = width;
                row.n = static_cast<int32_t>(vals.size());
                row.min_ms = *std::min_element(vals.begin(), vals.end());
                row.max_ms = *std::max_element(vals.begin(), vals.end());
                row.median_ms = compute_median(vals);
                row.mean_ms = compute_mean(vals);
                row.stddev_ms = compute_stddev(vals, row.mean_ms);
                row.fwd_median_ms = compute_median(fwd_vals);
                row.rev_median_ms = compute_median(rev_vals);
                if (width == 1) {
                    w1_median = row.median_ms;
                }
                rows_for_prefill.push_back(row);
            }
            for (SummaryRow & row : rows_for_prefill) {
                if (std::isfinite(w1_median) && w1_median > 0.0) {
                    row.ratio_vs_w1 = row.median_ms / w1_median;
                }
                all_summaries.push_back(row);
            }
        }

        printf("\n# SUMMARY\n");
        printf("prefill_len\twidth\tn\tmin_ms\tmedian_ms\tmean_ms\tmax_ms\tstddev_ms\tfwd_median_ms\trev_median_ms\tratio_vs_w1\tms_per_tok\teff_tok_per_s\n");
        for (const SummaryRow & r : all_summaries) {
            const double ms_per_tok = r.median_ms / static_cast<double>(r.width);
            const double eff_tps = r.median_ms > 0.0 ? (1000.0 * static_cast<double>(r.width) / r.median_ms) : 0.0;
            printf("%d\t%d\t%d\t%.3f\t%.3f\t%.3f\t%.3f\t%.3f\t%.3f\t%.3f\t%.3f\t%.3f\t%.2f\n",
                   r.prefill_len,
                   r.width,
                   r.n,
                   r.min_ms,
                   r.median_ms,
                   r.mean_ms,
                   r.max_ms,
                   r.stddev_ms,
                   r.fwd_median_ms,
                   r.rev_median_ms,
                   r.ratio_vs_w1,
                   ms_per_tok,
                   eff_tps);
        }
        printf("\nSTATUS=OK\n");
        fflush(stdout);
    }

    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return ok ? 0 : 1;
}
