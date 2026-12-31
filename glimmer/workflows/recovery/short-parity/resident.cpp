#include "llama.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

static bool read_exact(std::ifstream & in, void * dst, size_t nbytes) {
    return (bool) in.read(reinterpret_cast<char *>(dst), (std::streamsize) nbytes);
}

static bool write_exact(std::ofstream & out, const void * src, size_t nbytes) {
    return (bool) out.write(reinterpret_cast<const char *>(src), (std::streamsize) nbytes);
}

static int run(llama_model * model_dft, const char * input_path, const char * output_path) {
    constexpr int ngl = 0;
    constexpr bool flash_attn = false;
    std::ifstream in(input_path, std::ios::binary);
    if (!in) {
        fprintf(stderr, "Failed to open input fixture: %s\n", input_path);
        return 2;
    }
    uint32_t magic = 0;
    int32_t n_ctx_tokens = 0, n_embd_inp = 0, n_blocks = 0, block_size = 0;
    if (!read_exact(in, &magic, sizeof(magic)) || magic != 0x49324644u ||
            !read_exact(in, &n_ctx_tokens, sizeof(int32_t)) ||
            !read_exact(in, &n_embd_inp, sizeof(int32_t)) ||
            !read_exact(in, &n_blocks, sizeof(int32_t)) ||
            !read_exact(in, &block_size, sizeof(int32_t))) {
        fprintf(stderr, "Invalid input fixture header\n");
        return 2;
    }
    if (n_ctx_tokens < 1 || n_ctx_tokens > 4096 || n_embd_inp != 33280 || n_blocks != 1 ||
        (block_size != 4 && block_size != 6 && block_size != 16)) return 3;
    std::vector<float> ctx_features((size_t) n_ctx_tokens * (size_t) n_embd_inp);
    std::vector<int32_t> ctx_pos((size_t) n_ctx_tokens);
    std::vector<int32_t> block_tokens((size_t) n_blocks * (size_t) block_size);
    std::vector<int32_t> block_pos((size_t) n_blocks * (size_t) block_size);
    if (!read_exact(in, ctx_features.data(), ctx_features.size() * sizeof(float)) ||
            !read_exact(in, ctx_pos.data(), ctx_pos.size() * sizeof(int32_t)) ||
            !read_exact(in, block_tokens.data(), block_tokens.size() * sizeof(int32_t)) ||
            !read_exact(in, block_pos.data(), block_pos.size() * sizeof(int32_t))) {
        fprintf(stderr, "Truncated input fixture\n");
        return 2;
    }

    llama_context_params dc = llama_context_default_params();
    dc.n_ctx           = std::max<uint32_t>(256, (uint32_t) (n_ctx_tokens + n_blocks * block_size + 64));
    dc.n_batch         = std::max<uint32_t>(256, (uint32_t) std::max(n_ctx_tokens, n_blocks * block_size));
    dc.n_ubatch        = dc.n_batch;
    dc.n_seq_max       = std::max<uint32_t>(1, (uint32_t) n_blocks);
    dc.n_threads       = 3;
    dc.n_threads_batch = 3;
    dc.embeddings      = true;
    dc.offload_kqv     = ngl > 0;
    dc.flash_attn_type = flash_attn ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;
    dc.ctx_other       = nullptr;

    llama_context * ctx_dft = llama_init_from_model(model_dft, dc);
    if (!ctx_dft) {
        fprintf(stderr, "Failed to create draft context\n");
        return 1;
    }

    if (llama_n_threads(ctx_dft) != 3 || llama_n_threads_batch(ctx_dft) != 3) return 4;
    llama_set_causal_attn(ctx_dft, false);
    llama_set_embeddings_nextn(ctx_dft, true, false);

    if (n_ctx_tokens > 0) {
        llama_batch_ext * b_inj = llama_batch_ext_init(ctx_dft);
        for (int32_t i = 0; i < n_ctx_tokens; ++i) {
            llama_embd embd = { ctx_features.data() + (size_t) i * (size_t) n_embd_inp, 1, (size_t) n_embd_inp };
            int32_t idx = llama_batch_ext_add_embd(b_inj, 0, embd);
            if (idx != i) {
                fprintf(stderr, "llama_batch_ext_add_embd failed at %d (%d)\n", i, idx);
                return 1;
            }
            llama_pos pos = ctx_pos[(size_t) i];
            llama_batch_ext_set_pos(b_inj, idx, &pos);
            llama_batch_ext_set_output_logits(b_inj, idx, false);
        }
        int rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, b_inj);
        llama_batch_ext_free(b_inj);
        if (rc != 0) {
            fprintf(stderr, "inject llama_process failed: %d\n", rc);
            return 1;
        }
        llama_memory_t mem = llama_get_memory(ctx_dft);
        for (int32_t s = 1; s < n_blocks; ++s) {
            llama_memory_seq_cp(mem, 0, s, -1, -1);
        }
    }

    const int32_t n_tokens = n_blocks * block_size;
    llama_batch_ext * b_dft = llama_batch_ext_init(ctx_dft);
    for (int32_t b = 0; b < n_blocks; ++b) {
        for (int32_t p = 0; p < block_size; ++p) {
            const int32_t flat = b * block_size + p;
            int32_t idx = llama_batch_ext_add_token(b_dft, b, (llama_token) block_tokens[(size_t) flat]);
            if (idx != flat) {
                fprintf(stderr, "llama_batch_ext_add_token failed at %d (%d)\n", flat, idx);
                return 1;
            }
            llama_pos pos = block_pos[(size_t) flat];
            llama_batch_ext_set_pos(b_dft, idx, &pos);
            llama_batch_ext_set_output_logits(b_dft, idx, true);
        }
    }
    int rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, b_dft);
    llama_batch_ext_free(b_dft);
    if (rc != 0) {
        fprintf(stderr, "draft llama_process failed: %d\n", rc);
        return 1;
    }

    const int32_t n_embd = llama_model_n_embd(model_dft);
    const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model_dft));
    const float * nextn_ptr = llama_get_embeddings_nextn(ctx_dft);
    const int32_t has_nextn = nextn_ptr != nullptr ? 1 : 0;

    std::vector<float> out_embd((size_t) n_tokens * (size_t) n_embd, 0.0f);
    std::vector<float> out_logits((size_t) n_tokens * (size_t) n_vocab, 0.0f);
    std::vector<float> out_nextn(has_nextn ? (size_t) n_tokens * (size_t) n_embd : 0, 0.0f);

    for (int32_t i = 0; i < n_tokens; ++i) {
        const float * e = llama_get_embeddings_ith(ctx_dft, i);
        const float * l = llama_get_logits_ith(ctx_dft, i);
        if (!e || !l) {
            fprintf(stderr, "Missing embeddings (%p) or logits (%p) at %d\n", (const void *) e, (const void *) l, i);
            return 1;
        }
        std::memcpy(out_embd.data() + (size_t) i * (size_t) n_embd, e, (size_t) n_embd * sizeof(float));
        std::memcpy(out_logits.data() + (size_t) i * (size_t) n_vocab, l, (size_t) n_vocab * sizeof(float));
    }
    if (has_nextn) {
        std::memcpy(out_nextn.data(), nextn_ptr, out_nextn.size() * sizeof(float));
    }

    std::ofstream out(output_path, std::ios::binary);
    uint32_t out_magic = 0x4F324644u;
    if (!out ||
            !write_exact(out, &out_magic, sizeof(out_magic)) ||
            !write_exact(out, &n_tokens, sizeof(int32_t)) ||
            !write_exact(out, &n_embd, sizeof(int32_t)) ||
            !write_exact(out, &n_vocab, sizeof(int32_t)) ||
            !write_exact(out, &has_nextn, sizeof(int32_t)) ||
            !write_exact(out, out_embd.data(), out_embd.size() * sizeof(float)) ||
            !write_exact(out, out_logits.data(), out_logits.size() * sizeof(float)) ||
            (has_nextn && !write_exact(out, out_nextn.data(), out_nextn.size() * sizeof(float)))) {
        fprintf(stderr, "Failed to write output file: %s\n", output_path);
        return 1;
    }

    out.close();
    if (!out) return 5;
    printf("PARITY_RUN_OK n_tokens=%d n_embd=%d n_vocab=%d has_nextn=%d ngl=%d fa=%d ctx=%d threads=%d batch=%d\n",
            n_tokens, n_embd, n_vocab, has_nextn, ngl, flash_attn ? 1 : 0, n_ctx_tokens, llama_n_threads(ctx_dft), llama_n_threads_batch(ctx_dft));

    llama_free(ctx_dft);
    return 0;
}

int main(int argc, char ** argv) {
    if (argc != 4) return 2;
    llama_backend_init();
    llama_model_params params = llama_model_default_params();
    params.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(argv[1], params);
    if (!model) return 1;
    int status = 0;
    while (std::getchar() == 'R') {
        status = run(model, argv[2], argv[3]);
        std::fflush(stdout);
        if (status) break;
    }
    llama_model_free(model);
    llama_backend_free();
    return status;
}
