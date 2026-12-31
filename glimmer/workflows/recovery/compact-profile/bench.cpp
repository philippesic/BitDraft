#include <chrono>
#include "ggml-backend.h"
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

int main(int argc, char ** argv) {
    std::string mode;
    std::string draft_path;
    std::string target_path = "none";
    std::string input_path;
    std::string output_path;
    int32_t ngl = 0;
    bool flash_attn = false;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--check-load" && i + 1 < argc) {
            mode = "check-load";
            draft_path = argv[++i];
        } else if (arg == "--run-parity" && i + 4 < argc) {
            mode = "run-parity";
            draft_path  = argv[++i];
            target_path = argv[++i];
            input_path  = argv[++i];
            output_path = argv[++i];
        } else if (arg == "--ngl" && i + 1 < argc) {
            ngl = std::atoi(argv[++i]);
        } else if (arg == "--fa" && i + 1 < argc) {
            flash_attn = std::string(argv[++i]) == "on";
        } else {
            fprintf(stderr, "Unknown arg: %s\n", arg.c_str());
            return 2;
        }
    }

    if (mode.empty()) {
        fprintf(stderr, "Usage:\n  %s --check-load <draft.gguf> [--ngl 0|99]\n  %s --run-parity <draft.gguf> <target.gguf|none> <in.bin> <out.bin> [--ngl 0|99] [--fa on|off]\n",
                argv[0], argv[0]);
        return 2;
    }

    llama_backend_init();

    llama_model_params mparams = llama_model_default_params();

    mparams.n_gpu_layers = ngl;
    auto device = ggml_backend_dev_by_name("CUDA0");
    if(!device || ngl!=99 || !flash_attn || target_path=="none") return 3;
    llama_model_tensor_buft_override overrides[] = {{".*",ggml_backend_dev_buffer_type(device)},{nullptr,nullptr}};
    mparams.tensor_buft_overrides = overrides;
    const int repeats = std::atoi(std::getenv("REPEATS"));
    const bool parity = repeats==0;


    if (mode == "check-load") {
        llama_model * model = llama_model_load_from_file(draft_path.c_str(), mparams);
        if (!model) {
            fprintf(stderr, "LOAD_FAILED: %s\n", draft_path.c_str());
            llama_backend_free();
            return 1;
        }
        printf("LOAD_OK layers=%d n_embd=%d n_embd_inp=%d\n",
                llama_model_n_layer(model),
                llama_model_n_embd(model),
                llama_model_n_embd_inp(model));
        llama_model_free(model);
        llama_backend_free();
        return 0;
    }

    // Read binary input fixture
    std::ifstream in(input_path, std::ios::binary);
    if (!in) {
        fprintf(stderr, "Failed to open input fixture: %s\n", input_path.c_str());
        llama_backend_free();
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
        llama_backend_free();
        return 2;
    }
    std::vector<float> ctx_features((size_t) n_ctx_tokens * (size_t) n_embd_inp);
    std::vector<int32_t> ctx_pos((size_t) n_ctx_tokens);
    std::vector<int32_t> block_tokens((size_t) n_blocks * (size_t) block_size);
    std::vector<int32_t> block_pos((size_t) n_blocks * (size_t) block_size);
    if (!read_exact(in, ctx_features.data(), ctx_features.size() * sizeof(float)) ||
            !read_exact(in, ctx_pos.data(), ctx_pos.size() * sizeof(int32_t)) ||
            !read_exact(in, block_tokens.data(), block_tokens.size() * sizeof(int32_t)) ||
            !read_exact(in, block_pos.data(), block_pos.size() * sizeof(int32_t))) {
        fprintf(stderr, "Truncated input fixture\n");
        llama_backend_free();
        return 2;
    }

    llama_model   * model_tgt = nullptr;
    llama_context * ctx_tgt   = nullptr;
    if (target_path != "none") {
        model_tgt = llama_model_load_from_file(target_path.c_str(), mparams);
        if (!model_tgt) {
            fprintf(stderr, "Failed to load target model: %s\n", target_path.c_str());
            llama_backend_free();
            return 1;
        }
        llama_context_params tc = llama_context_default_params();
        tc.n_ctx = 64;
        tc.n_batch = 64;
        tc.n_ubatch = 64;
        tc.n_threads = 4;
        tc.n_threads_batch = 4;
        tc.offload_kqv = ngl > 0;
        ctx_tgt = llama_init_from_model(model_tgt, tc);
        if (!ctx_tgt) {
            fprintf(stderr, "Failed to create target context\n");
            llama_model_free(model_tgt);
            llama_backend_free();
            return 1;
        }
    }

    llama_model * model_dft = llama_model_load_from_file(draft_path.c_str(), mparams);
    if (!model_dft) {
        fprintf(stderr, "Failed to load draft model: %s\n", draft_path.c_str());
        if (ctx_tgt) llama_free(ctx_tgt);
        if (model_tgt) llama_model_free(model_tgt);
        llama_backend_free();
        return 1;
    }

    llama_context_params dc = llama_context_default_params();
    dc.n_ctx           = std::max<uint32_t>(256, (uint32_t) (n_ctx_tokens + n_blocks * block_size + 64));
    dc.n_batch         = std::max<uint32_t>(256, (uint32_t) std::max(n_ctx_tokens, n_blocks * block_size));
    dc.n_ubatch        = dc.n_batch;
    dc.n_seq_max       = std::max<uint32_t>(1, (uint32_t) n_blocks);
    dc.n_threads       = 4;
    dc.n_threads_batch = 4;
    dc.embeddings      = parity;
    dc.offload_kqv     = ngl > 0;
    dc.flash_attn_type = flash_attn ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;
    dc.ctx_other       = ctx_tgt;

    llama_context * ctx_dft = llama_init_from_model(model_dft, dc);
    if (!ctx_dft) {
        fprintf(stderr, "Failed to create draft context\n");
        llama_model_free(model_dft);
        if (ctx_tgt) llama_free(ctx_tgt);
        if (model_tgt) llama_model_free(model_tgt);
        llama_backend_free();
        return 1;
    }

    llama_set_causal_attn(ctx_dft, false);
    llama_set_embeddings_nextn(ctx_dft, true, false);

    // Step 1: Inject context features into draft KV cache for seq 0, then copy to seqs 1..n_blocks-1
    if (n_ctx_tokens > 0) {
        llama_batch_ext * b_inj = llama_batch_ext_init(ctx_dft);
        for (int32_t i = 0; i < n_ctx_tokens; ++i) {
            llama_embd embd = { ctx_features.data() + (size_t) i * (size_t) n_embd_inp, 1, (size_t) n_embd_inp };
            int32_t idx = llama_batch_ext_add_embd(b_inj, 0, embd);
            if (idx < 0) {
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

    // Step 2: Decode noise block(s)
    const int32_t n_tokens = n_blocks * block_size;
    llama_batch_ext * b_dft = llama_batch_ext_init(ctx_dft);
    for (int32_t b = 0; b < n_blocks; ++b) {
        for (int32_t p = 0; p < block_size; ++p) {
            const int32_t flat = b * block_size + p;
            int32_t idx = llama_batch_ext_add_token(b_dft, b, (llama_token) block_tokens[(size_t) flat]);
            if (idx < 0) {
                fprintf(stderr, "llama_batch_ext_add_token failed at %d (%d)\n", flat, idx);
                return 1;
            }
            llama_pos pos = block_pos[(size_t) flat];
            llama_batch_ext_set_pos(b_dft, idx, &pos);
            llama_batch_ext_set_output_logits(b_dft, idx, parity);
        }
    }

    if (n_ctx_tokens!=8 || n_blocks!=1 || block_size!=16 || n_embd_inp!=33280) return 4;
    if (!parity) {
        auto mem = llama_get_memory(ctx_dft);
        llama_synchronize(ctx_dft);
        std::ofstream out(output_path,std::ios::binary);
        std::vector<double> times;
        const int warmup = 32;
        for (int i=-warmup;i<repeats;++i) {
            if (!llama_memory_seq_rm(mem,0,8,-1) || llama_memory_seq_pos_max(mem,0)!=7) return 5;
            auto start = std::chrono::steady_clock::now();
            if (llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, b_dft)!=0) return 6;
            const auto * lattice = llama_get_embeddings_nextn(ctx_dft);
            if (!lattice) return 7;
            auto end = std::chrono::steady_clock::now();
            if (i>=0) times.push_back(std::chrono::duration<double,std::micro>(end-start).count());
            if (i==0 || i==repeats-1) {
                if (!write_exact(out,lattice,16*6656*sizeof(float))) return 8;
            }
        }
        for(auto us: times) printf("us %.3f\n",us);
        printf("DECODE_OK n_tokens=16 context=8 warmup=%d repeats=%d\n",warmup,repeats);
        llama_batch_ext_free(b_dft);
        llama_free(ctx_dft);
        llama_model_free(model_dft);
        llama_free(ctx_tgt);
        llama_model_free(model_tgt);
        llama_backend_free();
        return 0;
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
        fprintf(stderr, "Failed to write output file: %s\n", output_path.c_str());
        return 1;
    }

    printf("PARITY_RUN_OK n_tokens=%d n_embd=%d n_vocab=%d has_nextn=%d ngl=%d fa=%d\n",
            n_tokens, n_embd, n_vocab, has_nextn, ngl, flash_attn ? 1 : 0);

    llama_free(ctx_dft);
    llama_model_free(model_dft);
    if (ctx_tgt) llama_free(ctx_tgt);
    if (model_tgt) llama_model_free(model_tgt);
    llama_backend_free();
    return 0;
}
