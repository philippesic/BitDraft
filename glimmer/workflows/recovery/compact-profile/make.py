from pins import native,build,here
import subprocess
src = (native/'tests/test_dflash2_native.cpp').read_text()
src = '#include <chrono>\n#include "ggml-backend.h"\n'+src
src = src.replace('    mparams.n_gpu_layers = ngl;', r"""
    mparams.n_gpu_layers = ngl;
    auto device = ggml_backend_dev_by_name("CUDA0");
    if(!device || ngl!=99 || !flash_attn || target_path=="none") return 3;
    llama_model_tensor_buft_override overrides[] = {{".*",ggml_backend_dev_buffer_type(device)},{nullptr,nullptr}};
    mparams.tensor_buft_overrides = overrides;
    const int repeats = std::atoi(std::getenv("REPEATS"));
    const bool parity = repeats==0;
""")
src=src.replace('dc.embeddings      = true;', 'dc.embeddings      = parity;')
src=src.replace('llama_batch_ext_set_output_logits(b_dft, idx, true);','llama_batch_ext_set_output_logits(b_dft, idx, parity);')
mark='    int rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, b_dft);'
assert src.count(mark)==1
src=src.replace(mark,r"""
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
"""+mark)
(here/'bench.cpp').write_text(src)
subprocess.run(['g++','-std=c++17','-O2','-I'+str(native/'src/include'),'-I'+str(native/'src/ggml/include'),'bench.cpp','-o','bench','-L'+str(build),'-Wl,-rpath,'+str(build),'-lllama','-lggml','-lggml-base'],check=True)
