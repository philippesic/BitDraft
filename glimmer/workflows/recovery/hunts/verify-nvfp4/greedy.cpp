#define main bench_original
#include "../verify/bench.cpp"
#undef main
#include <cassert>
#include <dlfcn.h>
#include <fstream>
#include <iostream>

int main(int argc, char **argv) {
    assert(argc==3);
    llama_backend_init();
    auto mp=llama_model_default_params();
    mp.load_mode=LLAMA_LOAD_MODE_MMAP;
    mp.n_gpu_layers=-1;
    auto *model=llama_model_load_from_file(argv[1],mp);
    assert(model);
    using Getter=const ggml_tensor *(*)(const llama_model *, const char *);
    auto get=reinterpret_cast<Getter>(dlsym(RTLD_DEFAULT,"_ZNK11llama_model10get_tensorEPKc"));
    assert(get);
    for(auto name:{"token_embd.weight","output.weight","blk.0.attn_q.weight","blk.51.ffn_down.weight"}) {
        auto t=get(model,name);
        assert(t && t->buffer);
        std::cerr<<"PLACEMENT "<<name<<" "<<ggml_type_name(t->type)<<" "<<ggml_backend_buffer_name(t->buffer)<<"\n";
        bool emb=std::string(name)=="token_embd.weight";
        assert(t->type==(emb?GGML_TYPE_Q8_0:GGML_TYPE_NVFP4) && ggml_backend_buffer_is_host(t->buffer)==emb);
    }
    auto params=llama_context_default_params();
    params.n_ctx=4096;
    params.n_batch=params.n_ubatch=512;
    params.n_outputs_max=params.n_outputs_max_per_seq=32;
    params.n_seq_max=1;
    params.n_threads=params.n_threads_batch=4;
    params.offload_kqv=params.op_offload=params.swa_full=params.no_perf=true;
    params.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_ENABLED;
    auto ctx=llama_init_from_model(model,params);
    assert(ctx);
    auto batch=llama_batch_ext_init(ctx);
    assert(batch);
    auto vocab=llama_model_get_vocab(model);
    int n=llama_vocab_n_tokens(vocab);
    assert(n==202048);
    auto step=[&](const int *t, int pos, int w) {
        llama_batch_ext_clear(batch);
        for(int j=0;j<w;++j) {
            auto p=pos+j;
            assert(llama_batch_ext_add_token(batch,0,t[j])==j);
            assert(llama_batch_ext_set_pos(batch,j,&p));
            assert(llama_batch_ext_set_output_logits(batch,j,true));
        }
        assert(llama_process(ctx,LLAMA_PROCESS_TYPE_DECODE,batch)==0);
        llama_synchronize(ctx);
        assert(llama_memory_seq_pos_max(llama_get_memory(ctx),0)==pos+w-1);
    };
    auto top=[&](const float *z) {
        assert(z);
        for(int i=0;i<n;++i) assert(std::isfinite(z[i]));
        return int(std::max_element(z,z+n)-z);
    };
    std::string key;
    int len;
    std::ofstream raw(argv[2],std::ios::binary);
    std::cout<<"prompt prefix index width row serial_id mixed_id exact max_abs\n";
    while(std::cin>>key>>len) {
        std::vector<int> ids(len);
        for(auto &i:ids) assert(std::cin>>i);
        auto reset=[&]() {
            double ms;
            assert(decode_prefill(ctx,batch,ids,len,512,ms));
            auto z=llama_get_logits_ith(ctx,-1);
            auto id=top(z);
            raw.write((const char *)z,4*n);
            return id;
        };
        std::vector<int> seq={reset()};
        std::vector<float> ref;
        for(int k=0;k<96;++k) {
            step(&seq[k],len+k,1);
            auto z=llama_get_logits_ith(ctx,0);
            seq.push_back(top(z));
            ref.insert(ref.end(),z,z+n);
            raw.write((const char *)z,4*n);
            if(llama_vocab_is_eog(vocab,seq.back())) break;
        }
        assert(reset()==seq[0]);
        int k=0;
        for(int target:{4,2,3,5,6,7,8,12,16,32,1}) {
            int w=std::min(target,int(seq.size())-1-k);
            if(!w) break;
            step(seq.data()+k,len+k,w);
            for(int j=0;j<w;++j,++k) {
                auto z=llama_get_logits_ith(ctx,j);
                auto a=ref.data()+k*n;
                int pred=top(z);
                raw.write((const char *)z,4*n);
                float delta=0;
                for(int v=0;v<n;++v) delta=std::max(delta,std::abs(a[v]-z[v]));
                std::cout<<key<<" "<<len<<" "<<k+1<<" "<<w<<" "<<j<<" "<<seq[k+1]<<" "<<pred<<" "<<(std::memcmp(z,a,4*n)==0)<<" "<<delta<<"\n";
            }
        }
        assert(k==int(seq.size())-1);
        std::cout.flush();
    }
    raw.close();
    assert(raw);
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
}
