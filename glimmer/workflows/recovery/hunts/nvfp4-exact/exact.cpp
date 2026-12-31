#define main bench_original
#include "../verify/bench.cpp"
#undef main
#include <cassert>
#include <dlfcn.h>
#include <fstream>
#include <iostream>

int main(int argc, char **argv) {
    assert(argc==4);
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
    std::string key, mode=argv[3];
    int len, depth;
    auto mem=llama_get_memory(ctx);
    std::cout<<"key prefix mode start width row kept branch serial_id observed_id exact max_abs\n";
    while(std::cin>>key>>len>>depth) {
        std::vector<int> ids(len);
        for(auto &i:ids) assert(std::cin>>i);
        auto reset=[&]() {
            double ms;
            assert(decode_prefill(ctx,batch,ids,len,512,ms));
            return llama_get_logits_ith(ctx,-1);
        };
        auto cut=[&](int k) {
            assert(llama_memory_seq_rm(mem,0,len+k,-1));
            assert(llama_memory_seq_pos_max(mem,0)==len+k-1);
        };
        std::string file=std::string(argv[2])+"/"+key;
        const size_t bytes=n*sizeof(float);
        auto wrong=[](int i){ return i==42?43:42; };
        if(mode=="record") {
            std::ofstream raw(file,std::ios::binary);
            auto z=reset();
            raw.write((const char*)z,bytes);
            int next=top(z);
            for(int k=0;k<depth;k++) {
                step(&next,len+k,1);
                z=llama_get_logits_ith(ctx,0);
                raw.write((const char*)z,bytes);
                next=top(z);
                if(llama_vocab_is_eog(vocab,next)) std::cerr<<"EOG "<<key<<" "<<k+1<<"\n";
            }
            z=reset();
            std::ifstream in(file,std::ios::binary);
            raw.flush();
            std::vector<float> a(n);
            for(int k=0;k<depth;k+=4) {
                int tokens[4];
                for(int j=0;j<4;j++) {
                    assert(in.read((char*)a.data(),bytes));
                    tokens[j]=top(a.data());
                }
                if(k%16==0) {
                    for(int j=0;j<3;j++) step(tokens+j,len+k+j,1);
                    int bad=wrong(tokens[3]);
                    step(&bad,len+k+3,1);
                    z=llama_get_logits_ith(ctx,0);
                    top(z);
                    raw.write((const char*)z,bytes);
                    cut(k+3);
                    step(tokens+3,len+k+3,1);
                } else for(int j=0;j<4;j++) step(tokens+j,len+k+j,1);
            }
            raw.close();
            assert(raw);
        }
        std::ifstream raw(file,std::ios::binary);
        std::vector<float> ref((depth+1+depth/16)*size_t(n));
        assert(raw.read((char*)ref.data(),ref.size()*sizeof(float)));
        assert(raw.peek()==EOF);
        std::vector<int> seq;
        for(int k=0;k<depth;k++) seq.push_back(top(ref.data()+k*n));
        auto replay=[&](std::string tag, std::vector<int> widths, bool mixed) {
            auto z=reset();
            assert(std::memcmp(z,ref.data(),bytes)==0);
            int k=0,i=0;
            while(k<depth) {
                bool poison=mixed && k%16==0;
                int w=poison?4:std::min(widths[i++%widths.size()],depth-k);
                int keep=w;
                if(mixed) {
                    if(poison) keep=3;
                    else keep=std::min({w,16-k%16,1+(i*7+i/3)%w});
                }
                std::vector<int> draft(seq.begin()+k,seq.begin()+k+w);
                if(poison) draft.back()=wrong(draft.back());
                step(draft.data(),len+k,w);
                for(int j=0;j<w;j++) {
                    bool branch=poison && j==3;
                    auto a=ref.data()+(branch?depth+1+k/16:k+j+1)*n;
                    auto b=llama_get_logits_ith(ctx,j);
                    bool same=std::memcmp(a,b,bytes)==0;
                    float delta=0;
                    if(!same) for(int v=0;v<n;++v) delta=std::max(delta,std::abs(a[v]-b[v]));
                    std::cout<<key<<" "<<len<<" "<<tag<<" "<<k<<" "<<w<<" "<<j<<" "<<keep<<" "<<branch<<" "<<top(a)<<" "<<top(b)<<" "<<same<<" "<<delta<<"\n";
                }
                k+=keep;
                if(keep<w) cut(k);
            }
            std::cout.flush();
            std::cerr<<"REPLAY "<<key<<" "<<tag<<"\n";
        };
        if(mode=="record" || mode=="narrow") {
            replay("fixed4",{4},false);
            replay("mixed",{2,4,1,3,4,2,3,1,4},true);
        } else if(mode=="wide") {
            for(int w:{5,6,7,8,12,16,32}) replay(std::to_string(w),{w},false);
            replay("wide_mix",{5,9,12,8,6,7,16,31,32,4,2,1,3},true);
        } else if(mode=="sweep") {
            std::vector<int> widths;
            for(int j=5;j<=32;j++) widths.push_back(j);
            replay("sweep",widths,true);
        } else if(mode=="serial") replay("one",{1},false);
        else std::abort();
    }
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
}
