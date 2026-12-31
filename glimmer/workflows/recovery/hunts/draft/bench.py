from pathlib import Path
s='#include <chrono>\n'+Path('../../native/tests/test_w1ax_ops.cpp').read_text()
a=s.index('        std::vector<float> w(',s.index('auto make_w =',s.index('static bool run_swiglu')))
b=s.index('        return p;',a)
s=s[:a]+'''        std::vector<int32_t> p(m*k/32);
        for(auto &v:p) v=rng();
'''+s[b:]
a=s.index('    // Reference forward',a)
s=s[:a]+s[s.index('    const size_t ctx_size',a):]
a=s.index('    std::vector<float> got',a)
s=s[:a]+'''    auto run=[&](){
        for(int j=0;j<256;j++) if(ggml_backend_graph_compute_async(backend,gf)!=GGML_STATUS_SUCCESS) abort();
        ggml_backend_synchronize(backend);
    };
    run();
    std::vector<double> elapsed;
    for(int i=0;i<7;i++){
        auto start=std::chrono::steady_clock::now();
        run();
        elapsed.push_back(std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count()/256);
    }
    std::sort(elapsed.begin(),elapsed.end());
'''+s[a:]
a=s.index('    // Note:',a)
s=s[:a]+'''    uint64_t hash=1;
    for(float f:got) if(!std::isfinite(f)) abort();
    for(size_t i=0;i<got.size()*4;i++)hash=(hash^((unsigned char*)got.data())[i])*1099511628211ULL;
    printf("n=%ld seed=%d hash=%016lx us=%.2f min=%.2f max=%.2f\\n",n,seed,hash,elapsed[3],elapsed[0],elapsed[6]);
    fflush(stdout);
    return true;
}

int main(){
    auto backend=ggml_backend_cuda_init(0);
    for(int seed:{203,204}) for(int n:{16,32}) if(!run_swiglu_ffn_case(backend,"bench",6656,19968,n,8,8,3,4,seed))return 1;
    ggml_backend_free(backend);
}
'''
Path('bench.cpp').write_text(s)
