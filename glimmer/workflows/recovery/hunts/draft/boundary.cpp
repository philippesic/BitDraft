#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include <vector>
#include <algorithm>
#include <numeric>
#include <chrono>
#include <random>
#include <cstdio>
#include <cstring>
uint32_t ordered(float f){
    uint32_t u;
    memcpy(&u,&f,4);
    return u>>31?~u:u^0x80000000;
}
int main(){
 auto backend=ggml_backend_cuda_init(0);
 for(int n:{16,32,4,3,5,6,7,8,9,10}) {
    int m=n>=5&&n<=10?65536+(n-8)*1024+1:n==4?5003:n==3?131073:202048;
    int k=n==4?7:n==5?1:n==6?255:n==7?256:n==8?1024:n==9?m:n==10?m-1:16;
    auto ctx=ggml_init({2*1024*1024,nullptr,true});
    auto x=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,m,n);
    auto y=ggml_top_k(ctx,x,k);
    auto g=ggml_new_graph(ctx);
    ggml_build_forward_expand(g,y);
    auto buf=ggml_backend_alloc_ctx_tensors(ctx,backend);
    std::vector<float> a(n*m);
    std::vector<int> got(n*k),ids(m);
    for(int seed:{203,204,205,206}){
        std::mt19937 rng(seed);
        for(auto &v:a)v=seed==206?1.f:seed==205?float(rng()%257):float(int(rng()))*1e-8f;
        if(n>=5&&n<=10&&seed==204)for(auto &v:a)v=rng()%2?0.f:-0.f;
        ggml_backend_tensor_set(x,a.data(),0,a.size()*4);
        auto replay=[&](){
          for(int i=0;i<128;i++)if(ggml_backend_graph_compute_async(backend,g)!=GGML_STATUS_SUCCESS)abort();
          ggml_backend_synchronize(backend);
        };
        replay();
        std::vector<double> times;
        for(int i=0;i<7;i++){
          auto t=std::chrono::steady_clock::now();
          replay();
          times.push_back(std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-t).count()/128);
        }
        std::sort(times.begin(),times.end());
        ggml_backend_tensor_get(y,got.data(),0,got.size()*4);
        for(int r=0;r<n;r++){
          std::iota(ids.begin(),ids.end(),0);
          std::partial_sort(ids.begin(),ids.begin()+k,ids.end(),[&](int i,int j){
            auto l=ordered(a[r*m+i]),h=ordered(a[r*m+j]);
            return l==h?i<j:l>h;
          });
          std::sort(ids.begin(),ids.begin()+k);
          auto row=got.begin()+r*k;
          std::sort(row,row+k);
          if(!std::equal(row,row+k,ids.begin())){printf("FAIL row %d\n",r);return 1;}
        }
        printf("PASS n=%d seed=%d us=%.2f min=%.2f max=%.2f\n",n,seed,times[3],times[0],times[6]);
        fflush(stdout);
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
 }
 ggml_backend_free(backend);
}
