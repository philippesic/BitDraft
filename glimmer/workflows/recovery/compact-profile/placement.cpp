#include "ggml-backend.h"
#include <dlfcn.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>

extern "C" ggml_status ggml_backend_sched_graph_compute_async(ggml_backend_sched_t s,ggml_cgraph *g) {
    static auto fn = (decltype(&ggml_backend_sched_graph_compute_async))dlsym(RTLD_NEXT,"ggml_backend_sched_graph_compute_async");
    static FILE *f = fopen(getenv("PLACEMENT"),"w");
    auto status=fn(s,g);
    int gpu=0, other=0, w1=0, lattice=0, tok_rows=0, out_rows=0;
    void *tok=nullptr,*out=nullptr;
    for(int i=0;i<ggml_graph_n_nodes(g);i++){
        auto t=ggml_graph_node(g,i);
        if (!(t->flags & GGML_TENSOR_FLAG_COMPUTE)) continue;
        if(t->op==GGML_OP_NONE || t->op==GGML_OP_VIEW || t->op==GGML_OP_TRANSPOSE || t->op==GGML_OP_PERMUTE || t->op==GGML_OP_RESHAPE) continue;
        auto b=ggml_backend_sched_get_tensor_backend(s,t);
        auto name=b?ggml_backend_name(b):"NULL";
        if(!strcmp(name,"CUDA0")) gpu++;
        else {other++;fprintf(f,"other %s %s %s\n",name,ggml_op_desc(t),t->name);}
        if(t->op==GGML_OP_W1A1_MUL_MAT) w1++;
        if(strstr(t->name,"dflash2_lattice")) lattice++;
        for(auto src:t->src){
            if(!src) continue;
            if(!strcmp(src->name,"token_embd.weight")) {tok=src->data;tok_rows=t->ne[1];}
            if(!strcmp(src->name,"output.weight")) {out=src->data;out_rows=t->ne[1];}
        }
    }
    fprintf(f,"graph status=%d cuda=%d other=%d w1=%d lattice=%d tok=%p out=%p tok_rows=%d out_rows=%d\n",status,gpu,other,w1,lattice,tok,out,tok_rows,out_rows);
    fflush(f);
    return status;
}
