#include "llama-ext.h"
#include "llama.h"
#include "ggml-backend.h"
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <vector>

constexpr int H = 6656, D = 5 * H, V = 202048;

static const char * buffer(ggml_tensor *t) {
    auto buf = t->view_src ? t->view_src->buffer : t->buffer;
    return ggml_backend_buffer_name(buf);
}

static void device(ggml_tensor *t) {
    if (strcmp(buffer(t), "CUDA0")) {
        fprintf(stderr, "unexpected placement %s %s %s\n", t->name, ggml_op_name(t->op), buffer(t));
        abort();
    }
}

struct Trace {
    int a, w, fa, mode;
    int fc=0, w1=0, flash=0, softmax=0, head=0, gate=0, top=0, score=0, lattice=0, emb=0;
    int verified=0;
    bool observe(ggml_tensor *t, bool ask) {
        bool mat = t->op == GGML_OP_MUL_MAT;
        bool select = mat && t->ne[0] == 16 && (t->ne[1] == 1 || t->ne[1] == 16);
        bool watch = (mat && (!strcmp(t->src[0]->name,"fc.weight") || !strcmp(t->src[0]->name,"selector_hidden.weight") || select))
            || t->op == GGML_OP_W1A1_MUL_MAT || t->op == GGML_OP_FLASH_ATTN_EXT
            || t->op == GGML_OP_SOFT_MAX || t->op == GGML_OP_TOP_K
            || !strcmp(t->name, "result_output") || !strcmp(t->name, "dflash2_lattice")
            || !strcmp(t->name, "inp_noise_embd");
        if (!watch) return false;
        if (ask && mode == 2) return true;
        if (mode == 2) {
            ++verified;
            if (a == 147 && w == 4)
                fprintf(stderr, "observed %s %s %s %ldx%ldx%ld src=%s\n", t->name, ggml_op_name(t->op), buffer(t),
                        t->ne[0], t->ne[1], t->ne[2], t->src[0] ? t->src[0]->name : "-");
        }
        if (!strcmp(t->name, "inp_noise_embd")) {
            assert(!strcmp(t->src[0]->name,"token_embd.weight") && t->op==GGML_OP_GET_ROWS && t->src[0]->type==GGML_TYPE_BF16 && t->ne[1]==w);
            ++emb;
            return !ask;
        }
        device(t);
        if (t->op==GGML_OP_W1A1_MUL_MAT) ++w1;
        if (t->op==GGML_OP_FLASH_ATTN_EXT) {
            for (int i=0;i<4;++i) device(t->src[i]);
            assert(t->ne[2]==w && t->src[3]->type==GGML_TYPE_F16);
            ++flash;
        }
        if (t->op==GGML_OP_SOFT_MAX) {
            assert(t->ne[1]==w);
            ++softmax;
        }
        if (t->op==GGML_OP_TOP_K) {
            assert(t->ne[0]==16 && t->ne[1]==w && t->src[0]->ne[0]==V);
            ++top;
        }
        if (mat && !strcmp(t->src[0]->name,"fc.weight")) {
            assert(t->src[0]->type==GGML_TYPE_Q4_K && t->src[1]->ne[0]==D);
            fc+=t->ne[1];
        }
        if (mat && !strcmp(t->src[0]->name,"selector_hidden.weight")) ++gate;
        if (select) ++score;
        if (!strcmp(t->name,"result_output")) {
            device(t->src[0]);
            assert(mat && !strcmp(t->src[0]->name,"output.weight") && t->src[0]->type==GGML_TYPE_BF16);
            assert(t->ne[0]==V && t->ne[1]==w && t->type==GGML_TYPE_F32);
            ++head;
        }
        if (!strcmp(t->name,"dflash2_lattice")) {
            assert(t->ne[0]==H && t->ne[1]==w && t->type==GGML_TYPE_F32);
            ++lattice;
        }
        return !ask;
    }
    void finish() {
        fprintf(stderr,"trace a=%d w=%d fa=%d mode=%d fc=%d w1=%d flash=%d softmax=%d head=%d gate=%d top=%d score=%d lattice=%d emb=%d verified=%d\n",
                a,w,fa,mode,fc,w1,flash,softmax,head,gate,top,score,lattice,emb,verified);
        if (!mode) return;
        assert(fc==a && w1==15 && flash==5*fa && softmax==5*(1-fa));
        assert(head==1 && gate==1 && top==1 && score==2 && lattice==1 && emb==1);
        assert(verified==(mode==2 ? 28 : 0));
    }
};

static void decode(llama_model *model, float *x, int a, int token, int w, int fa, int mode, const char *path) {
    Trace trace{a,w,fa,mode};
    auto dc=llama_context_default_params();
    dc.n_ctx=std::max(256,a+w+64);
    dc.n_ubatch=dc.n_batch=std::max(256,a);
    dc.n_seq_max=1;
    dc.n_threads=dc.n_threads_batch=3;
    dc.embeddings=true;
    dc.offload_kqv=true;
    dc.flash_attn_type=fa ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;
    dc.ctx_other=nullptr;
    if (mode) {
        dc.cb_eval=[](ggml_tensor *t,bool ask,void *p){ return static_cast<Trace *>(p)->observe(t,ask); };
        dc.cb_eval_user_data=&trace;
    }
    auto *ctx=llama_init_from_model(model,dc);
    assert(ctx && llama_n_threads(ctx)==3 && llama_n_threads_batch(ctx)==3);
    llama_set_causal_attn(ctx,false);
    llama_set_embeddings_nextn(ctx,true,false);
    for (int draft=0; draft<=1; ++draft) {
        auto *b=llama_batch_ext_init(ctx);
        if (!draft) {
            auto *meta=ggml_init({ggml_tensor_overhead(),nullptr,true});
            auto *t=ggml_new_tensor_2d(meta,GGML_TYPE_F32,D,a);
            t->data=x;
            const int first=llama_batch_ext_add_embd_tensor(b,0,t,0,a);
            ggml_free(meta);
            assert(first==0);
        }
        for (int i=0;i<(draft?w:a);++i) {
            if (draft) {
                const int idx=llama_batch_ext_add_token(b,0,i ? 201818 : token);
                assert(idx==i);
            }
            llama_pos pos=(draft?a:0)+i;
            llama_batch_ext_set_pos(b,i,&pos);
            llama_batch_ext_set_output_logits(b,i,draft);
        }
        int rc=llama_process(ctx,LLAMA_PROCESS_TYPE_DECODE,b);
        llama_batch_ext_free(b);
        assert(rc==0);
    }
    const float *packed=llama_get_embeddings_nextn(ctx);
    assert(packed);
    trace.finish();
    std::ofstream out(path,std::ios::binary);
    const int header[]={0x4F324644,w,H,V,1};
    out.write((const char *)header,sizeof(header));
    for (int logits=0;logits<=1;++logits) for (int i=0;i<w;++i) {
        auto *row=logits ? llama_get_logits_ith(ctx,i) : llama_get_embeddings_ith(ctx,i);
        assert(row);
        out.write((const char *)row,4*(logits?V:H));
    }
    out.write((const char *)packed,4*H*w);
    out.close();
    assert(out);
    llama_free(ctx);
    printf("OK %d %d %d %d %d\n",a,token,w,fa,mode);
    fflush(stdout);
}

int main(int argc,char **argv) {
    assert(argc==4);
    llama_backend_init();
    auto params=llama_model_default_params();
    params.n_gpu_layers=99;
    auto *model=llama_model_load_from_file(argv[1],params);
    assert(model && llama_model_n_embd(model)==H && llama_vocab_n_tokens(llama_model_get_vocab(model))==V);
    int n,a,token,w,fa,mode;
    std::vector<float> x;
    while (scanf("%d%d%d%d%d%d",&n,&a,&token,&w,&fa,&mode)==6) {
        assert(n>=0 && n<=4096 && a>=1 && token>=0 && token<V && (w==4 || w==6 || w==16));
        if (n) {
            x.resize(size_t(n)*D);
            std::ifstream in(argv[2],std::ios::binary);
            in.read((char *)x.data(),4*x.size());
            assert(in);
        }
        assert(size_t(a)*D<=x.size());
        decode(model,x.data(),a,token,w,fa,mode,argv[3]);
    }
    llama_model_free(model);
    llama_backend_free();
}
