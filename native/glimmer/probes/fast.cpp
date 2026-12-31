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
        if (t->op==GGML_OP_W1A1_MUL_MAT) { assert(t->op_params[2]==8 && t->ne[1]==w); ++w1; }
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
    void finish(int injected) {
        fprintf(stderr,"trace a=%d w=%d fa=%d mode=%d fc=%d w1=%d flash=%d softmax=%d head=%d gate=%d top=%d score=%d lattice=%d emb=%d verified=%d\n",
                a,w,fa,mode,fc,w1,flash,softmax,head,gate,top,score,lattice,emb,verified);
        if (!mode) return;
        assert(fc==injected && w1==15 && flash==5*fa && softmax==5*(1-fa));
        assert(head==1 && gate==1 && top==1 && score==2 && lattice==1 && emb==1);
        assert(verified==(mode==2 ? 27+(injected>0) : 0));
    }
};

#include "ggml-cuda.h"
#include "ggml-alloc.h"
#include <chrono>
#include <sys/mman.h>
#include <sys/stat.h>
#include <string>

using Clock = std::chrono::steady_clock;
struct Timer {
    Clock::time_point t = Clock::now();
    double lap() {
        auto now = Clock::now();
        double ms = std::chrono::duration<double,std::milli>(now - t).count();
        t = now;
        return ms;
    }
};

struct Context {
    llama_context *ctx = nullptr;
    llama_batch_ext *batch = nullptr;
    Trace trace{};
    ggml_context *store = nullptr;
    ggml_tensor *features = nullptr;
    ggml_backend_buffer_t storage = nullptr;
    int uploaded = 0;
    int end = 0, stream = -1;

    void open(llama_model *model, int a, int w) {
        auto dc = llama_context_default_params();
        dc.n_ctx = std::max(256, a+w+64);
        dc.n_ubatch = dc.n_batch = std::max(256, a);
        dc.n_seq_max = 1;
        dc.n_threads = dc.n_threads_batch = 3;
        dc.embeddings = true;
        dc.offload_kqv = true;
        dc.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        dc.ctx_other = nullptr;
        dc.cb_eval = [](ggml_tensor *t, bool ask, void *p) {
            return static_cast<Trace *>(p)->observe(t,ask);
        };
        dc.cb_eval_user_data = &trace;
        ctx = llama_init_from_model(model, dc);
        assert(ctx && llama_n_threads(ctx)==3 && llama_n_threads_batch(ctx)==3);
        llama_set_causal_attn(ctx, false);
        llama_set_embeddings_nextn(ctx, true, false);
        batch = llama_batch_ext_init(ctx);
        assert(batch);
    }

    void close() {
        if (!ctx) return;
        if (store) {
            ggml_backend_buffer_free(storage);
            ggml_free(store);
            store = nullptr;
            uploaded = 0;
        }
        llama_batch_ext_free(batch);
        llama_free(ctx);
        ctx = nullptr;
        end = 0;
        stream = -1;
    }

    void truncate(int n) {
        auto mem = llama_get_memory(ctx);
        if (n == 0) llama_memory_clear(mem, true);
        else assert(llama_memory_seq_rm(mem, 0, n, -1));
        assert(llama_memory_seq_pos_max(mem, 0)==n-1);
        if (n) assert(llama_memory_seq_pos_min(mem, 0)==0);
    }

    void submit(int pos, int n, bool draft) {
        for (int i=0; i<n; ++i) {
            const llama_pos p[] = {pos+i, pos+i, pos+i, 0};
            assert(llama_batch_ext_set_pos(batch,i,p));
            assert(llama_batch_ext_set_output_logits(batch,i,draft));
        }
        assert(llama_process(ctx,LLAMA_PROCESS_TYPE_DECODE,batch)==0);
        llama_synchronize(ctx);
        assert(llama_memory_seq_pos_max(llama_get_memory(ctx),0)==pos+n-1);
        llama_batch_ext_clear(batch);
    }

    void call(llama_model *model, float *x, float *out, const std::string &policy,
              int row, int a, int token, int w, int post) {
        Timer timer;
        bool fresh = policy=="fresh";
        bool init = !ctx;
        if (init) open(model, fresh?a:4032, fresh?w:6);
        bool descending = policy=="descending";
        assert(row!=stream || (descending ? a<=end : a>=end));
        int from = 0;
        if (row==stream && policy!="reset") {
            if (a==end) from = a;
            else if (policy=="delta") from = end;
            else if (policy=="tail") from = std::min(end,std::max(0,a-256));
        }
        if (!init && from!=end) truncate(from);
        trace = Trace{a,w,1,post?2:1};
        double setup = timer.lap();
        int added = a-from;
        bool resident = policy=="resident" || descending;
        bool lean = resident || policy=="lean";
        int sent = added;
        if (added && resident) {
            if (!store) {
                store = ggml_init({ggml_tensor_overhead(),nullptr,true});
                features = ggml_new_tensor_2d(store,GGML_TYPE_F32,D,4032);
                storage = ggml_backend_alloc_ctx_tensors_from_buft(store,ggml_backend_cuda_buffer_type(0));
                assert(storage);
                device(features);
            }
            if (row!=stream) uploaded = 0;
            sent = std::max(0,a-uploaded);
            assert(from==0);
            if (sent) {
                ggml_backend_tensor_set(features,x+size_t(D)*uploaded,4*size_t(D)*uploaded,4*size_t(D)*sent);
                uploaded = a;
            }
            assert(uploaded>=a);
            assert(llama_batch_ext_add_embd_tensor(batch,0,features,0,a)==0);
        } else if (added) {
            auto *meta = ggml_init({ggml_tensor_overhead(),nullptr,true});
            auto *t = ggml_new_tensor_2d(meta,GGML_TYPE_F32,D,a);
            t->data = x;
            assert(llama_batch_ext_add_embd_tensor(batch,0,t,from,added)==0);
            ggml_free(meta);
        }
        double upload = timer.lap();
        if (added) {
            if (lean) llama_set_embeddings(ctx,false);
            submit(from,added,false);
            if (lean) llama_set_embeddings(ctx,true);
        }
        double inject = timer.lap();
        for (int i=0; i<w; ++i)
            assert(llama_batch_ext_add_token(batch,0,i?201818:token)==i);
        submit(a,w,true);
        double block = timer.lap();
        auto *packed = llama_get_embeddings_nextn(ctx);
        assert(packed);
        for (int i=0;i<w;++i) {
            memcpy(out+H*i,llama_get_embeddings_ith(ctx,i),4*H);
            memcpy(out+H*w+V*i,llama_get_logits_ith(ctx,i),4*V);
        }
        memcpy(out+(H+V)*w,packed,4*H*w);
        trace.finish(added);
        double copy = timer.lap();
        if (fresh) close();
        else {
            truncate(a);
            stream = row;
            end = a;
        }
        printf("OK %s %d %d %d %d %d %d %d %d %.6f %.6f %.6f %.6f %.6f %.6f\n",
            policy.c_str(),row,a,token,w,init,added,trace.verified,sent,setup,upload,inject,block,copy,timer.lap());
        fflush(stdout);
    }
};

int main(int argc,char **argv) {
    assert(argc==4);
    int input = atoi(argv[2]), output = atoi(argv[3]);
    struct stat st;
    assert(fstat(input,&st)==0);
    auto *x = (float*)mmap(nullptr,st.st_size,PROT_READ,MAP_SHARED,input,0);
    auto *out = (float*)mmap(nullptr,4*6*(2*H+V),PROT_WRITE,MAP_SHARED,output,0);
    assert(x!=MAP_FAILED && out!=MAP_FAILED);
    llama_backend_init();
    auto params = llama_model_default_params();
    params.n_gpu_layers = 99;
    auto *model = llama_model_load_from_file(argv[1],params);
    assert(model && llama_model_n_embd(model)==H && llama_vocab_n_tokens(llama_model_get_vocab(model))==V);
    puts("READY"); fflush(stdout);
    Context c;
    char name[16];
    int row,a,token,w,post;
    while (scanf("%15s",name)==1) {
        std::string policy(name);
        if (policy=="end") {
            c.close();
            puts("END"); fflush(stdout);
            continue;
        }
        assert(policy=="fresh" || policy=="reset" || policy=="pair" || policy=="delta" || policy=="tail" || policy=="lean" || policy=="resident" || policy=="descending");
        assert(scanf("%d%d%d%d%d",&row,&a,&token,&w,&post)==5);
        assert(row>=0 && (row+a)*int64_t(D)*4<=st.st_size && a>=1 && a<=4032);
        assert(token>=0 && token<V && (w==4 || w==6));
        c.call(model,x+size_t(row)*D,out,policy,row,a,token,w,post);
    }
    c.close();
    llama_model_free(model);
    llama_backend_free();
}
