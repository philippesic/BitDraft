#include "speculative.h"
#include <cassert>
#include <cmath>
#include <cstring>
#include <iostream>
#include <vector>

constexpr int A = 2060, T = 4096, D = 33280;
using std::vector;
using std::cout;
using std::endl;
#include "trace.hpp"

int main(int argc, char **argv) {
    assert(argc==2);
    bool binary=std::string(argv[1])=="w1";
    assert(binary || std::string(argv[1])=="q4");
    cout<<"model="<<argv[1]<<endl;
    llama_tokens ids(T);
    vector<ggml_bf16_t> raw(T*D);
    assert(fread(ids.data(),sizeof(int),T,stdin)==T);
    assert(fread(raw.data(),sizeof(ggml_bf16_t),T*D,stdin)==T*D);
    assert(getchar()==EOF);
    llama_backend_init();
    auto mp=llama_model_default_params();
    mp.n_gpu_layers=0;
    mp.load_mode=LLAMA_LOAD_MODE_MMAP;
    mp.use_extra_bufts=false;
    auto *target=llama_model_load_from_file("../../glimmer-pilot/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf",mp);
    assert(target);
    auto cp=llama_context_default_params();
    cp.n_threads=cp.n_threads_batch=4;
    cp.n_ctx=T;
    cp.n_batch=512;
    cp.n_ubatch=256;
    cp.swa_full=false;
    cp.offload_kqv=false;
    cp.kv_unified=false;
    cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_ENABLED;
    auto *tc=llama_init_from_model(target,cp);
    assert(tc);
    for (int w:{4,6,16}) {
        Trace trace;
        common_params base;
        base.load_mode=LLAMA_LOAD_MODE_MMAP;
        base.n_ctx=T;
        base.n_batch=512;
        base.n_ubatch=256;
        base.n_parallel=1;
        base.no_kv_offload=true;
        base.cpuparams.n_threads=base.cpuparams_batch.n_threads=4;
        base.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_ENABLED;
        base.cb_eval=[](ggml_tensor *t,bool ask,void *data) {
            return static_cast<Trace *>(data)->observe(t,ask);
        };
        base.cb_eval_user_data=&trace;
        auto &params=base.speculative;
        params.types={COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH};
        params.draft.mparams.path=binary ? "../raw-head/v1/w1a8-Q4_K.gguf" : "../../glimmer-pilot/dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf";
        params.draft.n_gpu_layers=0;
        params.draft.ctx_paired=true;
        params.draft.n_max=w-1;
        auto draft_params=common_base_params_to_speculative(base);
        cp=common_context_params_to_llama(draft_params);
        assert(!cp.swa_full && !cp.kv_unified && cp.n_seq_max==1 && cp.n_outputs_max==unsigned(w));
        auto owner=common_speculative_init_from_params(draft_params,target,tc);
        auto *draft=owner->model();
        auto *dc=owner->context();
        assert(dc && draft && llama_model_n_swa(draft)==2048 && llama_model_n_layer_swa(draft)==5);
        assert(llama_n_ctx(dc)==T && llama_n_ubatch(dc)==256 && llama_n_batch(dc)==512);
        params.draft.ctx_tgt=tc;
        params.draft.ctx_dft=dc;
        auto *memory=llama_get_memory(dc);
        vector<float> features(D*256);
        trace.features=features.data();
        auto inject=[&](int start,int end) {
            while (start<end) {
                int count=std::min(256,end-start);
                trace.begin(start,count,true);
                int before=trace.fc;
                ggml_bf16_to_fp32_row(raw.data()+start*D,features.data(),count*D);
                auto *b=llama_batch_ext_init(dc);
                for(int i=0;i<count;i++){
                    llama_embd embd={features.data()+i*D,1,D};
                    int idx=llama_batch_ext_add_embd(b,0,embd);
                    assert(idx==i);
                    int pos=start+i;
                    llama_batch_ext_set_pos(b,idx,&pos);
                    llama_batch_ext_set_output_logits(b,idx,false);
                }
                assert(llama_process(dc,LLAMA_PROCESS_TYPE_DECODE,b)==0);
                llama_batch_ext_free(b);
                assert(trace.writes==2*L && trace.rotations==L && trace.flash==0);
                assert(trace.fc==before+count);
                start+=count;
            }
        };
        auto *spec=common_speculative_init(params,1);
        assert(spec);
        int injected=0;
        for (int a:{A,4080}){
            if (binary && a!=A) break;
            inject(injected,a);
            injected=a;
            trace.anchor=a;
            trace.token=ids[a];
            llama_tokens prefix(ids.begin(),ids.begin()+a);
            common_speculative_begin(spec,0,prefix);
            auto rollback=[&]() {
                assert(llama_memory_seq_rm(memory,0,a,-1));
                assert(llama_memory_seq_pos_max(memory,0)==a-1);
            };
            auto run=[&](int perturb=-1,bool inclusive=false) {
                assert(llama_memory_seq_pos_max(memory,0)==a-1);
                trace.begin(a,w,false);
                trace.perturb=perturb;
                trace.inclusive=inclusive;
                llama_tokens result;
                auto &p=common_speculative_get_draft_params(spec,0);
                p.drafting=true;
                p.pos0=a;
                p.id_last=ids[a];
                p.prompt=&prefix;
                p.result=&result;
                common_speculative_draft(spec);
                assert(result.size()==size_t(w-1));
                assert(llama_memory_seq_pos_max(memory,0)==a+w-1);
                if (trace.enabled) {
                    assert(trace.binary_ops==(binary ? 15 : 0));
                    assert(trace.writes==2*L && trace.rotations==2*L && trace.noise==1 && trace.flash==L);
                    assert(!trace.out.first.empty() && !trace.out.hidden.empty() && trace.saved_row==-1);
                    for (float x:trace.out.first) assert(std::isfinite(x));
                    for (float x:trace.out.hidden) assert(std::isfinite(x));
                }
                auto *lattice=llama_get_embeddings_nextn(dc);
                assert(lattice);
                trace.out.lattice.assign(lattice,lattice+w*6656);
                trace.out.tokens=result;
                rollback();
                return trace.out;
            };
            cout<<"anchor="<<a<<" width="<<w<<endl;
            trace.record=true;
            trace.summary.open(std::string(argv[1])+"-mask-"+std::to_string(a)+"-"+std::to_string(w)+".txt");
            auto native=run();
            cout<<"noise physical="<<trace.kv[0][1].row(a)<<".."<<trace.kv[0][1].row(a+w-1)<<endl;
            if (a==4080) assert(trace.kv[0][1].row(a)==1776);
            trace.summary.close();
            trace.record=false;
            trace.enabled=false;
            auto unobserved=run();
            assert(unobserved.tokens==native.tokens && unobserved.lattice==native.lattice);
            trace.enabled=true;
            auto changed=[&](const Output &ref,const Output &other,int key,bool inc) {
                std::string pattern;
                for(int j=0;j<w;j++) {
                    bool effect=memcmp(ref.first.data()+4096*j,other.first.data()+4096*j,4096*sizeof(float))!=0;
                    pattern+=effect?'1':'0';
                    assert(effect==(key<a+w && a+j-key<=2047+int(inc)));
                }
                bool hidden=memcmp(ref.hidden.data(),other.hidden.data(),ref.hidden.size()*sizeof(float))!=0;
                assert(hidden==(pattern.find('1')!=std::string::npos));
                if (!hidden) assert(ref.tokens==other.tokens && ref.lattice==other.lattice);
                cout<<(inc?"inclusive":"native")<<" V["<<key<<"] changed_first_FA="<<pattern<<" hidden="<<hidden<<endl;
            };
            for (int key:{a-2049,a-2048,a-2047,a-2046,a+w-1-2048,a+w-1}) {
                if (!binary || key==a-2048 || key==a-2047) changed(native,run(key),key,false);
            }
            auto inclusive=run(-1,true);
            assert(native.first!=inclusive.first && native.hidden!=inclusive.hidden);
            int drift=0;
            for (int j=0;j<w;j++) {
                drift+=memcmp(native.hidden.data()+6656*j,inclusive.hidden.data()+6656*j,6656*sizeof(float))!=0;
            }
            cout<<"inclusive hidden rows changed="<<drift<<"/"<<w<<endl;
            auto score=[&](const Output &result) {
                int s=0;
                while(s<w-1 && ids[a+1+s]==result.tokens[s]) ++s;
                return s;
            };
            auto report=[&](const Output &result) {
                auto *p=result.lattice.data()+6656;
                int prev=std::find(p,p+16,result.tokens[0])-p;
                assert(prev<16);
                p+=6656;
                int label=std::find(p,p+16,ids[a+2])-p;
                auto *scores=p+16+16*prev;
                int best=std::max_element(scores,scores+16)-scores;
                assert(result.tokens[1]==p[best]);
                cout<<"second label in_top16="<<(label<16);
                if(label<16) cout<<" winning_margin="<<scores[best]-scores[label];
                cout<<endl;
            };
            cout<<"native ";
            report(native);
            cout<<"inclusive ";
            report(inclusive);
            cout<<"prefix native="<<score(native)<<" inclusive="<<score(inclusive)
                <<" proposals_equal="<<(native.tokens==inclusive.tokens)<<endl;
            cout<<"changed proposal slots";
            for(int j=1;j<w;j++) if(native.tokens[j-1]!=inclusive.tokens[j-1]) cout<<" "<<j;
            cout<<endl;
            for(int key:{a-2049,a-2048,a-2047,a-2046,a+w-1-2048}){
                if (!binary || key==a-2048) changed(inclusive,run(key,true),key,true);
            }
            if (a==A && !binary) {
                inject(a,a+w+1);
                assert(llama_memory_seq_pos_max(memory,0)==a+w);
                rollback();
                auto restored=run();
                assert(restored.first==native.first && restored.hidden==native.hidden && restored.lattice==native.lattice && restored.tokens==native.tokens);
                changed(native,run(a+w),a+w,false);
                cout<<"future target rollback exact, stale physical row="<<trace.kv[0][1].row(a+w)<<endl;
            }
            auto repeat=run();
            assert(native.first==repeat.first && native.hidden==repeat.hidden && native.tokens==repeat.tokens);
            cout<<"repeat exact, no node splits lattice exact"<<endl;
        }
        common_speculative_free(spec);
        cout<<"PASS flash="<<trace.total_flash<<" cells="<<trace.total_cells<<" fc_positions="<<trace.fc<<" kv_writes="<<trace.total_writes<<" binary_matmuls="<<trace.total_binary<<endl;
    }
    llama_free(tc);
    llama_model_free(target);
    llama_backend_free();
}
