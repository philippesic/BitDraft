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
    assert(fread(ids.data(),sizeof(int),T,stdin)==T);
    assert(getchar()==EOF);
    llama_backend_init();
    auto mp=llama_model_default_params();
    mp.n_gpu_layers=99;
    mp.load_mode=LLAMA_LOAD_MODE_MMAP;
    mp.use_extra_bufts=false;
    auto *target=llama_model_load_from_file("../../glimmer-pilot/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf",mp);
    assert(target);
    cout<<"step=1 target loaded"<<endl;
    auto cp=llama_context_default_params();
    cp.n_threads=cp.n_threads_batch=3;
    cp.n_ctx=T;
    cp.n_batch=512;
    cp.n_ubatch=256;
    cp.swa_full=false;
    cp.offload_kqv=true;
    cp.kv_unified=false;
    cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_ENABLED;
    auto *tc=llama_init_from_model(target,cp);
    assert(tc);
    for (int w:{4}) {
        Trace trace;
        common_params base;
        base.load_mode=LLAMA_LOAD_MODE_MMAP;
        base.n_ctx=T;
        base.n_batch=512;
        base.n_ubatch=256;
        base.n_parallel=1;
        base.no_kv_offload=false;
        base.cpuparams.n_threads=base.cpuparams_batch.n_threads=3;
        base.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_ENABLED;
        base.cb_eval=[](ggml_tensor *t,bool ask,void *data) {
            return static_cast<Trace *>(data)->observe(t,ask);
        };
        base.cb_eval_user_data=&trace;
        auto &params=base.speculative;
        params.types={COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH};
        params.draft.mparams.path=binary ? "../raw-head/v1/w1a8-Q4_K.gguf" : "../raw-head/v1/matched-Q4_K.gguf";
        params.draft.n_gpu_layers=99;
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
        auto *spec=common_speculative_init(params,1);
        assert(spec && llama_supports_embd_row(dc));
        cout<<"step=2 paired draft and target"<<endl;
        auto *target_memory=llama_get_memory(tc);
        auto inject=[&](int start,int end) {
            while (start<end) {
                int count=std::min(256,end-start);
                trace.begin(start,count,true);
                int before=trace.fc;
                common_batch b(tc);
                for(int i=0;i<count;i++) {
                    b.add(ids[start+i],start+i,0,i==count-1);
                }
                assert(llama_process(tc,LLAMA_PROCESS_TYPE_DECODE,b.get())==0);
                assert(common_speculative_process(spec,b));
                assert(trace.writes==2*L && trace.rotations==L && trace.flash==0);
                assert(trace.fc==before+count && trace.gathers==trace.fc);
                start+=count;
                assert(llama_memory_seq_pos_max(memory,0)==start-1 && llama_memory_seq_pos_max(target_memory,0)==start-1);
                cout<<"step="<<start<<" verified live input"<<endl;
            }
        };
        int a=A;
        {
            inject(0,a);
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
            auto capture=[&](std::string suffix) {
                auto path=std::string(argv[1])+"-"+suffix;
                trace.record=true;
                trace.summary.open(path+".txt");
                trace.raw_mask.open(path+".f16",std::ios::binary);
                auto output=run();
                trace.summary.close();
                trace.raw_mask.close();
                assert(trace.summary && trace.raw_mask);
                trace.record=false;
                return output;
            };
            auto native=capture("clean");
            cout<<"noise physical="<<trace.kv[0][1].row(a)<<".."<<trace.kv[0][1].row(a+w-1)<<endl;
            trace.enabled=false;
            auto unobserved=run();
            auto compare=[&](const char *label,const Output &x,const Output &y) {
                int moved=0, missing=0, different=0;
                float err=0;
                int idx[4][16]={};
                for (int j=1;j<w;j++) {
                    auto *p=x.lattice.data()+j*6656, *q=y.lattice.data()+j*6656;
                    for (int k=0;k<16;k++) {
                        idx[j][k]=std::find(q,q+16,p[k])-q;
                        if (idx[j][k]==16) ++missing;
                        else if (idx[j][k]!=k) ++moved;
                    }
                    for (int i=0;i<(j==1?1:16);i++) for(int k=0;k<16;k++){
                        if (idx[j][k]==16 || idx[j-1][i]==16) continue;
                        float a=p[16+i*16+k], b=q[16+idx[j-1][i]*16+idx[j][k]];
                        assert(std::isfinite(a) && std::isfinite(b));
                        different+=a!=b;
                        err=std::max(err,std::abs(a-b));
                    }
                }
                cout<<label<<" proposals_equal="<<(x.tokens==y.tokens)<<" packed_equal="<<(x.lattice==y.lattice)
                    <<" moved="<<moved<<" missing="<<missing<<" score_diff="<<different<<" max_err="<<err<<endl;
                return !missing && !different && x.tokens==y.tokens;
            };
            bool unsplit_equal=compare("unsplit",native,unobserved);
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
                if (!hidden) assert(compare("masked",ref,other));
                cout<<(inc?"inclusive":"native")<<" V["<<key<<"] changed_first_FA="<<pattern<<" hidden="<<hidden<<endl;
            };
            inject(a,a+w+1);
            assert(llama_memory_seq_pos_max(memory,0)==a+w);
            assert(llama_memory_seq_rm(target_memory,0,a,-1));
            assert(llama_memory_seq_pos_max(target_memory,0)==a-1);
            rollback();
            cout<<"rollback target and draft to "<<a-1<<endl;
            auto restored=capture("rollback");
            assert(restored.first==native.first && restored.hidden==native.hidden && compare("rollback",native,restored));
            cout<<"future target rollback exact, stale physical row="<<trace.kv[0][1].row(a+w)<<endl;
            for (int key:{a+w,a-2049,a-2048,a-2047,a-2046,a-2045,a+w-1}) changed(restored,run(key),key,false);
            auto inclusive=run(-1,true);
            assert(restored.first!=inclusive.first && restored.hidden!=inclusive.hidden);
            for (int key:{a-2049,a-2048,a-2047,a-2046,a-2045}) changed(inclusive,run(key,true),key,true);
            auto repeat=run();
            assert(native.first==repeat.first && native.hidden==repeat.hidden && compare("repeat",native,repeat));
            cout<<"repeat exact, unsplit semantic equality="<<unsplit_equal<<endl;
            assert(unsplit_equal);
        }
        common_speculative_free(spec);
        cout<<"PASS flash="<<trace.total_flash<<" cells="<<trace.total_cells<<" fc_positions="<<trace.fc<<" kv_writes="<<trace.total_writes<<" binary_matmuls="<<trace.total_binary<<endl;
    }
    llama_free(tc);
    llama_model_free(target);
    llama_backend_free();
}
