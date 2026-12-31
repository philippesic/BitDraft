#include "ggml-backend.h"

const char *cuda(ggml_tensor *x) {
    auto buf=x->view_src ? x->view_src->buffer : x->buffer;
    auto dev=ggml_backend_buft_get_device(ggml_backend_buffer_get_type(buf));
    auto *name=ggml_backend_buffer_name(buf);
    if (!dev || ggml_backend_dev_type(dev)!=GGML_BACKEND_DEVICE_TYPE_GPU || strcmp(name,"CUDA0")) {
        std::cerr<<"Unexpected buffer: "<<x->name<<" "<<name<<endl;
        abort();
    }
    return name;
}

template<typename U> vector<U> read_tensor(ggml_tensor *x) {
    assert(ggml_is_contiguous(x) && ggml_element_size(x)==sizeof(U));
    vector<U> v(ggml_nelements(x));
    ggml_backend_tensor_get(x,v.data(),0,v.size()*sizeof(U));
    return v;
}

constexpr int L = 5, R = 2304, H = 1024;
struct Cell {
    int position = -1;
    bool noise = false;
};
struct Bank {
    Cell cells[R];
    void *data = nullptr;
    int row(int position) const {
        for (int i=0; i<R; ++i) if (cells[i].position==position) return i;
        return -1;
    }
};
struct Output {
    vector<float> first, hidden, lattice;
    llama_tokens tokens;
};
struct Trace {
    Bank kv[L][2];
    bool injecting = true, inclusive = false, record = false, enabled = true;
    int start, count, anchor, token, perturb = -1;
    int writes = 0, rotations = 0, flash = 0, noise = 0, saved_row = -1;
    int fc=0, binary_ops=0, total_binary=0;
    int gathers=0;
    ggml_tensor *features=nullptr;
    vector<ggml_fp16_t> mask;
    std::ofstream raw_mask;
    int total_flash = 0, total_cells = 0, total_writes = 0;
    ggml_fp16_t saved[H];
    Output out;
    std::ofstream summary;

    void begin(int pos, int n, bool inject) {
        start=pos;
        count=n;
        injecting=inject;
        writes=rotations=flash=noise=binary_ops=0;
        out={};
    }

    void store(ggml_tensor *t) {
        char kind;
        int l;
        assert(sscanf(t->name, "cache_%c_l%d", &kind, &l)==2);
        assert(l>=0 && l<L && (kind=='k' || kind=='v'));
        auto &bank=kv[l][kind=='v'];
        assert(!bank.data || bank.data==t->data);
        bank.data=t->data;
        auto *idx=t->src[1], *src=t->src[0];
        assert(idx->type==GGML_TYPE_I64 && idx->ne[0]==count && ggml_is_contiguous(idx));
        assert(src->type==GGML_TYPE_F32 && src->ne[0]==H && src->ne[1]==count);
        assert(t->ne[0]==H && t->ne[1]==R && t->type==GGML_TYPE_F16 && ggml_is_contiguous(t));
        cuda(t);
        auto indices=read_tensor<int64_t>(idx);
        auto rows=read_tensor<ggml_fp16_t>(t);
        vector<float> source(ggml_nbytes(src)/sizeof(float));
        ggml_backend_tensor_get(src,source.data(),0,ggml_nbytes(src));
        for (int i=0;i<count;i++) {
            int r=indices[i];
            assert(0<=r && r<R);
            bank.cells[r]={start+i,!injecting};
            auto *row=rows.data()+r*H;
            ggml_fp16_t expected[H];
            ggml_fp32_to_fp16_row(source.data()+i*src->nb[1]/4,expected,H);
            assert(!memcmp(expected,row,sizeof(expected)));
        }
        ++writes;
        total_writes+=count;
    }

    void attention(ggml_tensor *t, bool ask) {
        int l=flash;
        assert(l<L && !injecting && !t->src[5]);
        assert(t->type==GGML_TYPE_F32 && ggml_is_contiguous(t) && t->ne[0]==128 && t->ne[1]==32 && t->ne[2]==count);
        auto &keys=kv[l][0], &values=kv[l][1];
        for(int b=0;b<2;b++){
            auto *x=t->src[1+b];
            assert(x->data==kv[l][b].data && x->type==GGML_TYPE_F16 && x->ne[1]==R && x->nb[1]==2*H);
        }
        auto *v=t->src[2];
        auto *m=t->src[3];
        assert(m->type==GGML_TYPE_F16 && ggml_is_contiguous(m) && m->ne[0]==R && m->ne[1]==count);
        for (auto *x:{t,t->src[0],t->src[1],v,m}) cuda(x);
        if (ask) {
            mask=read_tensor<ggml_fp16_t>(m);
            if (record) cout<<"layer="<<l<<" FA="<<cuda(t)<<" mask="<<cuda(m)<<" dtype=f16 n="<<mask.size()<<endl;
            if (l==0 && perturb>=0) {
                saved_row=values.row(perturb);
                assert(saved_row>=0);
                auto offset=saved_row*v->nb[1];
                ggml_backend_tensor_get(v,saved,offset,sizeof(saved));
                ggml_fp16_t replacement[H], check[H];
                std::fill_n(replacement,H,ggml_fp32_to_fp16(1024.0f));
                assert(memcmp(saved,replacement,sizeof(saved)));
                ggml_backend_tensor_set(v,replacement,offset,sizeof(saved));
                ggml_backend_tensor_get(v,check,offset,sizeof(saved));
                assert(!memcmp(replacement,check,sizeof(saved)));
            }
            if (l==0 && inclusive) {
                for(int j=0;j<count;j++) {
                    int r=keys.row(anchor+j-2048);
                    assert(r>=0 && ggml_fp16_to_fp32(mask[j*R+r])==-INFINITY);
                    mask[j*R+r]=ggml_fp32_to_fp16(0.0f);
                }
                ggml_backend_tensor_set(m,mask.data(),0,mask.size()*2);
            }
            return;
        }
        assert(mask==read_tensor<ggml_fp16_t>(m));
        if (record) raw_mask.write(reinterpret_cast<char *>(mask.data()),mask.size()*2);
        if (l==0){
            if (saved_row>=0) {
                ggml_backend_tensor_set(v,saved,saved_row*v->nb[1],sizeof(saved));
                saved_row=-1;
            }
            out.first=read_tensor<float>(t);
        }
        for(int j=0;j<count;j++){
            int q=anchor+j;
            int first=T,end=0,total=0,noise_count=0;
            vector<int> seen(T);
            for(int r=0;r<R;r++) {
                auto cell=keys.cells[r];
                int pos=cell.position;
                assert(values.cells[r].position==pos && values.cells[r].noise==cell.noise);
                float x=ggml_fp16_to_fp32(mask[j*R+r]);
                assert(x==0 || x==-INFINITY);
                if (x==0) {
                    assert(pos>=0 && pos<anchor+count && cell.noise==(pos>=anchor));
                    assert(++seen[pos]==1);
                    first=std::min(first,pos);
                    end=std::max(end,pos+1);
                    noise_count+=cell.noise;
                    total++;
                }
            }
            int r7=keys.row(q-2047), r8=keys.row(q-2048), r9=keys.row(q-2049);
            assert(r7>=0 && r8>=0 && r9>=0);
            if (record && l==0) {
                cout<<"q="<<q<<" physical(2047,2048,2049)="<<r7<<","<<r8<<","<<r9
                    <<" keep="<<seen[q-2047]<<seen[q-2048]<<seen[q-2049]
                    <<" range=["<<first<<","<<end<<") noise="<<noise_count<<endl;
            }
            assert(first==q-2047-int(inclusive) && end==anchor+count && total==end-first && noise_count==count);
            if (record) assert(summary.good());
            if (record) summary<<l<<" "<<j<<" "<<first<<" "<<end<<" "<<total<<"\n";
            total_cells+=R;
        }
        ++flash;
        ++total_flash;
    }

    bool observe(ggml_tensor *t, bool ask) {
        if (!enabled) return false;
        if (injecting && !strcmp(t->name,"inp_target_features")) {
            if (ask) return true;
            auto *source=t->src[0];
            assert(t->op==GGML_OP_GET_ROWS && !strcmp(source->name,"layer_inp_dev"));
            cuda(t);
            cuda(source);
            assert(source->type==GGML_TYPE_F32 && source->ne[0]==D && source->nb[1]==4*D);
            auto rows=read_tensor<int32_t>(t->src[1]);
            assert(int(rows.size())==count);
            for(int i=0;i<count;++i) assert(rows[i]==i);
            auto gathered=read_tensor<float>(t);
            assert(int(gathered.size())==D*count);
            vector<float> expected(D*count);
            ggml_backend_tensor_get(source,expected.data(),0,expected.size()*4);
            assert(!memcmp(gathered.data(),expected.data(),expected.size()*4));
            double norm=0;
            for(float x:gathered) norm+=double(x)*x;
            assert(std::isfinite(norm) && norm>0);
            features=t;
            gathers+=count;
            cout<<"gather="<<source->name<<" source="<<cuda(source)<<" destination="<<cuda(t)<<" start="<<start<<" rows="<<count<<" sumsq="<<norm<<endl;
        }
        if (injecting && t->op==GGML_OP_MUL_MAT && !strcmp(t->src[0]->name,"fc.weight")) {
            if (ask) return true;
            auto *x=t->src[1];
            assert(x->type==GGML_TYPE_F32 && ggml_is_contiguous(x) && ggml_nelements(x)==D*count);
            assert(x==features && gathers==fc+count);
            cuda(t);
            features=nullptr;
            fc+=count;
        }
        if (t->op==GGML_OP_W1A1_MUL_MAT) {
            if (ask) return true;
            ++binary_ops;
            ++total_binary;
        }
        bool ids=!strcmp(t->name,"inp_noise_embd"), norm=!strcmp(t->name,"result_norm");
        if (t->op==GGML_OP_FLASH_ATTN_EXT) attention(t,ask);
        if (ask) return (!injecting && t->type==GGML_TYPE_F16 && t->ne[0]==R) || ids || norm || t->op==GGML_OP_SET_ROWS || t->op==GGML_OP_ROPE || t->op==GGML_OP_FLASH_ATTN_EXT;
        if (t->op==GGML_OP_SET_ROWS) store(t);
        if (t->op==GGML_OP_ROPE || ids) {
            auto *x=t->src[1];
            assert(x->type==GGML_TYPE_I32 && ggml_nelements(x)==count);
            auto positions=read_tensor<int32_t>(x);
            for(int i=0;i<count;i++) {
                int expected=ids ? (i ? 201818 : token) : start+i;
                assert(positions[i]==expected);
            }
            if (ids) ++noise;
            else ++rotations;
        }
        if (norm) {
            assert(t->type==GGML_TYPE_F32 && ggml_is_contiguous(t) && ggml_nelements(t)==6656*count);
            out.hidden=read_tensor<float>(t);
        }
        return true;
    }
};
