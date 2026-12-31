#include "ggml-backend.h"
#include <fstream>
#include <vector>
#include <string>
#include <cstdlib>
#include <cstring>
static bool capture(ggml_tensor * t,bool ask,void *){
    bool pack=t->op==GGML_OP_W1AX_PACK;
    bool keep=pack;
    for(auto prefix:{"noise_norm-","Qcur-","attn_conv_out-","ffn_inp-","ffn_conv_in-","ffn_out-","l_out-","attn_post_norm-","kqv-","flash_attn-"})
        if(strncmp(t->name,prefix,strlen(prefix))==0 && t->type==GGML_TYPE_F32)keep=true;
    if(ask)return keep;
    static int num=0;
    std::string id=pack?"pack"+std::to_string(num++):t->name;
    size_t len=pack?t->src[0]->ne[0]*t->src[0]->ne[1]:ggml_nbytes(t);
    std::vector<char> buf(len);
    ggml_backend_tensor_get(t,buf.data(),0,len);
    std::ofstream(std::string(getenv("SAVE"))+"/"+id,std::ios::binary).write(buf.data(),len);
    if(pack && getenv("REPLACE")){
        buf.resize(ggml_nbytes(t));
        if(!std::ifstream("off/"+id+".all",std::ios::binary).read(buf.data(),buf.size()))abort();
        ggml_backend_tensor_set(t,buf.data(),0,buf.size());
    }else if(pack){
        buf.resize(ggml_nbytes(t));
        ggml_backend_tensor_get(t,buf.data(),0,buf.size());
        std::ofstream(std::string(getenv("SAVE"))+"/"+id+".all",std::ios::binary).write(buf.data(),buf.size());
    }
    return true;
}
