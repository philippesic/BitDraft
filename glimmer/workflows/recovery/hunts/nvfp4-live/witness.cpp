#include "ggml-backend.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <execinfo.h>

static void observe(ggml_tensor * w, ggml_tensor * v, ggml_tensor * scale) {
    if (!w->buffer) return;
    void * callers[16];
    int n = backtrace(callers, 16);
    const char * role = "other";
    for (int i=0; i<n; ++i) {
        Dl_info info{};
        if (!dladdr(callers[i], &info) || !info.dli_sname) continue;
        if (strstr(info.dli_sname, "llama_model_dflash")) { role = "draft"; break; }
        if (strstr(info.dli_sname, "llama_model_muse_glimmer")) { role = "target"; break; }
    }
    std::fprintf(stderr, "live_graph %s %s %s %s w=%p scale=%p width=%ld\n", role,
                 w->name, ggml_type_name(w->type), ggml_backend_buffer_name(w->buffer),
                 w->data, scale ? scale->data : nullptr, long(v->ne[1]));
}

extern "C" ggml_tensor * ggml_mul_mat_ext(ggml_context *ctx, ggml_tensor *a, ggml_tensor *b,
                                         ggml_tensor *sa, ggml_tensor *sb) {
    static auto orig = reinterpret_cast<decltype(&ggml_mul_mat_ext)>(dlsym(RTLD_NEXT, "ggml_mul_mat_ext"));
    if (!strcmp(a->name,"output.weight") || !strcmp(a->name,"fc.weight")) observe(a,b,sa);
    return orig(ctx,a,b,sa,sb);
}

extern "C" ggml_tensor * ggml_get_rows(ggml_context *ctx, ggml_tensor *a, ggml_tensor *b) {
    static auto orig = reinterpret_cast<decltype(&ggml_get_rows)>(dlsym(RTLD_NEXT, "ggml_get_rows"));
    if (!strcmp(a->name,"token_embd.weight") || !strncmp(a->name,"selector_",9)) observe(a,b,nullptr);
    return orig(ctx,a,b);
}
#include "kernels.inc"
