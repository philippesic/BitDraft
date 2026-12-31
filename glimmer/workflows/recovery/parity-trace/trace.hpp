
static bool capture(ggml_tensor * t, bool ask, void *) {
    if (ask) return true;
    static std::ofstream log("nodes.tsv");
    static int id = 0;
    log << id << '\t' << t->name << '\t' << ggml_op_name(t->op) << '\t' << ggml_type_name(t->type);
    for (auto v : t->ne) log << '\t' << v;
    for (auto s : t->src) {
        if (!s) break;
        log << '\t' << s->name;
    }
    log << std::endl;
    if (ggml_nelements(t) <= 4000000 && ggml_blck_size(t->type) == 1) {
        std::ofstream out(std::to_string(id) + ".bin", std::ios::binary);
        const char * data = static_cast<const char *>(t->data);
        const size_t width = ggml_type_size(t->type);
        for (int64_t l = 0; l < t->ne[3]; ++l)
            for (int64_t k = 0; k < t->ne[2]; ++k)
                for (int64_t j = 0; j < t->ne[1]; ++j) {
                    const char * p = data + l*t->nb[3] + k*t->nb[2] + j*t->nb[1];
                    if (t->nb[0] == width) out.write(p, width*t->ne[0]);
                    else for (int64_t i = 0; i < t->ne[0]; ++i) out.write(p + i*t->nb[0], width);
                }
        if (!out) std::abort();
    }
    ++id;
    return true;
}
