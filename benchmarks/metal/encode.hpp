static int ggml_metal_op_bitdraft(ggml_metal_op_t ctx, ggml_tensor * op) {
    const bool pack = op->op == GGML_OP_W1AX_PACK;
    const ggml_tensor * x = op->src[pack ? 0 : 2];
    const uint32_t bits = ggml_get_op_params_i32(op, pack ? 0 : 2);
    struct {
        uint32_t k, n, m, bits;
        float inv, beta;
        uint32_t has_gain, has_mid;
    } p = {uint32_t(x->ne[0]), uint32_t(x->ne[1]), uint32_t(op->ne[0]), bits,
           0, 0, op->src[1] != nullptr, op->src[4] != nullptr};

    auto enc = ctx->enc;
    auto bind = [&](const char * name) {
        auto pipeline = ggml_metal_library_get_pipeline(ctx->lib, name);
        if (!pipeline.pipeline) {
            pipeline = ggml_metal_library_compile_pipeline(ctx->lib, name, name, nullptr);
        }
        GGML_ASSERT(pipeline.pipeline);
        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes(enc, &p, sizeof(p), 0);
    };
    auto buffer = [&](int slot, const ggml_tensor * t) {
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(t), slot);
    };
    static const bool direct = getenv("BITDRAFT_METAL_DIRECT") != nullptr;
    static const bool trace = getenv("BITDRAFT_METAL_TRACE") != nullptr;
    if (trace) {
        fprintf(stderr, "bitdraft-metal %s k=%u n=%u bits=%u\n",
                      pack ? "pack" : direct ? "direct" : "planes", p.k, p.n, bits);
    }
    if (pack) {
        float clip = ggml_get_op_params_f32(op, 2);
        float limit = float((1u << (bits-1)) - 1);
        p.inv = limit/clip;
        p.beta = clip/limit;
        GGML_ASSERT(std::isfinite(p.inv) && p.inv > 0);
        bind("kernel_bitdraft_pack");
        buffer(1, x);
        buffer(2, p.has_gain ? op->src[1] : x);
        buffer(3, op);
        ggml_metal_encoder_dispatch_threadgroups(enc, p.n, 1, 1, 256, 1, 1);
        return 1;
    }
    auto tmp = ggml_metal_get_buffer_id(op);
    tmp.offs += ggml_nbytes(op);
    if (!direct) {
        bind("kernel_bitdraft_planes");
        buffer(1, op->src[3]);
        ggml_metal_encoder_set_buffer(enc, tmp, 2);
        ggml_metal_encoder_dispatch_threadgroups(enc, (p.n*p.k+127)/128, 1, 1, 128, 1, 1);
        ggml_metal_op_concurrency_reset(ctx);
    }
    bind(direct ? "kernel_bitdraft_direct" : bits == 4 ? "kernel_bitdraft_a4" : "kernel_bitdraft_a8");
    buffer(1, op->src[0]);
    buffer(2, op->src[1]);
    buffer(3, p.has_mid ? op->src[4] : op->src[1]);
    buffer(4, op->src[3]);
    ggml_metal_encoder_set_buffer(enc, tmp, 5);
    buffer(6, op);
    ggml_metal_encoder_dispatch_threadgroups(enc, (p.m+3)/4, (p.n+3)/4, 1, 128, 1, 1);
    return 1;
}
