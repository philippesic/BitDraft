from pathlib import Path
folder=Path('src/ggml/src/ggml-cuda')
for name in ['ggml-cuda.cu','fusion.cu']:
    p=folder/name
    s=(Path('../../../qwen4/runtime-dc')/p).read_text()
    if name=='ggml-cuda.cu':
        s=s.replace('int nodes_to_skip = ggml_cuda_fusion_disabled(cuda_ctx->device) ? 0 : ggml_cuda_try_fuse(cuda_ctx, cgraph, i);','''static const bool dc_safe = [] {
                    const char * v = std::getenv("GGML_CUDA_DC_SAFE");
                    return v && std::atoi(v) == 1 && ggml_cuda_decode_consistent_limit() > 0;
                }();
                int nodes_to_skip = (!ggml_cuda_fusion_disabled(cuda_ctx->device) || dc_safe) ? ggml_cuda_try_fuse(cuda_ctx, cgraph, i) : 0;''')
    else:
        i=s.index('\n',s.index('int ggml_cuda_try_fuse('))
        s=s[:i]+'''
    if (ggml_cuda_decode_consistent_limit() > 0) {
        auto * op = cgraph->nodes[i];
        if (ggml_cuda_fusion_env_disabled()) return 0;
        if (op->op == GGML_OP_RMS_NORM && ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL }, {})) {
            ggml_cuda_op_rms_norm_fused(*cuda_ctx, op, cgraph->nodes[i+1]);
            BITDRAFT_DC_ONCE("safe_norm", op->ne[1]);
            return 1;
        }
        if (op->op == GGML_OP_ROPE && ggml_cuda_can_fuse(cgraph, i, { GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS }, {})) {
            ggml_cuda_op_rope_fused(*cuda_ctx, op, cgraph->nodes[i+2]);
            BITDRAFT_DC_ONCE("safe_rope", op->ne[2]);
            return 2;
        }
        return 0;
    }
'''+s[i:]
    p.write_text(s)
