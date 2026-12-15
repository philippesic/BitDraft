    if (dst->op_params[GGML_MAX_OP_PARAMS/4 - 1] == 0x42564431 && neq1 > 1 && neq1 <= 4 &&
            neq3 == 1 && nek1 >= 512 && kv_is_f32_or_f16 && k->type == v->type && q->type == GGML_TYPE_F32 &&
            dst->src[3] && dst->src[3]->ne[1] >= neq1) {
        if (ith == 0 && getenv("BITDRAFT_CPU_TRACE")) {
            fprintf(stderr, "bdsplit %lld %lld\n", (long long)neq1, (long long)nek1);
        }
        for (int64_t t = 0; t < neq1; ++t) {
            ggml_tensor out = *dst, query = *q, mask = *dst->src[3];
            query.ne[1] = mask.ne[1] = out.ne[2] = 1;
            query.data = (char *)q->data + t*q->nb[1];
            mask.data = (char *)mask.data + t*mask.nb[1];
            out.data = (char *)dst->data + t*dst->nb[2];
            ggml_tensor keys = *k, values = *v;
            if (mask.type == GGML_TYPE_F16 && mask.ne[0] >= nek1 && mask.ne[2] == 1 &&
                    mask.ne[3] == 1 && mask.nb[0] == sizeof(ggml_fp16_t) && nek1 % 256 == 0) {
                const auto * scores = (const ggml_fp16_t *)mask.data;
                int64_t used = nek1;
                while (used > 256 && ggml_fp16_to_fp32(scores[used-1]) == -INFINITY) {
                    --used;
                }
                const int64_t padded = ((used+255)/256)*256;
                if (padded != nek1) {
                    if (ith == 0 && getenv("BITDRAFT_CPU_TRACE")) {
                        fprintf(stderr, "bdtrim %lld %lld\n", (long long)nek1, (long long)padded);
                    }
                    keys.ne[1] = values.ne[1] = padded;
                    mask.ne[0] = padded;
                    out.src[1] = &keys;
                    out.src[2] = &values;
                }
            }
            out.src[0] = &query;
            out.src[3] = &mask;
            ggml_compute_forward_flash_attn_ext_f16(params, &out);
            ggml_barrier(params->threadpool);
        }
        return;
    }
