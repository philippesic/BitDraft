from pathlib import Path
p=Path('src/ggml/src/ggml-cuda/mm.cu')
s=p.read_text().replace('            const int tile = use_q ? dc_mmvq_tile(src0, ne11, cc) : 1;', '''            static const bool split_tail = [] {
                const char * v = std::getenv("GGML_CUDA_DC_TAIL");
                return v && std::atoi(v) == 1;
            }();
            int64_t width = ne11;
            if (use_q && split_tail && width > 4 && width <= 32 &&
                    dc_mmvq_tile(src0, width, cc) == 1 && dc_mmvq_tile(src0, 4, cc) == 4) {
                const int64_t prefix = width - width % 4;
                columns.ne[1] = outputs.ne[1] = 4;
                columns.ne[2] = outputs.ne[2] = prefix / 4;
                columns.nb[2] = 4 * columns.nb[1];
                outputs.nb[2] = 4 * outputs.nb[1];
                columns.nb[3] = prefix * columns.nb[1];
                outputs.nb[3] = prefix * outputs.nb[1];
                ggml_cuda_mul_mat_vec_q(ctx, src0, &columns, nullptr, &outputs);
                columns.data = (char *) src1->data + prefix * columns.nb[1];
                outputs.data = (char *) dst->data + prefix * outputs.nb[1];
                width -= prefix;
                columns.nb[3] = width * columns.nb[1];
                outputs.nb[3] = width * outputs.nb[1];
                BITDRAFT_DC_ONCE("tile_tail", ne11);
            }
            const int tile = use_q ? dc_mmvq_tile(src0, width, cc) : 1;''').replace('outputs.ne[2] = ne11 / tile;', 'outputs.ne[2] = width / tile;')
p.write_text(s)
