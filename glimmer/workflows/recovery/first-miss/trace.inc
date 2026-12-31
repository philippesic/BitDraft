            GGML_ASSERT(!sample && result.size() == 3 && selector_top_k == 16 && n_seq == 1 && beg == 0);
            const bool dense = std::getenv("FM_DENSE") != nullptr;
            static FILE * fp = std::fopen(std::getenv("FM_FILE"), "wbx");
            GGML_ASSERT(fp);
            int32_t data[5 + 3*33] = {int32_t(dp.pos0), dp.id_last, dp.n_max, int32_t(dense), n_embd_dec};
            uint64_t hash = 14695981039346656037ull;
            int prev[16], order[16], chosen=0;
            float selected_scores[48];
            for (int j=0; j<16; ++j) prev[j]=j;
            for (int i=1; i<=3; ++i) {
                const float * row = lattice + size_t(i)*n_embd_dec;
                int32_t * block = data + 5 + 33*(i-1);
                block[0] = result[i-1];
                for (int j=0; j<16; ++j) order[j]=j;
                std::sort(order,order+16,[&](int a,int b){return row[a]<row[b];});
                std::memcpy(selected_scores+16*(i-1),row+16*(chosen+1),16*sizeof(float));
                for (int j=0; j<272; j++) {
                    const int at = j<16 ? order[j] : 16+prev[(j-16)/16]*16+order[j%16];
                    GGML_ASSERT(std::isfinite(row[j]));
                    uint32_t bits;
                    std::memcpy(&bits, row+at, 4);
                    hash = (hash ^ bits) * 1099511628211ull;
                }
                for (int j=0; j<16; j++) {
                    GGML_ASSERT(row[j] >= 0 && row[j] < 202048 && int(row[j]) == row[j]);
                    block[1+j] = int32_t(row[j]);
                    const float * scores = row + 16*(j+1);
                    block[17+j] = std::max_element(scores, scores+16) - scores;
                }
                std::copy(order,order+16,prev);
                chosen=block[17+chosen];
            }
            static FILE * fs = std::fopen(std::getenv("FM_SCORES"), "wbx");
            GGML_ASSERT(fs && fwrite(selected_scores,sizeof(selected_scores),1,fs)==1 && fflush(fs)==0);
            GGML_ASSERT(fwrite(data,sizeof(data),1,fp)==1 && fwrite(&hash,sizeof(hash),1,fp)==1 && fflush(fp)==0);
            if (dense) result.clear();
