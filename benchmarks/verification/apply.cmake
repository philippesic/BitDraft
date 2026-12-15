cmake_minimum_required(VERSION 3.20)

function(check_file path hash)
    file(SHA256 "${path}" actual)
    if(NOT actual STREQUAL hash)
        message(FATAL_ERROR "Unexpected source at ${path}")
    endif()
endfunction()

set(context "${RUNTIME}/src/llama-context.cpp")
set(ops "${RUNTIME}/ggml/src/ggml-cpu/ops.cpp")
set(cpu "${RUNTIME}/ggml/src/ggml-cpu/ggml-cpu.c")
set(metal "${RUNTIME}/ggml/src/ggml-metal/ggml-metal-ops.cpp")
file(SHA256 "${context}" context_hash)
if(NOT context_hash STREQUAL "78340602bd1cbddcf8d950847df6062345f03fa6e28d9f62704924c89bc09ddd")
    check_file("${context}" 7524286e716736bf2ec0f2172a0d9d42d1ed9bae249443af4424a531c037326b)
endif()
if(NOT CPU AND NOT METAL)
    message(FATAL_ERROR "Specify -DCPU=ON or -DMETAL=ON after applying the backend installer")
endif()
if(CPU)
    check_file("${cpu}" 0f26f88620e7dc69619263a06e899e2b2b75bc84c47e14d868c07374947ac587)
    check_file("${ops}" 69d1b0b6a8514d8c3070a2dd7576b02ec0691d5bc4bf14a382d45c37c131613d)
    file(READ "${CMAKE_CURRENT_LIST_DIR}/attention.hpp" attention)
endif()
if(METAL)
    check_file("${metal}" 2d9438972bfc71a536a20e27c4fb7bdaa7c81e6b2e53d1f56105aeb006f4ea0d)
endif()

file(READ "${context}" source)
set(tag [=[
        if (getenv("BITDRAFT_VERIFY_MV") && ubatch.n_tokens >= 2 && ubatch.n_tokens <= 4 &&
                gparams.n_outputs == ubatch.n_tokens && model.hparams.n_layer() == 32) {
            for (int j = 0; j < ggml_graph_n_nodes(gf); ++j) {
                auto * node = ggml_graph_node(gf, j);
                if (node->op == GGML_OP_MUL_MAT) {
                    node->op_params[GGML_MAX_OP_PARAMS/4 - 1] = 0x42564431;
                }
            }
        }

]=])
if(CPU)
    string(REPLACE "node->op == GGML_OP_MUL_MAT" "node->op == GGML_OP_MUL_MAT || node->op == GGML_OP_FLASH_ATTN_EXT" tag "${tag}")
endif()
set(anchor "        if (!ggml_backend_sched_alloc_graph(sched.get(), gf)) {\n            LLAMA_LOG_ERROR(\"%s: failed to allocate graph")
string(REPLACE "${anchor}" "${tag}${anchor}" source "${source}")
file(WRITE "${context}" "${source}")

if(METAL)
    file(READ "${metal}" source)
    string(REPLACE "if (stable && x->ne[1] >= 2" "if ((stable || op->op_params[GGML_MAX_OP_PARAMS/4 - 1] == 0x42564431) && x->ne[1] >= 2" source "${source}")
    file(WRITE "${metal}" "${source}")
endif()

if(CPU)
    file(READ "${cpu}" source)
    set(dispatch [=[
    const bool verify = dst->op_params[GGML_MAX_OP_PARAMS/4 - 1] == 0x42564431;
    if (verify && params->ith == 0 && getenv("BITDRAFT_CPU_TRACE")) {
        fprintf(stderr, "bdverify %lld %lld\n", (long long)src0->ne[0], (long long)src1->ne[1]);
    }
    if (!verify && ggml_compute_forward_mul_mat_tiled(params, dst)) {]=])
    string(REPLACE "    if (ggml_compute_forward_mul_mat_tiled(params, dst)) {" "${dispatch}" source "${source}")
    string(REPLACE "if (!params->use_ref && src1_cont)" "if (!verify && !params->use_ref && src1_cont)" source "${source}")
    string(REPLACE "if (!params->use_ref && src1->type != vec_dot_type)" "if (!verify && !params->use_ref && src1->type != vec_dot_type)" source "${source}")
    string(REPLACE "int64_t num_rows_per_vec_dot = vec_dot_num_rows;" "int64_t num_rows_per_vec_dot = verify ? 1 : vec_dot_num_rows;" source "${source}")
    file(WRITE "${cpu}" "${source}")
    file(READ "${ops}" source)
    set(anchor "    const bool use_split_kv_path = ")
    string(REPLACE "${anchor}" "${attention}\n${anchor}" source "${source}")
    file(WRITE "${ops}" "${source}")
endif()
