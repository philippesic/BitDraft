cmake_minimum_required(VERSION 3.20)

if(NOT DEFINED RUNTIME)
    message(FATAL_ERROR "Pass -DRUNTIME=/path/to/bitdraft-runtime-v10")
endif()
set(root "${RUNTIME}/ggml/src")
set(metal "${root}/ggml-metal")

function(require_source path expected)
    file(SHA256 "${path}" digest)
    if(NOT digest STREQUAL expected)
        message(FATAL_ERROR "Expected unmodified BitDraft v10 source at ${path}")
    endif()
endfunction()

require_source("${root}/ggml-backend.cpp" 7ea26359e7eda6957227d6e4c2a24a96aed622cbbca300b066580f7f3d95df5e)
require_source("${metal}/ggml-metal-device.m" 98e097f757ef77efd28caa7e9f70eed98dd9dd8fbd61a2aa1cdad65a57cf865b)
require_source("${metal}/ggml-metal-ops.cpp" 74da1b352b8ce195cd6c0703db20e888a056321dd60524b29728085bf68684cd)
require_source("${metal}/ggml-metal.cpp" 93aebaa53a09d81bd204d5c6b98759dc55c71947a3b62e77d1788674cc33387e)
require_source("${metal}/kernels/misc.metal" f05161ddbadc99797cf26d0c1cf19b13beb17c2fc9d6b1c85b0cdb9835bde2f4)

file(READ "${CMAKE_CURRENT_LIST_DIR}/encode.hpp" encoder)
file(READ "${CMAKE_CURRENT_LIST_DIR}/bitdraft.metal" kernels)

function(insert_before path anchor block)
    file(READ "${path}" source)
    string(FIND "${source}" "${anchor}" offset)
    string(FIND "${source}" "${anchor}" last REVERSE)
    if(offset LESS 0 OR NOT offset EQUAL last)
        message(FATAL_ERROR "Ambiguous insertion point in ${path}")
    endif()
    string(REPLACE "${anchor}" "${block}${anchor}" result "${source}")
    file(WRITE "${path}" "${result}")
endfunction()

set(anchor "        case GGML_OP_ARGMAX:")
insert_before("${root}/ggml-backend.cpp" "${anchor}" [=[
        case GGML_OP_W1A1_MUL_MAT:
]=])
insert_before("${metal}/ggml-metal.cpp" "${anchor}" [=[
        case GGML_OP_W1A1_MUL_MAT:
            res += ggml_nbytes(tensor->src[3]);
            break;
]=])
insert_before("${metal}/ggml-metal-device.m" "${anchor}" [=[
        case GGML_OP_W1AX_PACK:
        case GGML_OP_W1A1_MUL_MAT: {
            if (!has_simdgroup_reduction || !ggml_w1ax_is_supported(op)) return false;
            const bool pack = op->op == GGML_OP_W1AX_PACK;
            const int bits = ggml_get_op_params_i32(op, pack ? 0 : 2);
            const int64_t k = op->src[pack ? 0 : 2]->ne[0];
            if (k != 2560 && k != 9216) return false;
            if (pack && ggml_get_op_params_i32(op, 1) != 2) return false;
            if (!pack && op->src[4] && !ggml_is_contiguous(op->src[4])) return false;
            return bits == 4 || bits == 8;
        }
]=])
insert_before("${metal}/ggml-metal-ops.cpp" "static int ggml_metal_op_encode_impl(" "${encoder}\n")
insert_before("${metal}/ggml-metal-ops.cpp" "${anchor}" [=[
        case GGML_OP_W1AX_PACK:
        case GGML_OP_W1A1_MUL_MAT:
            n_fuse = ggml_metal_op_bitdraft(ctx, node);
            break;
]=])
file(APPEND "${metal}/kernels/misc.metal" "${kernels}")
insert_before("${metal}/ggml-metal-ops.cpp" "    if (props_dev->has_simdgroup_mm && ggml_metal_op_mul_mat_use_mma(op))" [=[
    static const bool stable = getenv("BITDRAFT_METAL_STABLE") != nullptr;
    const auto * w = op->src[0];
    const auto * x = op->src[1];
    if (stable && x->ne[1] >= 2 && x->ne[1] <= 4 && ggml_is_matrix(w) && ggml_is_matrix(x) &&
        x->type == GGML_TYPE_F32 && ggml_is_contiguous(w) && ggml_is_contiguous(x) &&
        (w->type == GGML_TYPE_Q4_K || w->type == GGML_TYPE_Q5_K || w->type == GGML_TYPE_Q6_K ||
         w->type == GGML_TYPE_F16 || w->type == GGML_TYPE_F32 || w->type == GGML_TYPE_Q8_0)) {
        static const bool traced = getenv("BITDRAFT_METAL_TRACE") != nullptr;
        if (traced) fprintf(stderr, "bitdraft-metal stable k=%lld n=%lld\n", (long long) x->ne[0], (long long) x->ne[1]);
        return ggml_metal_op_mul_mat_mv(ctx, idx);
    }

]=])
