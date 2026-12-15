cmake_minimum_required(VERSION 3.20)
set(cpu "${RUNTIME}/ggml/src/ggml-cpu/ggml-cpu")
file(SHA256 "${cpu}.c" c)
file(SHA256 "${cpu}.cpp" cpp)
if(NOT c STREQUAL "cb533987eab45aaad9bcb5eba4977ce222fe6856b875b80e1da9e39b654eaac3" OR
   NOT cpp STREQUAL "fea6b19f18765af3c4fde321ef0df24b3ea37fe55dffac0cd3c798b46bf2ca22")
    message(FATAL_ERROR "Expected unmodified BitDraft v10 CPU sources")
endif()
file(READ "${cpu}.c" source)
file(READ "${cpu}.cpp" admission)
file(READ "${CMAKE_CURRENT_LIST_DIR}/projection.h" kernel)
string(FIND "${source}" "static void ggml_compute_forward_w1ax_pack(" begin)
string(FIND "${source}" "static void ggml_compute_forward(struct ggml_compute_params" end)
string(SUBSTRING "${source}" 0 ${begin} prefix)
string(SUBSTRING "${source}" ${end} -1 suffix)
string(FIND "${admission}" "        case GGML_OP_W1A1_MUL_MAT:" begin)
string(FIND "${admission}" "        case GGML_OP_MUL_MAT:\n            if (ggml_get_op_params_i32(op, 1)" end)
if(begin LESS 0 OR end LESS begin)
    message(FATAL_ERROR "Missing CPU dispatch")
endif()
string(SUBSTRING "${admission}" 0 ${begin} before)
string(SUBSTRING "${admission}" ${end} -1 after)
set(dispatch [=[
        case GGML_OP_W1A1_MUL_MAT: {
            if (!getenv("BITDRAFT_CPU") || !ggml_w1ax_is_supported(op)) return false;
            const bool pack = op->op == GGML_OP_W1AX_PACK;
            const int bits = ggml_get_op_params_i32(op, pack ? 0 : 2);
            if (pack && ggml_get_op_params_i32(op, 1) != 2) return false;
            if (!pack && op->src[4] && !ggml_is_contiguous(op->src[4])) return false;
            return bits == 4 || bits == 8;
        }
]=])
file(WRITE "${cpu}.c" "${prefix}${kernel}\n${suffix}")
file(WRITE "${cpu}.cpp" "${before}${dispatch}${after}")
