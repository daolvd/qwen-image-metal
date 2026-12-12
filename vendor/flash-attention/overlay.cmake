# Extend the pinned backend in the build tree. Keep both submodules clean.
set(overlay_dir "${CMAKE_CURRENT_LIST_DIR}")
set(ggml_src "${CMAKE_CURRENT_SOURCE_DIR}/stable-diffusion.cpp/ggml")
set(ggml_overlay "${CMAKE_CURRENT_BINARY_DIR}/ggml-source")
set(metal_path "src/ggml-metal")
set(metal_src "${ggml_src}/${metal_path}")
set(metal_overlay "${ggml_overlay}/${metal_path}")

find_program(RSYNC_EXECUTABLE rsync REQUIRED)
execute_process(
    COMMAND "${RSYNC_EXECUTABLE}" -a --delete
            --exclude=/.git
            --exclude=/${metal_path}/ggml-metal-ops.cpp
            --exclude=/${metal_path}/ggml-metal-device.m
            --exclude=/${metal_path}/kernels/fa_f16.metal
            --exclude=/${metal_path}/qwen-flash-params.h
            --exclude=/${metal_path}/qwen-flash-support.h
            --exclude=/${metal_path}/qwen-flash-dispatch.inc
            "${ggml_src}/" "${ggml_overlay}/"
    COMMAND_ERROR_IS_FATAL ANY
)

function(qwen_overlay_source relative_path)
    set(input "${metal_src}/${relative_path}")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${input}")
    file(READ "${input}" source)
    # Each pair inserts its second argument immediately before the first.
    # Fail on upstream drift instead of silently omitting the hook.
    set(index 1)
    while(index LESS ARGC)
        set(anchor "${ARGV${index}}")
        math(EXPR index "${index} + 1")
        set(hook "${ARGV${index}}")
        math(EXPR index "${index} + 1")
        string(FIND "${source}" "${anchor}" pos)
        if(pos LESS 0)
            message(FATAL_ERROR "Qwen Metal attention hook changed in ${input}: ${anchor}")
        endif()
        string(REPLACE "${anchor}" "${hook}${anchor}" source "${source}")
    endwhile()
    file(CONFIGURE OUTPUT "${metal_overlay}/${relative_path}" CONTENT "${source}" @ONLY)
endfunction()

configure_file("${overlay_dir}/params.h" "${metal_overlay}/qwen-flash-params.h" COPYONLY)
configure_file("${overlay_dir}/support.h" "${metal_overlay}/qwen-flash-support.h" COPYONLY)
configure_file("${overlay_dir}/dispatch.inc" "${metal_overlay}/qwen-flash-dispatch.inc" COPYONLY)

qwen_overlay_source("ggml-metal-ops.cpp"
    [=[// threadgroups needed to fill the GPU]=]
    [=[#include "qwen-flash-support.h"
#include <atomic>

]=]
    [=[int ggml_metal_op_flash_attn_ext(ggml_metal_op_t ctx, int idx) {]=]
    [=[#include "qwen-flash-dispatch.inc"

]=]
    [=[    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne2, op->src[2], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb2, op->src[2], nb);
    GGML_TENSOR_LOCALS( int32_t, ne3, op->src[3], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb3, op->src[3], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS( int32_t, nb,  op,         nb);

    GGML_ASSERT(ne00 % 4 == 0);]=]
    [=[    if (qwen_flash_dispatch(ctx->dev, lib, enc, op)) {
        return 1;
    }

]=]
)

qwen_overlay_source("ggml-metal-device.m"
    [=[#include <stdatomic.h>]=]
    [=[#include "qwen-flash-support.h"

]=]
    [=[            // K/V row lists (ggml_flash_attn_ext_rows): one list of cache rows per q slice]=]
    [=[            if (op->src[0]->ne[0] == 1152) {
                const char * fn = qwen_flash_kernel_for(op);
                return fn && has_simdgroup_mm &&
                    dev->props.max_theadgroup_memory_size >= QWEN_FLASH_MAX_SMEM &&
                    ggml_metal_library_compile_pipeline(dev->library, fn, fn, nil).pipeline;
            }
]=]
)

set(shader "${metal_src}/kernels/fa_f16.metal")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
    "${shader}" "${overlay_dir}/params.h" "${overlay_dir}/attention.metal")
file(READ "${shader}" upstream_shader)
file(READ "${overlay_dir}/params.h" shader_params)
file(READ "${overlay_dir}/attention.metal" qwen_shader)
file(CONFIGURE OUTPUT "${metal_overlay}/kernels/fa_f16.metal"
    CONTENT "${upstream_shader}\n${shader_params}\n${qwen_shader}" @ONLY)

set(SD_GGML_SOURCE_DIR "${ggml_overlay}" CACHE PATH "ggml source tree with Qwen Metal hooks" FORCE)
