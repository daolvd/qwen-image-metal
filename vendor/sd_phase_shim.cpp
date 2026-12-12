#include <cstdlib>
#include "sd_phase_shim.h"

#include <Accelerate/Accelerate.h>
#include <mach/mach.h>
#include <malloc/malloc.h>
#include <cstddef>
#include <cstring>
#include <new>
#include "ggml.h"

int qwen_read_memory(qwen_memory* out) {
    task_vm_info_data_t vm{};
    mach_msg_type_number_t vm_count = TASK_VM_INFO_COUNT;
    const auto vm_status = task_info(mach_task_self(), TASK_VM_INFO,
        reinterpret_cast<task_info_t>(&vm), &vm_count);
    if (vm_status != KERN_SUCCESS) return vm_status;

    mach_task_basic_info_data_t basic{};
    mach_msg_type_number_t basic_count = MACH_TASK_BASIC_INFO_COUNT;
    const auto basic_status = task_info(mach_task_self(), MACH_TASK_BASIC_INFO,
        reinterpret_cast<task_info_t>(&basic), &basic_count);
    if (basic_status != KERN_SUCCESS) return basic_status;

    const bool has_peak = vm_count * sizeof(natural_t) >=
        offsetof(task_vm_info_data_t, ledger_phys_footprint_peak) + sizeof(vm.ledger_phys_footprint_peak);
    *out = {vm.phys_footprint, basic.resident_size,
            has_peak && vm.ledger_phys_footprint_peak > 0 ? static_cast<uint64_t>(vm.ledger_phys_footprint_peak) : 0, vm.resident_size_peak};
    return KERN_SUCCESS;
}

void qwen_release_heap() { malloc_zone_pressure_relief(nullptr, 0); }

namespace {
struct Phase {
    sd_dgl_ctx_t* ctx = sd_dgl_ctx_create_once();
    ~Phase() { if (ctx) sd_dgl_ctx_free(ctx); }
    bool configure() const {
        const char* max_vram = std::getenv("QWEN_MAX_VRAM");
        const char* auto_fit = std::getenv("QWEN_AUTO_FIT");
        return ctx && sd_dgl_ctx_set(ctx, "enable_mmap", "on") &&
                      sd_dgl_ctx_set(ctx, "batched_cfg", "off") &&
                      sd_dgl_ctx_set(ctx, "auto_fit", auto_fit ? auto_fit : "off") &&
                      (!max_vram || sd_dgl_ctx_set(ctx, "max_vram", max_vram));
    }
};

template<class T> T* open() {
    auto* handle = new (std::nothrow) T;
    if (handle && !handle->configure()) {
        delete handle;
        return nullptr;
    }
    return handle;
}
}

struct qwen_encode_ctx : Phase {};
struct qwen_dit_ctx : Phase {};
struct qwen_vae_ctx : Phase {};

qwen_encode_ctx* qwen_open_encode() { return open<qwen_encode_ctx>(); }
qwen_dit_ctx* qwen_open_dit() { return open<qwen_dit_ctx>(); }
qwen_vae_ctx* qwen_open_vae() { return open<qwen_vae_ctx>(); }
void qwen_free_encode_ctx(qwen_encode_ctx* ctx) { delete ctx; }
void qwen_free_dit_ctx(qwen_dit_ctx* ctx) { delete ctx; }
void qwen_free_vae_ctx(qwen_vae_ctx* ctx) { delete ctx; }
sd_dgl_ctx_t* qwen_encode_dgl(qwen_encode_ctx* ctx) { return ctx->ctx; }
sd_dgl_ctx_t* qwen_dit_dgl(qwen_dit_ctx* ctx) { return ctx->ctx; }
sd_dgl_ctx_t* qwen_vae_dgl(qwen_vae_ctx* ctx) { return ctx->ctx; }

size_t qwen_row_size(uint32_t type, int64_t columns) {
    if (type >= GGML_TYPE_COUNT || columns <= 0) return 0;
    const auto dtype = static_cast<ggml_type>(type);
    const auto* traits = ggml_get_type_traits(dtype);
    if (!traits->blck_size || !traits->type_size || columns % traits->blck_size != 0) return 0;
    const auto blocks = static_cast<size_t>(columns / traits->blck_size);
    return blocks <= SIZE_MAX / traits->type_size ? blocks * traits->type_size : 0;
}

bool qwen_dequantize_row(uint32_t type, const void* source, float* dest, int64_t columns) {
    if (!qwen_row_size(type, columns)) return false;
    if (type == GGML_TYPE_F32) {
        std::memcpy(dest, source, columns * sizeof(float));
    } else {
        const auto* traits = ggml_get_type_traits(static_cast<ggml_type>(type));
        if (!traits->to_float) return false;
        traits->to_float(source, dest, columns);
    }
    return true;
}

bool qwen_quantize_rows(uint32_t type, const float* source, void* dest, int64_t rows, int64_t columns) {
    const auto row_size = qwen_row_size(type, columns);
    if (!row_size || rows <= 0) return false;
    switch (type) {
        case GGML_TYPE_F32: case GGML_TYPE_F16: case GGML_TYPE_BF16:
        case GGML_TYPE_Q4_K: case GGML_TYPE_Q5_K: case GGML_TYPE_Q6_K: case GGML_TYPE_Q8_0:
            return ggml_quantize_chunk(static_cast<ggml_type>(type), source, dest, 0, rows, columns, nullptr)
                   == row_size * rows;
        default: return false;
    }
}

void qwen_lora_add(float* weights, const float* up, const float* down,
                   int rows, int columns, int rank, float scale) {
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, rows, columns, rank,
                scale, up, rank, down, columns, 1.0f, weights, columns);
}
