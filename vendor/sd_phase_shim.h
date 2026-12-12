#pragma once
#include <stdint.h>
#include <stable-diffusion.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    uint64_t footprint, rss, peak_footprint, peak_rss;
} qwen_memory;
int qwen_read_memory(qwen_memory* out);
void qwen_release_heap(void);

typedef struct qwen_encode_ctx qwen_encode_ctx;
typedef struct qwen_dit_ctx qwen_dit_ctx;
typedef struct qwen_vae_ctx qwen_vae_ctx;

qwen_encode_ctx* qwen_open_encode(void);
qwen_dit_ctx* qwen_open_dit(void);
qwen_vae_ctx* qwen_open_vae(void);
void qwen_free_encode_ctx(qwen_encode_ctx* ctx);
void qwen_free_dit_ctx(qwen_dit_ctx* ctx);
void qwen_free_vae_ctx(qwen_vae_ctx* ctx);
sd_dgl_ctx_t* qwen_encode_dgl(qwen_encode_ctx* ctx);
sd_dgl_ctx_t* qwen_dit_dgl(qwen_dit_ctx* ctx);
sd_dgl_ctx_t* qwen_vae_dgl(qwen_vae_ctx* ctx);

size_t qwen_row_size(uint32_t type, int64_t columns);
bool qwen_dequantize_row(uint32_t type, const void* source, float* dest, int64_t columns);
bool qwen_quantize_rows(uint32_t type, const float* source, void* dest, int64_t rows, int64_t columns);
void qwen_lora_add(float* weights, const float* up, const float* down,
                   int rows, int columns, int rank, float scale);

#ifdef __cplusplus
}
#endif
