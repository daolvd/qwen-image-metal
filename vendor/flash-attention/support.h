#ifndef QWEN_FLASH_ATTENTION_SUPPORT_H
#define QWEN_FLASH_ATTENTION_SUPPORT_H

#include "qwen-flash-params.h"

#ifdef __cplusplus
extern "C" {
#endif
void qwen_metal_set_native_attention(bool dit, bool vae);
const char * qwen_flash_kernel_for(const struct ggml_tensor * op);
#ifdef __cplusplus
}
#endif

#endif
