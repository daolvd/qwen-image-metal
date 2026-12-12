#ifndef QWEN_FLASH_ATTENTION_PARAMS_H
#define QWEN_FLASH_ATTENTION_PARAMS_H

// Strides are in elements. Tensor order is channel, token, head, batch.
struct qwen_flash_params {
    unsigned nq, nk, nh, nb, kh, mh, mb;
    unsigned qr, qh, qb;
    unsigned kr, ks, kz;
    unsigned vr, vs, vz;
    unsigned mr, ms, mz;
    float scale;
};

#define QWEN_FLASH_ROWS 8
#define QWEN_FLASH_SIMDGROUPS 4

#define QWEN_FLASH128_ROWS 32
#define QWEN_FLASH_MAX_SMEM (24 * 1024)

#endif
