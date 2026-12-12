static std::atomic<bool> qwen_native_dit{false};
static std::atomic<bool> qwen_native_vae{false};

extern "C" void qwen_metal_set_native_attention(bool dit, bool vae) {
    qwen_native_dit.store(dit, std::memory_order_relaxed);
    qwen_native_vae.store(vae, std::memory_order_relaxed);
}

static bool qwen_flash_layout(const ggml_tensor * tensor, ggml_type type) {
    const size_t element = ggml_type_size(type);
    if (tensor->type != type || tensor->nb[0] != element) {
        return false;
    }
    for (int i = 1; i < GGML_MAX_DIMS; ++i) {
        if (tensor->nb[i] % element != 0 ||
            tensor->nb[i] / element > std::numeric_limits<unsigned>::max() ||
            tensor->ne[i] <= 0 || tensor->ne[i] >= std::numeric_limits<int>::max()) {
            return false;
        }
    }
    return true;
}

extern "C" const char * qwen_flash_kernel_for(const ggml_tensor * op) {
    const auto * q = op->src[0];
    const auto * k = op->src[1];
    const auto * v = op->src[2];
    const auto * mask = op->src[3];
    const auto dim = q->ne[0];
    const bool available = (dim == 128 && qwen_native_dit.load(std::memory_order_relaxed)) ||
                           (dim == 1152 && qwen_native_vae.load(std::memory_order_relaxed));
    if (!available) {
        return nullptr;
    }
    if (dim == 128) {
        for (const auto * t : {k, v}) {
            if (t->nb[1] % 16 || t->nb[2] % 16 || t->nb[3] % 16) {
                return nullptr;
            }
        }
    }
    if (op->src[4] || op->src[5] ||
        ggml_get_op_params_f32(op, 1) != 0.0f ||
        ggml_get_op_params_f32(op, 2) != 0.0f ||
        !qwen_flash_layout(q, GGML_TYPE_F32) ||
        !qwen_flash_layout(k, GGML_TYPE_F16) ||
        !qwen_flash_layout(v, GGML_TYPE_F16) ||
        k->ne[0] != dim || v->ne[0] != dim || k->ne[1] < 8 ||
        k->ne[1] != v->ne[1] || k->ne[2] != v->ne[2] || k->ne[3] != v->ne[3] ||
        q->ne[2] % k->ne[2] != 0 || q->ne[3] != k->ne[3] || !ggml_is_contiguous(op)) {
        return nullptr;
    }
    if (mask && (!qwen_flash_layout(mask, GGML_TYPE_F16) ||
                 mask->ne[0] < k->ne[1] || mask->ne[1] < q->ne[1])) {
        return nullptr;
    }
    return dim == 1152 ? "qwen_flash_attention_1152" : "qwen_flash_attention_128";
}

static bool qwen_flash_dispatch(
        ggml_metal_device_t dev, ggml_metal_library_t lib, ggml_metal_encoder_t enc,
        const ggml_tensor * op) {
    const char * name = qwen_flash_kernel_for(op);
    const auto * props = ggml_metal_device_get_props(dev);
    if (!name || !props->has_simdgroup_mm || props->max_theadgroup_memory_size < QWEN_FLASH_MAX_SMEM) {
        return false;
    }
    const auto pipeline = ggml_metal_library_compile_pipeline(lib, name, name, nullptr);
    if (!pipeline.pipeline) {
        return false;
    }
    const auto * q = op->src[0];
    const auto * k = op->src[1];
    const auto * v = op->src[2];
    const auto * mask = op->src[3];
    const auto extent = [](const ggml_tensor * tensor, int axis) {
        return static_cast<unsigned>(tensor->ne[axis]);
    };
    const auto stride = [](const ggml_tensor * tensor, int axis) {
        return static_cast<unsigned>(tensor->nb[axis] / tensor->nb[0]);
    };

    qwen_flash_params args{
        extent(q, 1), extent(k, 1), extent(q, 2), extent(q, 3), extent(k, 2),
        mask ? extent(mask, 2) : 0, mask ? extent(mask, 3) : 0,
        stride(q, 1), stride(q, 2), stride(q, 3),
        stride(k, 1), stride(k, 2), stride(k, 3),
        stride(v, 1), stride(v, 2), stride(v, 3),
        mask ? stride(mask, 1) : 0, mask ? stride(mask, 2) : 0, mask ? stride(mask, 3) : 0,
        ggml_get_op_params_f32(op, 0),
    };

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes(enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(q), 1);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(k), 2);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(v), 3);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(mask ? mask : k), 4);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op), 5);
    const unsigned rows = q->ne[0] == 128 ? QWEN_FLASH128_ROWS : QWEN_FLASH_ROWS;
    ggml_metal_encoder_dispatch_threadgroups(enc, (args.nq + rows - 1) / rows,
                                           args.nh, args.nb, QWEN_FLASH_SIMDGROUPS * 32, 1, 1);
    return true;
}
