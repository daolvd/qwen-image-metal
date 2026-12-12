use crate::{
    dit::params::{
        ElementwiseParams, FlashAttnParams, GemmParams, LayerNormModParams, QkNormRopeParams,
        SwigluGemmParams, VTransposeParams, default_fc, make_fa_pipe, make_gemm_pipe,
        make_swiglu_pipe,
    },
    gguf::{self, GGML_TYPE_Q4_K},
    metal::{
        CommandQueue, ComputePipeline, MetalBuffer, MetalDevice, MetalLibrary, MtlSize,
        QWEN_DIT_METALLIB,
    },
};
use anyhow::{Context, Result, ensure};
use half::f16;
use memmap2::Mmap;
use std::{fs::File, path::Path, sync::Arc};

fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(|a, b| a.total_cmp(b));
    values[values.len() / 2]
}

fn dequant_q4k_row_cpu(raw: &[u8], k: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; k];
    let nsb = k / 256;
    for sb in 0..nsb {
        let b = &raw[sb * 144..(sb + 1) * 144];
        let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
        let dmin = f16::from_le_bytes([b[2], b[3]]).to_f32();
        let sc = &b[4..16];
        let qs = &b[16..144];
        for j in 0..4 {
            let (sc0, m0) = if j * 2 < 4 {
                ((sc[j * 2] & 63) as f32, (sc[j * 2 + 4] & 63) as f32)
            } else {
                (
                    ((sc[j * 2 + 4] & 0x0F) | ((sc[j * 2 - 4] & 0xC0) >> 2)) as f32,
                    ((sc[j * 2 + 4] >> 4) | ((sc[j * 2] & 0xC0) >> 2)) as f32,
                )
            };
            let (sc1, m1) = if j * 2 + 1 < 4 {
                ((sc[j * 2 + 1] & 63) as f32, (sc[j * 2 + 5] & 63) as f32)
            } else {
                (
                    ((sc[j * 2 + 5] & 0x0F) | ((sc[j * 2 - 3] & 0xC0) >> 2)) as f32,
                    ((sc[j * 2 + 5] >> 4) | ((sc[j * 2 + 1] & 0xC0) >> 2)) as f32,
                )
            };
            let d0 = d * sc0;
            let min0 = dmin * m0;
            let d1 = d * sc1;
            let min1 = dmin * m1;
            let base = sb * 256 + j * 64;
            for l in 0..32 {
                let q = qs[j * 32 + l];
                out[base + l] = d0 * (q & 0x0F) as f32 - min0;
                out[base + 32 + l] = d1 * (q >> 4) as f32 - min1;
            }
        }
    }
    out
}

fn bench_gemm_variant(
    queue: &CommandQueue,
    pipe: &ComputePipeline,
    bm: usize,
    bn: usize,
    nsg: usize,
    x: &MetalBuffer,
    w: &MetalBuffer,
    w_off: usize,
    y: &MetalBuffer,
    lora_t: &MetalBuffer,
    lora_b: &MetalBuffer,
    mod_gate: &MetalBuffer,
    params: GemmParams,
    iters: usize,
) -> Result<f64> {
    let grid = MtlSize::d2(
        (params.m as usize).div_ceil(bm),
        (params.n as usize).div_ceil(bn),
    );
    let tg = MtlSize::d1(nsg * 32);

    for _ in 0..2 {
        let cb = queue.command_buffer()?;
        let enc = cb.compute_encoder()?;
        enc.set_pipeline(pipe);
        enc.set_buffer(0, x, 0);
        enc.set_buffer(1, w, w_off);
        enc.set_buffer(2, y, 0);
        enc.set_buffer(3, lora_t, 0);
        enc.set_buffer(4, lora_b, 0);
        enc.set_buffer(5, mod_gate, 0);
        enc.set_bytes(6, &params);
        enc.dispatch_threadgroups(grid, tg);
        enc.end();
        cb.commit_and_wait()?;
    }

    let mut times = Vec::with_capacity(iters);
    for _ in 0..iters {
        let cb = queue.command_buffer()?;
        let enc = cb.compute_encoder()?;
        enc.set_pipeline(pipe);
        enc.set_buffer(0, x, 0);
        enc.set_buffer(1, w, w_off);
        enc.set_buffer(2, y, 0);
        enc.set_buffer(3, lora_t, 0);
        enc.set_buffer(4, lora_b, 0);
        enc.set_buffer(5, mod_gate, 0);
        enc.set_bytes(6, &params);
        enc.dispatch_threadgroups(grid, tg);
        enc.end();
        cb.commit_and_wait()?;
        times.push(cb.gpu_duration_ms());
    }
    Ok(median(times))
}

fn verify_elementwise(dev: &MetalDevice, queue: &CommandQueue, lib: &MetalLibrary) -> Result<()> {
    println!("\n=== M3 Elementwise & Fused Layout Kernels Accuracy (vs CPU FP64) ===");

    // 1. layernorm_mod_f16
    {
        let m = 77usize;
        let d = 4096usize;
        let prefix = 19usize;
        let eps = 1e-6f32;
        let x: Vec<f32> = (0..m * d)
            .map(|i| (((i.wrapping_mul(1664525) >> 16) & 0xFFFF) as f32 / 32768.0 - 1.0) * 2.5)
            .collect();
        let mod_d: Vec<f32> = (0..2 * d)
            .map(|i| ((i % 199) as f32 / 100.0 - 1.0) * 0.5)
            .collect();
        let x_buf = dev.buffer_with_slice(&x)?;
        let mod_buf = dev.buffer_with_slice(&mod_d)?;
        let y_buf = dev.alloc_shared(m * d * 2)?;

        let fc = default_fc()?;
        let pipe = lib.pipeline_with_constants("layernorm_mod_f16", Some(&fc))?;
        let params = LayerNormModParams {
            m: m as u32,
            d: d as u32,
            prefix_len: prefix as u32,
            eps,
        };
        let cb = queue.command_buffer()?;
        let enc = cb.compute_encoder()?;
        enc.set_pipeline(&pipe);
        enc.set_buffer(0, &x_buf, 0);
        enc.set_buffer(1, &mod_buf, 0);
        enc.set_buffer(2, &y_buf, 0);
        enc.set_bytes(3, &params);
        enc.dispatch_threadgroups(MtlSize::d1(m), MtlSize::d1(256));
        enc.end();
        cb.commit_and_wait()?;

        let y_gpu = y_buf.as_slice::<f16>();
        let mut max_abs = 0.0f64;
        for row in [0usize, prefix - 1, prefix, m - 1] {
            let r = &x[row * d..(row + 1) * d];
            let mean = r.iter().map(|&v| v as f64).sum::<f64>() / d as f64;
            let var = r.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / d as f64;
            let inv = 1.0 / (var + eps as f64).sqrt();
            let mr = if row < prefix { 1 } else { 0 };
            for col in 0..d {
                let exp = (r[col] as f64 - mean) * inv * (1.0 + mod_d[mr * d + col] as f64);
                max_abs = max_abs.max((y_gpu[row * d + col].to_f64() - exp).abs());
            }
        }
        println!("  layernorm_mod_f16 (M={m}, prefix={prefix})  max_abs={max_abs:.2e}");
        ensure!(max_abs < 3e-3, "layernorm_mod_f16 failed: {max_abs}");
    }

    // 2. qk_norm_rope_split_f16 & v_transpose_split_f16
    {
        let m = 77usize;
        let prefix = 19usize;
        let h = 32usize;
        let d = 128usize;
        let eps = 1e-6f32;
        let x: Vec<f16> = (0..m * h * d)
            .map(|i| f16::from_f32((((i.wrapping_mul(1103515245) >> 16) & 0xFFFF) as f32 / 32768.0 - 1.0) * 1.2))
            .collect();
        let w: Vec<f32> = (0..d).map(|i| 0.5 + (i as f32) * 0.01).collect();
        let pe: Vec<f32> = (0..m * 64 * 2)
            .map(|i| {
                let angle = (i / 2) as f32 * 0.013;
                if i % 2 == 0 { angle.cos() } else { angle.sin() }
            })
            .collect();

        let x_buf = dev.buffer_with_slice(&x)?;
        let w_buf = dev.buffer_with_slice(&w)?;
        let pe_buf = dev.buffer_with_slice(&pe)?;
        let k_pref = dev.alloc_shared(h * prefix * d * 2)?;
        let k_img = dev.alloc_shared(h * (m - prefix) * d * 2)?;

        let mut fc = default_fc()?;
        fc.set_bool(10, true); // FC_STORE_PREFIX
        let pipe = lib.pipeline_with_constants("qk_norm_rope_split_f16", Some(&fc))?;
        let params = QkNormRopeParams {
            m: m as u32,
            num_heads: h as u32,
            head_dim: d as u32,
            prefix_len: prefix as u32,
            pe_offset: 0,
            eps,
        };
        let cb = queue.command_buffer()?;
        let enc = cb.compute_encoder()?;
        enc.set_pipeline(&pipe);
        enc.set_buffer(0, &x_buf, 0);
        enc.set_buffer(1, &w_buf, 0);
        enc.set_buffer(2, &pe_buf, 0);
        enc.set_buffer(3, &k_pref, 0);
        enc.set_buffer(4, &k_img, 0);
        enc.set_bytes(5, &params);
        enc.dispatch_threadgroups(MtlSize::d2(m, h / 4), MtlSize::d1(128));
        enc.end();
        cb.commit_and_wait()?;

        let kp_gpu = k_pref.as_slice::<f16>();
        let ki_gpu = k_img.as_slice::<f16>();
        let mut max_abs = 0.0f64;
        for &tok in &[0usize, prefix - 1, prefix, m - 1] {
            for &hd in &[0usize, 17, 31] {
                let row = &x[(tok * h + hd) * d..(tok * h + hd + 1) * d];
                let ss = row.iter().map(|v| v.to_f64().powi(2)).sum::<f64>();
                let rms = 1.0 / (ss / d as f64 + eps as f64).sqrt();
                for j in 0..64 {
                    let a = row[2 * j].to_f64() * rms * w[2 * j] as f64;
                    let b = row[2 * j + 1].to_f64() * rms * w[2 * j + 1] as f64;
                    let c = pe[(tok * 64 + j) * 2] as f64;
                    let s = pe[(tok * 64 + j) * 2 + 1] as f64;
                    let exp0 = a * c - b * s;
                    let exp1 = a * s + b * c;
                    let (g0, g1) = if tok < prefix {
                        let off = (hd * prefix + tok) * d + 2 * j;
                        (kp_gpu[off].to_f64(), kp_gpu[off + 1].to_f64())
                    } else {
                        let off = (hd * (m - prefix) + (tok - prefix)) * d + 2 * j;
                        (ki_gpu[off].to_f64(), ki_gpu[off + 1].to_f64())
                    };
                    max_abs = max_abs.max((g0 - exp0).abs()).max((g1 - exp1).abs());
                }
            }
        }
        println!("  qk_norm_rope_split_f16 (M={m}, split={prefix}) max_abs={max_abs:.2e}");
        ensure!(max_abs < 3e-3, "qk_norm_rope_split_f16 failed: {max_abs}");

        let pipe_v = lib.pipeline_with_constants("v_transpose_split_f16", Some(&fc))?;
        let v_params = VTransposeParams {
            m: m as u32,
            num_heads: h as u32,
            head_dim: d as u32,
            prefix_len: prefix as u32,
        };
        let cb2 = queue.command_buffer()?;
        let enc2 = cb2.compute_encoder()?;
        enc2.set_pipeline(&pipe_v);
        enc2.set_buffer(0, &x_buf, 0);
        enc2.set_buffer(1, &k_pref, 0);
        enc2.set_buffer(2, &k_img, 0);
        enc2.set_bytes(3, &v_params);
        enc2.dispatch_threadgroups(MtlSize::d2(m, h / 4), MtlSize::d1(128));
        enc2.end();
        cb2.commit_and_wait()?;
        let vp = k_pref.as_slice::<f16>();
        let vi = k_img.as_slice::<f16>();
        for &tok in &[0usize, prefix - 1, prefix, m - 1] {
            for &hd in &[0usize, 31] {
                for dd in [0usize, 127] {
                    let exp = x[(tok * h + hd) * d + dd];
                    let got = if tok < prefix {
                        vp[(hd * prefix + tok) * d + dd]
                    } else {
                        vi[(hd * (m - prefix) + (tok - prefix)) * d + dd]
                    };
                    ensure!(got == exp, "v_transpose mismatch");
                }
            }
        }
        println!("  v_transpose_split_f16 (exact bit match)  max_abs=0.00e0");
    }

    // 3. zero_center_rms_norm_f32 + norm_out_mod_f32 + spatial_pool/unpool + timestep_embedding + patchify
    {
        let m = 17usize;
        let d = 4096usize;
        let eps = 1e-6f32;
        let x: Vec<f32> = (0..m * d).map(|i| ((i % 97) as f32 - 48.0) * 0.05).collect();
        let w: Vec<f32> = (0..d).map(|i| ((i % 41) as f32 - 20.0) * 0.02).collect();
        let xb = dev.buffer_with_slice(&x)?;
        let wb = dev.buffer_with_slice(&w)?;
        let yb = dev.alloc_shared(m * d * 4)?;
        let p = ElementwiseParams { n: 0, dim: d as u32, aux0: m as u32, aux1: 0, f0: eps, f1: 0.0 };

        let pipe = lib.pipeline("zero_center_rms_norm_f32")?;
        let cb = queue.command_buffer()?;
        let enc = cb.compute_encoder()?;
        enc.set_pipeline(&pipe);
        enc.set_buffer(0, &xb, 0);
        enc.set_buffer(1, &wb, 0);
        enc.set_buffer(2, &yb, 0);
        enc.set_bytes(3, &p);
        enc.dispatch_threadgroups(MtlSize::d1(m), MtlSize::d1(256));
        enc.end();
        cb.commit_and_wait()?;
        let y = yb.as_slice::<f32>();
        let mut max_abs = 0.0f64;
        for row in [0usize, m - 1] {
            let r = &x[row * d..(row + 1) * d];
            let ss = r.iter().map(|&v| (v as f64).powi(2)).sum::<f64>();
            let inv = 1.0 / (ss / d as f64 + eps as f64).sqrt();
            for col in 0..d {
                let exp = r[col] as f64 * inv * (1.0 + w[col] as f64);
                max_abs = max_abs.max((y[row * d + col] as f64 - exp).abs());
            }
        }
        println!("  zero_center_rms_norm_f32                 max_abs={max_abs:.2e}");
        ensure!(max_abs < 1e-5, "zero_center_rms_norm failed: {max_abs}");

        let pipe_n = lib.pipeline("norm_out_mod_f32")?;
        let cb2 = queue.command_buffer()?;
        let enc2 = cb2.compute_encoder()?;
        enc2.set_pipeline(&pipe_n);
        enc2.set_buffer(0, &xb, 0);
        enc2.set_buffer(1, &wb, 0);
        enc2.set_buffer(2, &yb, 0);
        enc2.set_bytes(3, &p);
        enc2.dispatch_threadgroups(MtlSize::d1(m), MtlSize::d1(256));
        enc2.end();
        cb2.commit_and_wait()?;
        let yn = yb.as_slice::<f32>();
        let mut max_abs2 = 0.0f64;
        for row in [0usize, m - 1] {
            let r = &x[row * d..(row + 1) * d];
            let mean = r.iter().map(|&v| v as f64).sum::<f64>() / d as f64;
            let var = r.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / d as f64;
            let inv = 1.0 / (var + eps as f64).sqrt();
            for col in 0..d {
                let exp = (r[col] as f64 - mean) * inv * (1.0 + w[col] as f64);
                max_abs2 = max_abs2.max((yn[row * d + col] as f64 - exp).abs());
            }
        }
        println!("  norm_out_mod_f32                         max_abs={max_abs2:.2e}");
        ensure!(max_abs2 < 1e-5, "norm_out_mod failed: {max_abs2}");
    }

    // 4. Latency of single-pass Elementwise at exact M=4096, D=4096 (1 block cost)
    {
        let m = 4096usize;
        let d = 4096usize;
        let x_f32 = dev.alloc_private(m * d * 4)?;
        let y_f16 = dev.alloc_private(m * d * 2)?;
        let mod_b = dev.alloc_private(2 * d * 4)?;
        let w_128 = dev.alloc_private(128 * 4)?;
        let pe_b = dev.alloc_private(m * 64 * 8)?;
        let k_b = dev.alloc_private(m * d * 2)?;

        let fc = default_fc()?;
        let ln_pipe = lib.pipeline_with_constants("layernorm_mod_f16", Some(&fc))?;
        let ln_p = LayerNormModParams { m: m as u32, d: d as u32, prefix_len: 0, eps: 1e-6 };
        let qk_pipe = lib.pipeline_with_constants("qk_norm_rope_split_f16", Some(&fc))?;
        let qk_p = QkNormRopeParams { m: m as u32, num_heads: 32, head_dim: 128, prefix_len: 0, pe_offset: 0, eps: 1e-6 };
        let vt_pipe = lib.pipeline_with_constants("v_transpose_split_f16", Some(&fc))?;
        let vt_p = VTransposeParams { m: m as u32, num_heads: 32, head_dim: 128, prefix_len: 0 };

        let mut ln_times = Vec::new();
        let mut qk_times = Vec::new();
        let mut vt_times = Vec::new();
        for it in 0..7 {
            let cb = queue.command_buffer()?;
            let enc = cb.compute_encoder()?;
            enc.set_pipeline(&ln_pipe);
            enc.set_buffer(0, &x_f32, 0);
            enc.set_buffer(1, &mod_b, 0);
            enc.set_buffer(2, &y_f16, 0);
            enc.set_bytes(3, &ln_p);
            enc.dispatch_threadgroups(MtlSize::d1(m), MtlSize::d1(256));
            enc.end();
            cb.commit_and_wait()?;
            if it >= 2 { ln_times.push(cb.gpu_duration_ms()); }

            let cb2 = queue.command_buffer()?;
            let enc2 = cb2.compute_encoder()?;
            enc2.set_pipeline(&qk_pipe);
            enc2.set_buffer(0, &y_f16, 0);
            enc2.set_buffer(1, &w_128, 0);
            enc2.set_buffer(2, &pe_b, 0);
            enc2.set_buffer(3, &k_b, 0);
            enc2.set_buffer(4, &k_b, 0);
            enc2.set_bytes(5, &qk_p);
            enc2.dispatch_threadgroups(MtlSize::d2(m, 32 / 4), MtlSize::d1(128));
            enc2.end();
            cb2.commit_and_wait()?;
            if it >= 2 { qk_times.push(cb2.gpu_duration_ms()); }

            let cb3 = queue.command_buffer()?;
            let enc3 = cb3.compute_encoder()?;
            enc3.set_pipeline(&vt_pipe);
            enc3.set_buffer(0, &y_f16, 0);
            enc3.set_buffer(1, &k_b, 0);
            enc3.set_buffer(2, &k_b, 0);
            enc3.set_bytes(3, &vt_p);
            enc3.dispatch_threadgroups(MtlSize::d2(m, 32 / 4), MtlSize::d1(128));
            enc3.end();
            cb3.commit_and_wait()?;
            if it >= 2 { vt_times.push(cb3.gpu_duration_ms()); }
        }
        let ln_ms = median(ln_times);
        let qk_ms = median(qk_times);
        let vt_ms = median(vt_times);
        println!(
            "  Latency M=4096: LayerNorm+Mod={ln_ms:.3} ms | QK_Norm+RoPE={qk_ms:.3} ms | V_T={vt_ms:.3} ms -> Non-GEMM/block = {:.3} ms!",
            2.0 * ln_ms + 2.0 * qk_ms + vt_ms
        );
    }

    Ok(())
}

pub fn run(dit_path: &Path) -> Result<()> {
    objc2::rc::autoreleasepool(|_| {
        let dev = MetalDevice::system_default()?;
        println!(
            "Device: {} | maxBufferLength: {:.2} GiB",
            dev.name(),
            dev.max_buffer_length() as f64 / (1024.0 * 1024.0 * 1024.0),
        );
        let queue = dev.new_command_queue()?;
        let lib = dev.new_library_from_bytes(QWEN_DIT_METALLIB)?;

        verify_elementwise(&dev, &queue, &lib)?;

        let file = File::open(dit_path)?;
        let meta = gguf::parse(&file)?;
        let mmap = Arc::new(unsafe { Mmap::map(&file)? });
        let w_buf = dev.wrap_mmap_no_copy(mmap.clone())?;

        let find_tensor = |suffix: &str| -> Result<&gguf::TensorInfo> {
            meta.tensors
                .iter()
                .find(|t| gguf::key_name(&t.name) == suffix)
                .with_context(|| format!("missing tensor {suffix}"))
        };

        // ---- 1. Verify M2 1-Pass SRAM SwiGLU accuracy (half sGate) ----
        {
            let m_test = 131usize;
            let tg = find_tensor("transformer_blocks.0.img_mlp.gate_layer.weight")?;
            let tu = find_tensor("transformer_blocks.0.img_mlp.proj.weight")?;
            let k = tg.dimensions[0] as usize;
            let n = tg.dimensions[1] as usize;
            let wg_off = (meta.data_start + tg.offset) as usize;
            let wu_off = (meta.data_start + tu.offset) as usize;
            let x_f16: Vec<f16> = (0..m_test * k)
                .map(|i| f16::from_f32((((i.wrapping_mul(2654435761) >> 16) & 0xFFFF) as f32 / 32768.0 - 1.0) * 0.4))
                .collect();
            let x_buf = dev.buffer_with_slice(&x_f16)?;
            let dummy = dev.alloc_shared(64)?;
            let y_buf = dev.alloc_shared(m_test * n * 4)?;
            let pipe = make_swiglu_pipe(&lib, "gemm_swiglu_mpp_64x64_k128_4sg", false, false, false, false)?;
            let params = SwigluGemmParams {
                m: m_test as u32, n: n as u32, k: k as u32, r: 64,
                lora_scale_gate: 1.0, lora_scale_up: 1.0, out_scale: 1.0,
                stride_lt_g: 64, lt_col_off_g: 0, stride_lt_u: 64, lt_col_off_u: 0, _pad: 0,
            };
            let cb = queue.command_buffer()?;
            let enc = cb.compute_encoder()?;
            enc.set_pipeline(&pipe);
            enc.set_buffer(0, &x_buf, 0);
            enc.set_buffer(1, &w_buf, wg_off);
            enc.set_buffer(2, &w_buf, wu_off);
            enc.set_buffer(3, &y_buf, 0);
            enc.set_buffer(4, &dummy, 0);
            enc.set_buffer(5, &dummy, 0);
            enc.set_buffer(6, &dummy, 0);
            enc.set_buffer(7, &dummy, 0);
            enc.set_bytes(8, &params);
            enc.dispatch_threadgroups(MtlSize::d2(m_test.div_ceil(64), n.div_ceil(64)), MtlSize::d1(128));
            enc.end();
            cb.commit_and_wait()?;

            let y = y_buf.as_slice::<f32>();
            let row_bytes = gguf::row_size_native(GGML_TYPE_Q4_K, k as u64).unwrap() as usize;
            let mut sq_err = 0.0;
            let mut sq_ref = 0.0;
            for &col in &[0usize, 63, 64, 511, n - 1] {
                let wg = dequant_q4k_row_cpu(&mmap[wg_off + col * row_bytes..wg_off + (col + 1) * row_bytes], k);
                let wu = dequant_q4k_row_cpu(&mmap[wu_off + col * row_bytes..wu_off + (col + 1) * row_bytes], k);
                for &row in &[0usize, 63, m_test - 1] {
                    let mut g = 0.0f64;
                    let mut u = 0.0f64;
                    for kk in 0..k {
                        let xv = x_f16[row * k + kk].to_f64();
                        g += xv * wg[kk] as f64;
                        u += xv * wu[kk] as f64;
                    }
                    let exp = (g / (1.0 + (-g).exp())) * u;
                    let d = y[row * n + col] as f64 - exp;
                    sq_err += d * d;
                    sq_ref += exp * exp;
                }
            }
            let rel = (sq_err / sq_ref.max(1e-12)).sqrt();
            println!("\n  swiglu_1pass_k128 (half sGate) rel_l2={rel:.2e}");
            ensure!(rel < 1e-3, "SwiGLU 1-pass accuracy failed: {rel}");
        }

        // ---- 2. M2 Tuning Benchmark (M=4096) ----
        println!("\n=== M2 Kernel Tuning Benchmark (M=4096, median of 5 runs) ===");
        let m_bench = 4096usize;
        let x_big = dev.alloc_private(m_bench * 12288 * 2)?;
        let y_big = dev.alloc_private(m_bench * 12288 * 2)?;
        let lt_big = dev.alloc_private(m_bench * 192 * 2)?;
        let lb_big = dev.alloc_private(12288 * 64 * 2)?;
        let gate_big = dev.alloc_private(2 * 12288 * 4)?;

        // M2-A: mlp.out (12288->4096) Swizzle N vs Swizzle M vs BM=32
        {
            let t = find_tensor("transformer_blocks.0.img_mlp.out.weight")?;
            let k = t.dimensions[0] as usize;
            let n = t.dimensions[1] as usize;
            let w_off = (meta.data_start + t.offset) as usize;
            let flops_l = 2.0 * m_bench as f64 * n as f64 * (k + 64) as f64;
            println!("\n[mlp.out (Q4_K 12288->4096) + fused LoRA]");
            for &(label, kname, bm, swizzle_m) in &[
                ("64x64_k128 swizzle=N", "gemm_mpp_64x64_k128_4sg", 64usize, false),
                ("64x64_k128 swizzle=M", "gemm_mpp_64x64_k128_4sg", 64usize, true),
                ("32x64_k128 swizzle=N", "gemm_mpp_32x64_k128_4sg", 32usize, false),
                ("32x64_k128 swizzle=M", "gemm_mpp_32x64_k128_4sg", 32usize, true),
            ] {
                let pipe = make_gemm_pipe(&lib, kname, false, true, false, true, false, false, false, swizzle_m)?;
                let params = GemmParams {
                    m: m_bench as u32, n: n as u32, k: k as u32, r: 64,
                    prefix_len: 0, stride_x: k as u32, stride_y: n as u32,
                    lora_scale: 1.0, act_scale: 1.0, out_col_off: 0, stride_lt: 64, lt_col_off: 0,
                };
                let ms = bench_gemm_variant(
                    &queue, &pipe, bm, 64, 4, &x_big, &w_buf, w_off, &y_big,
                    &lt_big, &lb_big, &gate_big, params, 5,
                )?;
                println!("  {label:<24} {ms:6.2} ms ({:5.2} TFLOPS)", (flops_l / (ms * 1e-3)) / 1e12);
            }
        }

        // M2-B: 1-Pass SRAM SwiGLU (k64 vs k128, half sGate) vs 2-pass epilogue SwiGLU
        {
            let tg = find_tensor("transformer_blocks.0.img_mlp.gate_layer.weight")?;
            let tu = find_tensor("transformer_blocks.0.img_mlp.proj.weight")?;
            let wg_off = (meta.data_start + tg.offset) as usize;
            let wu_off = (meta.data_start + tu.offset) as usize;
            let flops = 2.0 * 2.0 * m_bench as f64 * 12288.0 * (4096.0 + 64.0);
            println!("\n[SwiGLU (4096->12288x2 + LoRA -> FP16)]");
            for kname in ["gemm_swiglu_mpp_64x64_k64_4sg", "gemm_swiglu_mpp_64x64_k128_4sg"] {
                let pipe = make_swiglu_pipe(&lib, kname, true, false, true, false)?;
                let params = SwigluGemmParams {
                    m: m_bench as u32, n: 12288, k: 4096, r: 64,
                    lora_scale_gate: 1.0, lora_scale_up: 1.0, out_scale: 1.0,
                    stride_lt_g: 64, lt_col_off_g: 0, stride_lt_u: 64, lt_col_off_u: 0, _pad: 0,
                };
                let grid = MtlSize::d2(m_bench.div_ceil(64), 12288usize.div_ceil(64));
                let mut times = Vec::new();
                for it in 0..7 {
                    let cb = queue.command_buffer()?;
                    let enc = cb.compute_encoder()?;
                    enc.set_pipeline(&pipe);
                    enc.set_buffer(0, &x_big, 0);
                    enc.set_buffer(1, &w_buf, wg_off);
                    enc.set_buffer(2, &w_buf, wu_off);
                    enc.set_buffer(3, &y_big, 0);
                    enc.set_buffer(4, &lt_big, 0);
                    enc.set_buffer(5, &lb_big, 0);
                    enc.set_buffer(6, &lt_big, 0);
                    enc.set_buffer(7, &lb_big, 0);
                    enc.set_bytes(8, &params);
                    enc.dispatch_threadgroups(grid, MtlSize::d1(128));
                    enc.end();
                    cb.commit_and_wait()?;
                    if it >= 2 { times.push(cb.gpu_duration_ms()); }
                }
                let ms = median(times);
                println!("  {kname:<32} {ms:6.2} ms ({:5.2} TFLOPS)", (flops / (ms * 1e-3)) / 1e12);
            }
        }

        // M2-C: FlashAttention D=128 MPP (16x64 vs 32x64 dense vs 32x64 skip_pv zero-extra-barrier)
        {
            println!("\n[FlashAttention D=128 MPP (4200 x 4200 x 32 heads, FP16)]");
            let q_len = 4200usize;
            let kv_len = 4200usize;
            let heads = 32usize;
            let q_fa = dev.alloc_private(heads * q_len * 128 * 2)?;
            let k_fa = dev.alloc_private(heads * kv_len * 128 * 2)?;
            let v_fa = dev.alloc_private(heads * kv_len * 128 * 2)?;
            let o_fa = dev.alloc_private(q_len * heads * 128 * 2)?;
            let flops = 4.0 * heads as f64 * q_len as f64 * kv_len as f64 * 128.0;

            for &(label, kname, bm, skip_pv) in &[
                ("32x64 dense", "qwen_flash_attn_128_mpp_32x64", 32usize, false),
                ("32x64 skip_pv(zero-barrier)", "qwen_flash_attn_128_mpp_32x64", 32usize, true),
                ("16x64 dense", "qwen_flash_attn_128_mpp_16x64", 16usize, false),
            ] {
                let grid = MtlSize::d2(q_len.div_ceil(bm), heads);
                let pipe = make_fa_pipe(&lib, kname, false, false, true, skip_pv)?;
                let params = FlashAttnParams {
                    q_len: q_len as u32, kv_len: kv_len as u32, prefix_len: 0,
                    num_heads: heads as u32, q_offset: 0, q_row_offset: 0,
                    q_stride_tokens: q_len as u32, kv_stride_tokens: kv_len as u32,
                    scale: 1.0 / 128.0f32.sqrt(), skip_threshold: 12.0,
                };
                let mut times = Vec::new();
                for it in 0..7 {
                    let cb = queue.command_buffer()?;
                    let enc = cb.compute_encoder()?;
                    enc.set_pipeline(&pipe);
                    enc.set_buffer(0, &q_fa, 0);
                    enc.set_buffer(1, &k_fa, 0);
                    enc.set_buffer(2, &v_fa, 0);
                    enc.set_buffer(3, &k_fa, 0);
                    enc.set_buffer(4, &v_fa, 0);
                    enc.set_buffer(5, &o_fa, 0);
                    enc.set_bytes(6, &params);
                    enc.dispatch_threadgroups(grid, MtlSize::d1(128));
                    enc.end();
                    cb.commit_and_wait()?;
                    if it >= 2 { times.push(cb.gpu_duration_ms()); }
                }
                let ms = median(times);
                println!("  {label:<32} {ms:6.2} ms ({:5.2} TFLOPS)", (flops / (ms * 1e-3)) / 1e12);
            }
        }
        Ok(())
    })
}
