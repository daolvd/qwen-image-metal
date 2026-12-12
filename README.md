# Qwen-Image Metal

Qwen-Image 2.1 (Q4_K_M) text-to-image and reference-image editing on Apple Silicon. The diffusion transformer (DiT) runs on a Rust + Metal engine with hand-written kernels and layer-by-layer weight streaming. Text conditioning (Qwen3-VL) and the VAE still go through the pinned `stable-diffusion.cpp` Metal backend. The binary is `qwen-omni-metal`.

Built with [Claude Code](https://claude.com/claude-code): the Rust and Metal code was written and debugged in pair-programming sessions with it, and every number below was measured on a real machine.

All numbers below were measured on one machine: **Apple M3 Pro, 18 GB, macOS 27.2**, tiny VAE, seed 42 unless stated. Timings vary by about ±4 s between runs on this machine. The scripts in `scripts/` reproduce them.

> **3.8× less GPU-wired memory, 1.8× faster end to end than upstream `sd-cli`, 1.4× faster attention, ~19× faster decode, and 7× faster at 512².** All measured on an M3 Pro, same machine and prompt family. Fine print below each number.

## Highlights

| | Original | Now | Gain |
| --- | ---: | ---: | ---: |
| GPU-wired memory added, 1024² | +6.0 GB (ggml DiT) | **+1.6 GB** | **3.8× less** |
| End to end, 1024², upstream `sd-cli` → now (turbo4) ¹ | 90.5 s | **50.3 s** | **1.8× faster** |
| DiT path only, turbo4 1024² | 65.3 s (ggml) | **50.3 s** | 1.30× faster |
| Edit, 1024² | 77.7 s (ggml) | **57.0 s** | 1.36× faster |
| 512² image, turbo4 | 16.4 s (ggml) | **12.3 s** | 1.33× faster |
| 512² image against the original 1024² run ² | 90.5 s | **12.3 s** | **7.4× faster** |
| DiT attention, 4200 tokens × 32 heads | 72.0 ms | **51.5 ms** | 1.40× faster |
| Output decode, tiny VAE against full VAE ³ | 9.4 s | **0.5 s** | **~19× faster** |
| Quantized GEMM throughput | 5.1 TFLOPS | **5.75 TFLOPS** | 1.13× |
| Process footprint | 0.58 GB | 0.83 GB | 1.4× more |

¹ The `sd-cli` baseline (90.5 s) was measured earlier with a shorter prompt, the full VAE and a cold LoRA cache. About 9 s of the gain comes from the tiny-VAE default (a quality trade: 34 dB PSNR against the full VAE), the rest from the Rust + Metal DiT and its scheduling.
² Four times fewer pixels, so this is a speed option, not like-for-like: `--size 512` against 1024² output.
³ Same trade as ¹: the tiny VAE shows a slight colour shift. `--full-vae` restores the full decoder.

Streaming the weights costs no measurable time, and the output is bit-identical to the all-weights-pinned run. Under a 5 GB competing allocation a 512² image took 13.2 s against 12.6 s unloaded.

## Results

| 1024², total time per image | Rust + Metal | ggml (`QWEN_DIT_BACKEND=sdcpp`) |
| --- | ---: | ---: |
| turbo4 (4 steps) | 50.3 s | 65.3 s |
| turbo8 (8 steps) | 100.8 s | 125.7 s |
| edit, 1 reference | 57.0 s | 77.7 s |
| quality35, 512² | 188.4 s | 227.9 s |

512² turbo4, 5 alternating runs: 12.3 s (Rust) against 16.4 s (ggml), median. `--size 512` is about 4× faster than 1024² for the same preset (4× fewer tokens).

| Memory, turbo4 | Rust, all weights pinned | Rust, 2-block groups (default) | ggml |
| --- | ---: | ---: | ---: |
| 1024² GPU-wired memory added | +5.3 GB | **+1.6 GB** | +6.0 GB |
| 512² GPU-wired memory added | +5.7 GB | **+1.3 GB** | +5.8 GB |
| Process footprint | 0.88 GB | 0.83 GB | 0.58 GB |

Wired memory is the change in `vm_stat` "Pages wired down" from before the run to its peak; the process footprint does not include it. The streamed weights sit in the file cache (RSS about 4 GB), which the OS can reclaim. Output is bit-identical to the all-pinned run at group sizes 1, 2, 4, 8 and 32.

| Kernel, M3 Pro | Rust + Metal | ggml |
| --- | ---: | ---: |
| Dense/quantized GEMM throughput | 5.75 TFLOPS | 5.1 TFLOPS |
| Flash attention, 4200 tokens × 32 heads | 51.5 ms | 72.0 ms |
| One DiT block at 1024² | ~380 ms | n/a |

## What improved

- **Speed at 1024²:** 17–27% less time than the ggml path (turbo4 23%, turbo8 20%, edit 27%, quality35 at 512² 17%). At 512² turbo4 it is 25% faster. At 512² edit (23.7 and 22.3 s against 22.3 and 22.5 s) and a 768×512 turbo4 run (22.3 s against 23.6 s) the two backends are within about 5%, so the gain is mostly at larger sizes.
- **GPU-wired memory:** down about 70% (5.3 → 1.6 GB at 1024²) with no measurable time cost. Under a 5 GB competing allocation, a 512² run took 13.2 s against 12.6 s unloaded.
- **Output decode:** the tiny VAE (TAEQI2.1) is the default: 0.5 s and 0.6 GB against 9.4 s and 1.3 GB for the full VAE (PSNR 34 dB between the two, slight colour shift). `--full-vae` restores the full decoder.
- **Attention kernel:** 28% faster than ggml's fused kernel on DiT shapes; GEMM about 12% faster.
- **Edit and non-square output** match the ggml path at 49–58 dB PSNR (two edits and one 768×512 image).

## What did not improve

- **GEMM is at the hardware limit.** 5.75 TFLOPS against about 5.6 expected for this chip, so another lossless gain is limited to roughly 3–5%. The 45 s target at 1024² was not reached (about 49–50 s).
- **Fidelity to ggml is below the 45 dB goal.** Median PSNR at 512² is 36.5 dB over 24 images (47–49 dB for simple scenes and portraits, 30–32 dB for crowds and text). At 1024² it was 40.7 dB (sailboat) and 31.7 dB (night market). Turning off `QWEN_DIT_SKIP_PV` raised the median by 0.9 dB and was not faster; the rest of the gap is not isolated (FP16 activations are the suspect).
- **`quality35` does not match ggml.** Same-seed PSNR is 16.8 and 18.5 dB against about 10.5 dB across different seeds, so the images are related but the stochastic sampler differs. The images look valid. Use `QWEN_DIT_BACKEND=sdcpp` when you need ggml's output.
- **Fewer steps lose quality.** A 3-step turbo4 schedule gave SSIM 0.83 against the 4-step result and dropped text on a poster. Skipping blocks by reusing a cached residual is not viable: the residual of blocks 4–30 changes 33–76% between steps.
- **Text conditioning (Qwen3-VL) and the VAE are still ggml.** Only the DiT is Rust + Metal.
- **Not measured:** LPIPS/CLIP scores, blind human ratings, a 20-image memory-leak run, cold-cache timing, and wired memory under pressure at 1024².

## Which devices

Only the machine above was tested. The rest is reasoning from requirements, not measurement.

| Device | Status |
| --- | --- |
| Apple M3 Pro, 18 GB, macOS 27.2 | Tested: all numbers above. |
| M3 / M3 Max, 16 GB or more | Untested. Expected to run; speed should scale with GPU throughput (not measured). |
| M1, M2, M4 | Untested. The Rust engine uses Metal 4 `tensor_ops` (Metal Performance Primitives), so it needs a macOS and Metal toolchain that provide them. |
| 8 GB Macs | Untested. Peak process footprint is 0.55–0.9 GB plus about 1.3–1.6 GB of wired weights, but conditioning loads a 5 GB Qwen3-VL file in a separate worker. Try `--size 512 --max-vram 1`; expect pressure. |
| iPhone, iPad | Not supported. The build is macOS-only. |
| Intel Macs, non-Apple GPUs | Not supported. |

## Usage

```sh
qwen=target/release/qwen-omni-metal
"$qwen" generate -p 'A red sailboat crossing a calm turquoise bay' --out sailboat.png
"$qwen" generate -p '...' --size 512 --out small.png          # square 512x512, about 4x faster
"$qwen" generate -p '...' --width 768 --height 512            # multiples of 32
"$qwen" generate -p '...' --preset turbo8                     # turbo4 (default), turbo8, quality35
"$qwen" edit --reference sailboat.png -p 'Make the sail yellow' --out edited.png
```

- `--size PX` conflicts with `--width/--height`. Sizes must be multiples of 32 between 32 and 2048.
- `turbo4` and `turbo8` use the matching ChatR LoRA, Euler sampling and CFG 1. `quality35` uses ER-SDE with CFG 5 and two predictions per step. Defaults: `turbo4`, 1024×1024, seed 42.
- `--png16` writes 16-bit RGBA. `--full-vae` uses the full decoder. `--tiny-vae PATH` selects another TAEQI2.1 checkpoint. Editing encodes the reference with the full VAE.
- Conditioning is cached as FP16 under `.cache/embeds`; `--no-cache` bypasses it.
- Workers are the default isolation, because the Metal driver retained more than 200 MiB after a VAE context closed. `--isolation in-process` is for measurements.
- `bake-lora` merges a LoRA into a GGUF (`inspect-gguf` lists tensors). The runtime LoRA path stays the default: baking saved 3.5 s but showed visible artifacts on one sample.

### Backend and memory controls

| Setting | Effect |
| --- | --- |
| `QWEN_DIT_BACKEND=sdcpp` | Use the ggml DiT instead of the Rust + Metal engine. |
| `--max-vram GIB` | Weight budget for streaming (two groups alive at once). |
| `QWEN_DIT_GROUP=N` | Blocks per weight group; `32` keeps all weights resident. Default 2. |
| `QWEN_DIT_SKIP_PV=0` | Disable skipping of small P·V blocks in attention (default threshold 11). |
| `QWEN_DIT_ATTENTION=ggml` | Use ggml's flash attention for the ggml path. |
| `QWEN_VAE_ATTENTION=on` | Opt-in fused kernel for full-VAE attention. |
| `QWEN_SIGMAS=a,b,...,0` | Override the sigma schedule (experiments). |
| `QWEN_DIT_PROFILE=1` | Print GPU milliseconds per command buffer. |
| `QWEN_DEBUG_ONESTEP=PATH` | Run one step from fixed noise and write `PATH.native.f32` or `PATH.ggml.f32`. |
| `QWEN_DEBUG_DUMP=DIR` | Dump native-engine activations. |
| `QWEN_DEBUG_BLOCKDELTA=1` | Report how much block residuals change between steps (use with `QWEN_DIT_GROUP=1`). |

## What was optimized, and how much

| Change | Effect (measured) |
| --- | --- |
| DiT moved from the ggml graph to a Rust + Metal engine with its own command-buffer scheduling | 17–27% less time at 1024²; not split further per kernel |
| Flash attention for head width 128 (queries in registers, K/V tiles shared by four SIMD groups, P·V skipping) | 72.0 → 51.5 ms per call (a ggml-overlay variant: 64.5 ms) |
| Quantized GEMM with LoRA applied in the epilogue; fused SwiGLU | GEMM 5.75 TFLOPS against 5.1 for ggml's `mul_mm`; at the hardware limit |
| Per-block weight windows streamed in groups (`madvise` prefetch, release after use) | Wired memory +5.3 → +1.6 GB, time unchanged, output bit-identical |
| Tiny VAE (TAEQI2.1) as default decoder | Decode 9.4 → 0.5 s; PSNR 34 dB against the full VAE |
| `--size` for square outputs | 512² takes about a quarter of the time of 1024² |

The engine-level gain was not broken down by kernel. A race condition in the LayerNorm reduction (the cause of garbage output on about 16% of tokens) and a window-lookup bug in the streaming path (flat images) were found and fixed with end-to-end image checks; both are the reason the bit-equality and non-flat checks in `scripts/eval512_b.sh` exist.

## How it works

- **Weights:** the GGUF is memory-mapped and exposed to Metal as zero-copy buffer windows, one per transformer block. Windows are rounded to whole pages, so lookup picks the window with the most bytes left after a tensor's offset.
- **Streaming:** each denoising step is several command buffers, each holding a group of blocks. The next group is prefetched with `madvise`, and a finished group is released when its command buffer completes.
- **Kernels** (`shaders/`): Q4_K/Q6_K GEMM with fused dynamic-LoRA epilogue, fused SwiGLU, flash attention with P·V skipping, and fused LayerNorm/modulation/RoPE. Activations are FP16 with FP32 accumulation.
- **Sampler:** Euler (turbo) and ER-SDE (quality35) with a Philox RNG.

## Build and download

Use arm64 macOS with Xcode and its Metal toolchain, Rust, CMake and Ninja, and at least 25 GB of disk.

```sh
brew install cmake ninja
uv tool install huggingface_hub
git submodule update --init vendor/stable-diffusion.cpp
git -C vendor/stable-diffusion.cpp submodule update --init ggml
scripts/models.sh download
cargo build --release
```

`scripts/models.tsv` pins each weight's revision, size and SHA-256. Pass another path to `scripts/models.sh download PATH` and use `--model-dir PATH` for generation. The model weights, LoRAs and VAE are downloaded from their own repositories under their own licenses; check them before any use beyond research.

## Verify

```sh
cargo test --release
cargo run --release -- bench-kernels --dit models/qwen-image-2.1-step90000-Q4_K_M.gguf
scripts/eval512.sh         # 12 prompts x 2 seeds x 5 configs at 512x512 (about 25 min)
scripts/eval512_b.sh       # chunking bit-equality, interleaved timing, wired memory
scripts/eval512_c.sh       # memory pressure, edit, non-square, quality35
python3 scripts/make_report512.py
```

The 512² scripts write images, CSVs and an HTML report of numbers under `benchmarks/eval512/` (not tracked).

## Earlier baseline (ggml path)

Measured before the Rust DiT: 1024×1024, four Euler steps, CFG 1.

| Run | Wall time | Peak footprint | System swapouts |
| --- | ---: | ---: | ---: |
| Upstream `sd-cli` baseline | 90.5 s | 1.31 GB | 276,172 |
| Generate, cached dynamic LoRA | 75.7 s | 1.24 GB | 55,296 |
| Edit, cached dynamic LoRA | 82.9 s | 1.66 GB | 50,847 |

The 6 GB footprint limit passed. The 25 s cold / 18 s cached latency target did not.

## License

The code in this repository is released under the [MIT License](LICENSE). It builds on `stable-diffusion.cpp` and ggml (both MIT, pulled in as a submodule and overlaid at build time); the Metal overlay in `vendor/flash-attention/` plugs into ggml's Metal backend and follows its conventions, so check ggml's license terms if you reuse it separately. Model weights, LoRAs and the VAE are not part of this repository. They are downloaded from their own repositories under their own licenses (for example the Qwen research license), so check those before any use beyond research.
