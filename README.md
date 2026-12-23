<p align="center">
  <img src="assets/archie-logo.png" alt="ARChIE — Intel Arc Inference Engine" width="720" />
</p>

# ARChIE (`ARC` + `h` + `IE` — Intel Arc Inference Engine)

**English** | **[Italiano](README.it.md)**

**ARChIE** (*Intel **ARC** **I**nference **E**ngine*) is a minimal, modular, high-performance **C++20 / SYCL (Intel oneAPI)** LLM inference engine and local OpenAI-compatible HTTP/SSE server built from scratch for **Intel Arc Xe2 / Panther Lake integrated GPUs** with unified memory.

Designed to run modern MoE and hybrid models (**Qwen 4 `qwen4exp`**, **Gemma 4 `gemma4`**, **Nemotron-3-Nano `nemotron_h_moe` Mamba-2**, **GLM-4.7-Flash `deepseek2` MLA**, **GPT-OSS `gpt-oss`**, **Qwen3-Coder `qwen3moe`**, and **Qwen 3.5**) at peak LPDDR5X efficiency for local coding agents (**OpenCode** & **Pi Coding Agent**).

---

## Key Features

- **Native Intel Arc SYCL Kernels (Level Zero Immediate Command Lists + AOT `ptl-h`)**
  - Hardware **XMX / DPAS (`joint_matrix` 8×16×16)** prefill GEMM and **Expert-Grouped MoE Prefill & Speculative Verify (`M >= 4`)** (`Q4_ARC_G32`, `Q4_ARC_G128`, `Q8_ARC_G32`) — up to **3.34× faster TTFT**.
  - Coalesced **SIMD16** decode GEMV (`Q4_ARC` + vectorized multi-row `Q8_ARC_G32`) + GPU **128-bin Histogram Top-K / Argmax Sampler** (`< 0.15 ms/tok`, zero CPU vocab scan).
  - Fused SLM kernels: `RMSNorm + QKV`, `RMSNorm + Dual Gate/Up + SwiGLU/GeGLU`, fused Qwen 4 `mHC` (`Down+Split+SiLU` & `Up+PreGate+Mean`), `Per-Head RMSNorm + Partial NeoX / 3D IMRoPE + FP16 KV Cache Write`, **Multi-Head Latent Attention (MLA)** (`Q` absorption, interleaved `NORM` RoPE, single-buffer latent KV cache, MQA Split-KV FlashDecode & `V` expansion), **Mamba-2 SSM** (GRF-resident SIMD16 recurrent scan + Conv1D + Grouped RMSNorm + 2-matrix `ReLU²` MoE), **Head-Sharing Split-KV FlashDecoding** (`M = 1`), and fused **Gated DeltaNet** (`128×128` recurrent state in Xe2 GRF registers).
  - Every GPU kernel is numerically verified against an FP32 CPU reference via **CTest (`14/14` test suites)**.
- **Strata-Style Dynamic GPU Expert Cache (`model/gpu_expert_cache.hpp`)**
  - O(1) LRU expert pool in USM Device VRAM + pinned `USM Host` staging + 4-thread parallel copy + single-launch `uint4` GPU scatter-upload kernel.
  - Runs **`18.78 GiB` Qwen 4 35B-A3B** cleanly inside Windows WDDM's **`16.39 GiB`** GPU cap with **0% CPU compute** and **95–100%** steady-state LRU hit rate.
- **Native Multi-Token Prediction (MTP) Speculative Decoding**
  - **Gemma 4 Assistant MTP (`model/gemma4_mtp.*`)**: loads `mtp-gemma-4-26B-A4B-it-Q4_0.gguf` directly into `225 MiB` VRAM, shares target KV layers (`blk.28` / `blk.29`, `0 B` extra KV VRAM) → **up to `42.12 tok/s` (`92.22 GB/s`, `+72.6%`)** with `84.7%` acceptance.
  - **Qwen 4 Native `blk.40` MTP (`model/qwen4_mtp.*`)**: loads `.q4mtp` sidecar (`55.6 MiB` dense Device VRAM + `396 MiB` MoE experts shared via `GpuExpertCache` LRU at `0 B` extra MoE VRAM) → **up to `21.63 tok/s` (`66.17 GB/s`, `+50.4%`)** with `68–78%` acceptance, lossless bit-exact parity.
  - Auto-detected on startup and model hot-swap with zero configuration.
- **Dual-Slot Full Conversation Prefix Cache (`runtime/kv_state.*`, `0 B` extra VRAM)**
  - **Primary VRAM Slot**: snapshots the entire growing conversation (`conversation_prefix` right before the trailing assistant prompt) so multi-turn OpenCode/Pi tool-use loops skip **95–99% of prefill** (~2–4 ms restore; pure-attention models like Qwen3-Coder also support partial LCP restore).
  - **Secondary Host RAM Slot (`0 B` VRAM)**: keeps the stable system + tools prompt (~5K tokens) cached even when starting a brand-new chat session.
  - Full dual-slot synchronization with `Qwen4MtpDrafter` KV cache.
- **Supported Architectures**
  - **Gemma 4 (`gemma4`)**: lossless `Q4_0 → Q4_ARC_G32` (`13.27 GiB`, 100% GPU), 25 SWA (`W=1024`) + 5 Global (`512d`, shared `V=K`, proportional RoPE), dual parallel GeGLU + `128×8` MoE, native SPM-BPE & DSL tool-calling parser.
  - **GPT-OSS (`gpt-oss`)**: native `MXFP4` / `Q5_0` GGUF packer → `Q4_ARC_G32` + `Q8_ARC_G32` (`11.25 GiB` VRAM, 100% GPU-resident with >4.3 GiB free at 32K context!), 24 alternating SWA (`W=128`) / Global layers with learned per-head **Attention Sinks**, **YaRN RoPE** (`factor=32, mscale=1.3466`), biased `32×4` Top-4→Softmax MoE with clamped OpenAI SwiGLU, and full **Harmony** chat/tool template & streaming parser (`analysis` / `commentary` / `final`).
  - **GLM-4.7-Flash (`deepseek2`)**: 47-layer **Multi-Head Latent Attention (MLA)** (`q_lora_rank=768, kv_lora_rank=512`, interleaved `NORM` RoPE, single-buffer FP16 KV cache using only `846 MiB` @ 16K / `1.65 GiB` @ 32K), 1 leading dense FFN + 46 Sigmoid-bias (`exp_probs_b`, `scale=1.8`) `64×4` MoE layers + Shared Expert with automatic Strata `GpuExpertCache` LRU (`0%` CPU compute), and native GLM-4.7 `<think>` / `<arg_key>` XML tool parser.
  - **Nemotron-3-Nano (`nemotron_h_moe`)**: 52-layer hybrid **Mamba-2 SSM** (23 GRF-resident Mamba-2 layers) + **23 two-matrix `ReLU²` MoE `128×6`** layers (`Q5_1` packer + Sigmoid-bias `scale=2.5` + `ReLU²` Shared Expert + gate-free Strata `GpuExpertCache` LRU) + **only 6 NoPE GQA Attention layers** (`431 MiB` total state at **64K context**!), plus native Nemotron `<think>` / `<tool_call>` XML schema.
  - **Qwen 4 (`qwen4exp`)**: 4-stream `mHC`, zero-VRAM Win32 `mmap` **PLE / Engram** (`10.7 GiB` `IQ4_NL`), **QSA Sparse Attention** (`top_k=2048, kpool=4`), `256×8` MoE + Shared Expert, multimodal **Vision** (`mmproj-F16.gguf` streaming ViT + 3D M-RoPE).
  - **Qwen3-Coder (`qwen3moe`)**: 48 Full-GQA layers + `128×8` SwiGLU MoE, XML `<tools>` / `<tool_call>` parser.
  - **Qwen 3.5 (`qwen35` / `qwen35moe`)**: dense & MoE hybrid DeltaNet + GQA.
- **Local OpenAI Server + Real-Time Console TUI (`--tui`)**
  - Endpoints: `GET /health` (with live VRAM & `last_error`), `GET /v1/models`, `POST /v1/chat/completions` (SSE streaming with `: keepalive`, `reasoning_effort` `off`/`low`/`medium`/`high`, tool calls, Vision `image_url`, cooperative abort).
  - **Automatic On-Demand Model Hot-Swap (`--models-dir`)**: seamlessly swaps models when changed in OpenCode or Pi (`0 B` VRAM leak).
  - **Strata-Style Live Console TUI**: Speed, BW, VRAM, TTFT, CPU, RAM, MTP/Speculative & GPU Expert Cache sparklines, `Recent requests` table, 4 views (`1-4`), `Space` freeze, `c` clear, `t` theme (`Strata Lime` / `Arc Cyan`), `q` quit.

---

## Verified Benchmarks (Intel Arc B390 / Core Ultra X7 358H / 32 GB Unified RAM)

| Model | Configuration | Prefill (Coding Prompt) | Decode (Standard) | Decode (Native MTP + `M>=4` Grouped) | Eff. Memory BW |
|---|---|---:|---:|---:|---:|
| **`Gemma-4 26B-A4B IT QAT`** | `Q4_ARC_G32` (100% GPU) + MTP `Q4_0` | **302.5 tok/s** (`3.34×`) | 24.41 tok/s | **32.6 – 42.12 tok/s** (`+72.6%`) | **92.22 GB/s** |
| **`Qwen4-35B-A3B`** (`18.78 GiB` + PLE) | `q4_g128_hq` + GPU Expert Cache + MTP `blk.40` | **197.5 tok/s** (`1.84×`) | 14.38 – 16.77 tok/s | **19.94 – 21.63 tok/s** (`+50.4%`) | **66.17 GB/s** |
| **`Qwen3-Coder-30B-A3B`** | `q4_g128_hq` (100% GPU) | **232.2 tok/s** (`3.01×`) | **~26 tok/s** | N-Gram Speculative | ~60 GB/s |
| **`GPT-OSS-20B`** (`11.25 GiB` VRAM) | `q4_g128_hq` (`Q4_ARC_G32` MoE, 100% GPU) | **200.0 tok/s** | **22.58 tok/s** | N-Gram Speculative | **60.35 GB/s** |
| **`GLM-4.7-Flash`** (`15.78 GiB` MLA) | `q4_g128_hq` + Single-Buf MLA KV + GPU Expert Cache | 67.9 tok/s | **17.00 – 17.92 tok/s** | N-Gram Speculative | **51.48 GB/s** |
| **`Nemotron-3-Nano-30B-A3B`** (`17.91 GiB` @ **64K**) | `q4_g128_hq` (`Q4_ARC_G32` 2-Mat MoE) + Mamba-2 + GPU Cache | 63.3 tok/s | **18.02 tok/s** | N-Gram Speculative | **49.87 GB/s** |
| **`Qwen3.5-35B-A3B`** | `Q4_ARC_G128` | 180.4 tok/s | **36.95 tok/s** | **44.15 tok/s** (N-Gram) | ~88 GB/s |
| **`Qwen3.5-9B`** | `Q4_ARC_G32` | — | **31.49 tok/s** | — | ~165 GB/s* |

---

## Repository Structure

```text
core/        DeviceContext (Level Zero Immediate CL), USM allocator, MemoryTracker, TensorView (Q4/Q8/FP16/F32)
kernels/     SYCL GPU kernels (XMX/DPAS GEMM & Grouped MoE, SIMD16 GEMV, GQA/QSA/MLA FlashDecoding, Mamba-2, DeltaNet, mHC/PLE, GPU Top-K Sampler)
model/       .q4arc mmap loader, GpuExpertCache LRU, Gemma4MtpDrafter, Qwen4MtpDrafter, PLE sidecar, BPE/SPM tokenizer
vision/      mmproj-F16.gguf streaming ViT encoder (Windows WIC decoder, 2D Vision RoPE, qwen3vl_merger)
runtime/     HybridSequenceState, Dual-Slot PrefixStateCache (VRAM + Host), SpecCheckpointBuffer, N-Gram drafter, Sampler
server/      WinSock HTTP/SSE OpenAI server, ChatML/Gemma4/Harmony/GLM-4.7/Nemotron templates, incremental stream parser, ARChIE Live TUI
cli/         iearc_cli (benchmark/CLI + --mtp + --image), iearc_server (ARChIE OpenAI API server), sycl_device_check
tools/       Offline GGUF -> .q4arc / .q4mtp packer (gguf_to_q4arc.py, iq_tables.py)
tests/       14 CTest GPU-vs-CPU FP32 numerical & runtime verification suites
scripts/     Interactive ARChIE launcher (start_archie.bat) + 1-click Windows launchers
```

---

## Prerequisites & Build (Windows)

- **GPU**: Intel Arc (Xe2 / Panther Lake / Lunar Lake / Battlemage) with up-to-date Intel Graphics Driver (Level Zero).
- **Toolchain**: Visual Studio 2022/2026 C++ Desktop (`vcvars64.bat`), **Intel oneAPI Base Toolkit** (`icx` / `icpx`), CMake ≥ 3.25, Ninja, Python 3.10+ (`numpy` or `uv`).

```bat
call "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat"
call "C:\Program Files (x86)\Intel\oneAPI\setvars.bat"

:: 1. Release Build + CTest (14/14 suites)
cmake --preset windows-sycl-release
cmake --build --preset windows-sycl-release
ctest --test-dir build\windows-sycl-release --output-on-failure

:: 2. AOT Native Build for Intel Arc B390 (ptl-h — Recommended)
cmake --preset windows-sycl-release-aot
cmake --build --preset windows-sycl-release-aot --target iearc_cli iearc_server
```
*(To target a different Intel Arc GPU, adjust `-device ptl-h` in `CMakePresets.json`.)*

---

## Converting Models from GGUF

### Qwen4-35B-A3B (`UD-Q4_K_XL` + Native MTP `blk.40`)
```bat
:: Main model (mixed-precision HQ: Q8_ARC_G32 sensitive layers + Q4_ARC_G128 MoE experts)
uv run --with numpy python tools\packer\gguf_to_q4arc.py ^
  --input path\to\Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf ^
  --output models\qwen4-35b-a3b.q4arc --mode q4_g128_hq --skip-mtp

:: Optional Native MTP blk.40 sidecar (auto-detected by ARChIE server!)
uv run --with numpy python tools\packer\gguf_to_q4arc.py ^
  --input path\to\Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf ^
  --output models\qwen4-35b-a3b.q4mtp --mode q4_g128_hq --no-tokenizer --only-mtp
```
*(Split `00002-of-00002.gguf` is mounted directly via zero-VRAM `--ple-gguf` at runtime.)*

### Gemma-4 26B-A4B IT QAT (`UD-Q4_K_XL` — Lossless `Q4_0 -> Q4_ARC_G32`)
```bat
uv run --with numpy python tools\packer\gguf_to_q4arc.py ^
  --input path\to\gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf ^
  --output models\gemma4-26b-a4b.q4arc --mode q4_g32
```
*(Place `mtp-gemma-4-26B-A4B-it-Q4_0.gguf` alongside the GGUF or in `models\` and ARChIE auto-loads it!)*

### Qwen3-Coder-30B-A3B-Instruct (`Q4_K_M`)
```bat
uv run --with numpy python tools\packer\gguf_to_q4arc.py ^
  --input path\to\Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf ^
  --output models\qwen3-coder-30b-a3b.q4arc --mode q4_g128_hq
```

### GPT-OSS-20B (`UD-Q4_K_XL` / `MXFP4` + `Q5_0`)
```bat
uv run --with numpy python tools\packer\gguf_to_q4arc.py ^
  --input path\to\gpt-oss-20b-UD-Q4_K_XL.gguf ^
  --output models\gpt-oss-20b.q4arc --mode q4_g128_hq
```

### GLM-4.7-Flash (`UD-Q4_K_XL` — DeepSeek2 MLA + Sigmoid MoE)
```bat
uv run --with numpy python tools\packer\gguf_to_q4arc.py ^
  --input path\to\GLM-4.7-Flash-UD-Q4_K_XL.gguf ^
  --output models\glm-4.7-flash.q4arc --mode q4_g128_hq
```

### Nemotron-3-Nano-30B-A3B (`UD-Q4_K_XL` — Mamba-2 + NoPE GQA + `ReLU²` MoE)
```bat
uv run --with numpy python tools\packer\gguf_to_q4arc.py ^
  --input path\to\Nemotron-3-Nano-30B-A3B-UD-Q4_K_XL.gguf ^
  --output models\nemotron-3-nano-30b.q4arc --mode q4_g128_hq
```

---

## Running ARChIE

### Interactive Launcher (Recommended)
```bat
scripts\start_archie.bat
```
*(Legacy alias `scripts\start_iearc_server.bat` delegates directly to `start_archie.bat`.)*

### Direct CLI Benchmark (with Native MTP)
```bat
build\windows-sycl-release-aot\iearc_cli.exe ^
  --model models\qwen4-35b-a3b.q4arc ^
  --ple-gguf path\to\Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf ^
  --mtp models\qwen4-35b-a3b.q4mtp --mtp-draft 4 ^
  --max-seq 8192 --max-tokens 160 --temp 0.6 --prompt "Write a Python LRUCache class."
```

---

## Connecting OpenCode & Pi Coding Agent

### OpenCode (`~/.config/opencode/opencode.json`)
```json
{
  "$schema": "https://opencode.ai/config.json",
  "provider": {
    "iearc": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "ARChIE (Intel Arc B390)",
      "options": {
        "baseURL": "http://127.0.0.1:8080/v1",
        "apiKey": "iearc-local"
      },
      "models": {
        "qwen4-35b-a3b": {
          "name": "Qwen4-35B-A3B (Arc B390 SYCL)",
          "modalities": { "input": ["text", "image"], "output": ["text"] },
          "limit": { "context": 65536, "output": 16384 }
        },
        "gemma4-26b-a4b": {
          "name": "Gemma-4 26B-A4B IT QAT (Arc B390 SYCL)",
          "limit": { "context": 65536, "output": 16384 }
        }
      }
    }
  },
  "model": "iearc/qwen4-35b-a3b"
}
```

### Pi Coding Agent (`~/.pi/agent/models.json`)
```json
{
  "providers": {
    "iearc": {
      "baseUrl": "http://127.0.0.1:8080/v1",
      "api": "openai-completions",
      "apiKey": "iearc-local",
      "models": [
        {
          "id": "qwen4-35b-a3b",
          "name": "Qwen4-35B-A3B (ARChIE SYCL)",
          "reasoning": true,
          "input": ["text", "image"],
          "contextWindow": 65536,
          "maxTokens": 16384
        }
      ]
    }
  }
}
```
Launch Pi with: `pi --provider iearc --model qwen4-35b-a3b`

---

## License

MIT
