# InferenceEngineARC (`iearc_server`)

**English** | **[Italiano](README.it.md)**

A minimal, modular, high-performance **C++20 / SYCL (Intel oneAPI)** LLM inference engine and local OpenAI-compatible HTTP/SSE server built from scratch for **Intel Arc Xe2 / Panther Lake integrated GPUs** with unified memory, optimized for **Qwen 3-Coder (`qwen3moe`)**, **Qwen 3.5**, **Qwen 4 (`qwen4exp`)**, and **Gemma 4 (`gemma4`)** model families and local coding agents (**OpenCode** & **Pi Coding Agent**).

---

## Key Features

- **Native Intel Arc SYCL Kernels (Level Zero + AOT `ptl-h`)**
  - Hardware **XMX / DPAS (`joint_matrix`)** prefill GEMM (`Q4_ARC_G32`, `Q4_ARC_G128`, `Q8_ARC_G32`).
  - Coalesced **SIMD16** decode GEMV (`Q4_ARC` + vectorized Split-K/multi-row `Q8_ARC_G32`) + small-batch (`M = 2..8`) speculative verification GEMV reading weights from DRAM once.
  - Fused SLM kernels: `RMSNorm + Q4 GEMV`, `RMSNorm + Dual Gate/Up + SwiGLU`, fused `Q8_ARC_G32` Shared Expert `Gate/Up + SwiGLU`, `Per-Head RMSNorm + Partial NeoX / 3D IMRoPE + FP16 KV Cache Write`, **Head-Sharing Split-KV FlashDecoding** (`M = 1`), and fused **Gated DeltaNet** (`128×128` recurrent state in Xe2 GRF registers).
  - Every GPU kernel is verified against an FP32 CPU reference via **CTest (`11/11` test suites)**.
- **Full Gemma 4 (`gemma4`, e.g. `Gemma-4 26B-A4B IT QAT`) Support**
  - **Lossless Q4_0 → `Q4_ARC_G32` SoA repack** (`0.0` quantization loss, `13.27 GiB` — **100% resident in GPU VRAM** at 32K context + Prefix Cache = `14.92 GiB`, zero CPU spillover!).
  - **Heterogeneous SWA / Global Attention**: 25 Sliding-Window layers (`W=1024` circular ring-buffer KV, 8 KV heads × 256d) + 5 Global layers (2 KV heads × **512d**, shared `V=K` before norm, proportional NeoX RoPE via `rope_freqs`, weightless V-RMSNorm, `scale=1.0`) + **512d 2-stage Split-KV FlashDecoding**.
  - **Dual Parallel GeGLU FFN**: Shared dense GeGLU MLP + `128×8` MoE GeGLU with `ffn_gate_inp.scale`, `ffn_down_exps.scale`, `layer_output_scale`, and final logit soft-capping (`30.0 * tanh(x / 30.0)`).
  - **Native Gemma 4 SPM-BPE Tokenizer, Chat Template & DSL Tool-Calling Parser** (`<|channel>thought\n...<channel|>`, `<|tool_call>call:name{k:<|"|>v<|"|>}<tool_call|>`, automatic `<turn|>` / `<|tool_response>` stop handling).
- **Full Qwen3-Coder (`qwen3moe`, e.g. `Qwen3-Coder-30B-A3B-Instruct`) Support**
  - 48 pure Full-GQA layers (`32 Q / 4 KV × 128d`, QK-Norm + full NeoX RoPE) + pure `128×8` SwiGLU MoE (`3.3B` active params) packed in `q4_g128_hq` (`15.76 GiB`, Attention + LM Head in 8-bit `Q8_ARC_G32`).
  - Official non-thinking Instruct template + XML `<tools><function>` schema & `<tool_call><function=...>` streaming parser for zero-latency agentic coding.
- **Full Qwen 4 (`qwen4exp`) & Qwen 3.5 Support**
  - **4-stream mHC Hyper-Connections** (`hc=4, low_rank=256`).
  - **Zero-VRAM PLE / Engram sidecar** (`model/ple_sidecar.*`): Win32 `mmap` + `PrefetchVirtualMemory()` parallel NVMe prefetch over `10.7 GiB` `IQ4_NL` n-gram tables with `0 B` GPU VRAM overhead.
  - **QSA Sparse Attention Indexer (`top_k = 2048`, `kpool = 4`)**: 4-head ReLU Lightning Indexer + zero-UB 4-pass 8-bit SLM radix-select + sparse Split-KV FlashDecoding for long contexts (`> 2048` up to `16K+`), with zero-overhead dense fast path below `2048`.
  - **Zero-WDDM-VRAM Hybrid MoE (`256×8`)**: Keeps up to `~15 GiB` of weights in USM Device memory (strictly respecting Windows WDDM's `16.39 GiB` GPU residency cap on 32 GB laptops), spilling `token_embd` and overflow MoE layers to zero-copy `mmap` executed by a persistent spin-wait AVX2 CPU thread pool.
- **Mixed-Precision `.q4arc` Offline Packer (`tools/packer/gguf_to_q4arc.py`)**
  - 64-byte aligned Structure-of-Arrays (SoA) binary format with embedded tokenizer.
  - **`q4_g128_hq` mode** (recommended for `UD-Q4_K_XL` MoE models): `token_embd` in `FP16` mmap (`0 B` VRAM), all sensitive non-MoE layers (`hc_*`, DeltaNet, Full Attention, Shared Experts, PLE, Indexer, LM Head) in lossless 8-bit **`Q8_ARC_G32`** (`~0.2%` rel. L2 error), and 256 routed MoE experts in **`Q4_ARC_G128`**.
  - Supports GGUF `F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`, `IQ4_NL`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`.
- **Multimodal Vision (`vision/` for `mmproj-F16.gguf`)**
  - Windows WIC PNG/JPEG/BMP/GIF/WebP decoder (zero external image dependencies).
  - Zero-permanent-VRAM `mmap` ViT encoder streaming 27 ViT layers + `qwen3vl_merger` through a single reusable `40.5 MiB` GPU staging buffer + exact **3D Interleaved M-RoPE (`pos_t, pos_h, pos_w`)**.
  - Full OpenAI `image_url` (`data:image/...;base64,...` and `file://`) support in `/v1/chat/completions`.
- **Local OpenAI-Compatible Server for OpenCode & Pi Coding Agent**
  - Endpoints: `GET /health`, `GET /v1/models`, `POST /v1/chat/completions` (streaming SSE & non-streaming).
  - Incremental parser separating `content`, `reasoning_content` (`<think>...</think>`), and XML `<tool_call>` function calls.
  - **GPU `PrefixStateCache`** (snapshots KV + DeltaNet + PLE + QSA states for instant multi-turn coding agent prefills).
  - **Lossless N-Gram Prompt-Lookup Speculative Decoding** with full recurrent/PLE checkpoint rollback.
  - **Automatic On-Demand Model Hot-Swap (`--models-dir`)**: Switching models in OpenCode or Pi automatically unloads VRAM cleanly (`0 B` leak), reloads the requested `.q4arc` (auto-mounting Qwen 4 PLE & Vision if present), pulses SSE `: keepalive` to prevent client timeouts, and updates the TUI live.
  - **Strata-Style Real-Time Console TUI (`--tui`)**: Live speed/BW/VRAM/TTFT/CPU/RAM/Speculative/Cache sparklines, `Recent requests` table, 4 views (`1-4`), `Space` freeze, `t` theme toggle (`Strata Lime` / `Arc Cyan`), and `q` graceful quit.
  - Cooperative client disconnect / abort detection.

---

## Verified Benchmarks (Intel Arc B390 / Core Ultra X7 358H / 32 GB Unified RAM)

| Model | Quantization | Prefill | Decode (Standard) | Decode (Speculative) | Peak USM |
|---|---|---:|---:|---:|---:|
| `Qwen3.5-9B` | `Q4_ARC_G32` | — | **31.49 tok/s** | — | 5.2 GiB |
| `Qwen3.5-35B-A3B` (MoE 256×8) | `Q4_ARC_G128` | 180.4 tok/s | **36.95 tok/s** | **44.15 tok/s** | 15.34 GiB |
| `Qwen4-35B-A3B` (`qwen4exp` + PLE + QSA) | `q4_g128` | 151.3 tok/s | **33.14 tok/s** | **46.30 tok/s** | 15.56 GiB |
| `Qwen4-35B-A3B` (`qwen4exp` + PLE + QSA) | **`q4_g128_hq`** (`Q8_ARC_G32` sensitive, CLI 4K) | 136.8 tok/s | **23.43 tok/s** | **35.40 tok/s** (`108.3 GB/s`) | 15.72–15.97 GiB |
| `Qwen4-35B-A3B` (`iearc_server` 16K + PLE + Vision) | **`q4_g128_hq`** (`Q8_ARC_G32` sensitive) | — | **22.12 tok/s** | **28.46 tok/s** (cached code) | < 15.9 GiB |
| `Gemma-4 26B-A4B IT QAT` (`gemma4` SWA+Global 32K) | **`Q4_ARC_G32`** (lossless `Q4_0`, 100% GPU) | 91.4 tok/s | **23.45 tok/s** | **25.21 tok/s** (`55.2 GB/s`) | 13.56 GiB (4K) / 14.92 GiB (32K+PC) |

---

## Repository Structure

```text
core/        DeviceContext (Level Zero), USM allocator, MemoryTracker, TensorView (Q4/Q8/FP16/F32)
kernels/     SYCL GPU kernels (XMX/DPAS GEMM, SIMD16 GEMV, GQA/QSA FlashDecoding, DeltaNet, MoE, Qwen4 mHC/PLE) + CPU FP32 ref
model/       .q4arc mmap loader, GPT-2 BPE tokenizer, PLE sidecar mmap reader, Qwen 3.5 / Qwen 4 hybrid graph
vision/      mmproj-F16.gguf streaming ViT encoder (WIC image decoder, 2D Vision RoPE, bidirectional attn, qwen3vl_merger)
runtime/     HybridSequenceState (KV + DeltaNet + PLE + QSA), PrefixStateCache, SpecCheckpointBuffer, N-Gram drafter, Sampler
server/      Lightweight WinSock HTTP/SSE OpenAI server, Qwen 3.5/4 ChatML & tool template, incremental stream parser
cli/         iearc_cli (benchmark/CLI + --image), iearc_server (OpenAI API server), sycl_device_check
tools/       Offline GGUF -> .q4arc packer (gguf_to_q4arc.py, iq_tables.py)
tests/       11 CTest GPU-vs-CPU FP32 numerical verification suites
scripts/     Interactive launcher (start_iearc_server.bat) + 1-click Windows launchers
```

---

## Prerequisites (Windows)

- **GPU**: Intel Arc (Xe2 / Panther Lake / Lunar Lake / Battlemage) with up-to-date Intel Graphics Driver (Level Zero).
- **Build tools**:
  - Visual Studio 2022 / 2026 C++ Desktop workload (`vcvars64.bat`)
  - **Intel oneAPI Base Toolkit** (`icx` / `icpx` DPC++ compiler & Level Zero runtime)
  - CMake ≥ 3.25 & Ninja
- **Offline packer**: Python 3.10+ with `numpy` (or `uv`).

---

## Build & Test

Initialize Visual Studio + oneAPI in a `cmd.exe` shell:

```bat
call "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat"
call "C:\Program Files (x86)\Intel\oneAPI\setvars.bat"
```

### 1. Release Build & Unit Tests (CTest 11/11)
```bat
cmake --preset windows-sycl-release
cmake --build --preset windows-sycl-release
ctest --test-dir build\windows-sycl-release --output-on-failure
```

### 2. AOT Native Build for Intel Arc B390 (`ptl-h` — Recommended for Production)
Eliminates cold Level Zero JIT compilation and enables full hardware optimizations:
```bat
cmake --preset windows-sycl-release-aot
cmake --build --preset windows-sycl-release-aot --target iearc_cli iearc_server
```
*(To target a different Intel Arc GPU, adjust `-device ptl-h` in `CMakePresets.json`.)*

---

## Converting Models from GGUF to `.q4arc`

### Qwen4-35B-A3B (`UD-Q4_K_XL` — Recommended Mixed-Precision HQ)
Download `Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf`, `00002-of-00002.gguf` (PLE sidecar), and optionally `mmproj-F16.gguf` (Vision), then pack split 1:
```bat
uv run --with numpy python tools\packer\gguf_to_q4arc.py ^
  --input path\to\Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf ^
  --output models\qwen4-35b-a3b.q4arc ^
  --mode q4_g128_hq ^
  --skip-mtp
```
*(Split `00002-of-00002.gguf` is mounted directly via zero-VRAM `--ple-gguf` at runtime — no packing required!)*

### Gemma-4 26B-A4B IT QAT (`UD-Q4_K_XL` — Lossless `Q4_0 -> Q4_ARC_G32`)
```bat
uv run --with numpy python tools\packer\gguf_to_q4arc.py ^
  --input path\to\gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf ^
  --output models\gemma4-26b-a4b.q4arc ^
  --mode q4_g32
```

### Qwen3-Coder-30B-A3B-Instruct (`Q4_K_M` — Mixed-Precision HQ `q4_g128_hq`)
```bat
uv run --with numpy python tools\packer\gguf_to_q4arc.py ^
  --input path\to\Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf ^
  --output models\qwen3-coder-30b-a3b.q4arc ^
  --mode q4_g128_hq
```

### Qwen3.5-35B-A3B or Qwen3.5-9B
```bat
uv run --with numpy python tools\packer\gguf_to_q4arc.py ^
  --input path\to\Qwen3.5-35B-A3B-Q4_K_M.gguf ^
  --output models\qwen35-35b-a3b.q4arc ^
  --mode q4_g128
```

---

## Running the Server & CLI

### Start Local OpenAI Server (Interactive Selector or 1-Click)
```bat
scripts\start_iearc_server.bat
```
Or 1-click launchers (`scripts\start_gemma4_server.bat`, `scripts\start_qwen4_server.bat`, `scripts\start_qwen4_fable5_server.bat`):
```bat
build\windows-sycl-release-aot\iearc_server.exe ^
  --model models\qwen4-35b-a3b.q4arc ^
  --ple-gguf path\to\Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf ^
  --mmproj path\to\mmproj-F16.gguf ^
  --model-id qwen4-35b-a3b ^
  --host 127.0.0.1 --port 8080 --max-seq 32768 --max-tokens 16384 --chunk 128
```
*(Optional default sampling/prompt flags when omitted by the client: `--temp`, `--top-p`, `--top-k`, `--min-p`, `--repeat-penalty`, `--presence-penalty`, `--system`, `--no-think`.)*

### Quick CLI & Multimodal Vision Test
```bat
build\windows-sycl-release-aot\iearc_cli.exe ^
  --model models\qwen4-35b-a3b.q4arc ^
  --ple-gguf path\to\Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf ^
  --mmproj path\to\mmproj-F16.gguf ^
  --image screenshot.png ^
  --prompt "Describe the contents of this screenshot." ^
  --speculative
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
      "name": "InferenceEngineARC (Intel Arc B390)",
      "options": {
        "baseURL": "http://127.0.0.1:8080/v1",
        "apiKey": "iearc-local"
      },
      "models": {
        "qwen4-35b-a3b": {
          "name": "Qwen4-35B-A3B (Intel Arc SYCL)",
          "modalities": { "input": ["text", "image"], "output": ["text"] },
          "limit": { "context": 32768, "output": 16384 }
        }
      }
    }
  }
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
          "name": "Qwen4-35B-A3B (InferenceEngineARC SYCL)",
          "reasoning": true,
          "input": ["text", "image"],
          "contextWindow": 32768,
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
