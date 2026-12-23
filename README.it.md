<p align="center">
  <img src="assets/archie-logo.png" alt="ARChIE — Intel Arc Inference Engine" width="720" />
</p>

# ARChIE (`ARC` + `h` + `IE` — Intel Arc Inference Engine)

**[English](README.md)** | **Italiano**

**ARChIE** (*Intel **ARC** **I**nference **E**ngine*) è un inference engine LLM minimale, modulare e ad alte prestazioni scritto da zero in **C++20 / SYCL (Intel oneAPI)** con server locale HTTP/SSE compatibile OpenAI, progettato specificamente per **GPU integrate Intel Arc (architettura Xe2 / Panther Lake)** con memoria unificata.

Ottimizzato per eseguire modelli MoE e ibridi moderni (**Qwen 4 `qwen4exp`**, **Gemma 4 `gemma4`**, **Nemotron-3-Nano `nemotron_h_moe` Mamba-2**, **GLM-4.7-Flash `deepseek2` MLA**, **GPT-OSS `gpt-oss`**, **Qwen3-Coder `qwen3moe`** e **Qwen 3.5**) al massimo della banda LPDDR5X per coding agent locali (**OpenCode** & **Pi Coding Agent**).

---

## Funzionalità Principali

- **Kernel SYCL nativi per Intel Arc (Level Zero Immediate Command Lists + AOT `ptl-h`)**
  - GEMM di prefill hardware **XMX / DPAS (`joint_matrix` 8×16×16)** e **Expert-Grouped MoE Prefill & Verifica Speculativa (`M >= 4`)** (`Q4_ARC_G32`, `Q4_ARC_G128`, `Q8_ARC_G32`) — fino a **3.34× più veloce sul TTFT**.
  - GEMV di decode **SIMD16** coalesced (`Q4_ARC` + `Q8_ARC_G32` vettorizzato multi-riga) + **GPU 128-bin Histogram Top-K / Argmax Sampler** (`< 0.15 ms/tok`, zero scansione CPU sul vocabolario).
  - Kernel fusi in SLM: `RMSNorm + QKV`, `RMSNorm + Dual Gate/Up + SwiGLU/GeGLU`, Qwen 4 `mHC` fuso (`Down+Split+SiLU` e `Up+PreGate+Mean`), `Per-Head RMSNorm + Partial NeoX / 3D IMRoPE + scrittura KV Cache FP16`, **Multi-Head Latent Attention (MLA)** (`Q` absorption, `NORM` RoPE interleaved, KV cache latente single-buffer, MQA Split-KV FlashDecode e `V` expansion), **Mamba-2 SSM** (scan ricorrente SIMD16 in registri GRF + Conv1D + Grouped RMSNorm + MoE `ReLU²` a 2 matrici), **Head-Sharing Split-KV FlashDecoding** (`M = 1`) e **Gated DeltaNet** fuso (stato ricorrente `128×128` nei registri GRF Xe2).
  - Ogni kernel GPU è validato numericamente rispetto al riferimento CPU FP32 tramite **CTest (`14/14` suite)**.
- **Dynamic GPU Expert Cache stile Strata (`model/gpu_expert_cache.hpp`)**
  - Pool LRU O(1) in USM Device VRAM + buffer di staging `USM Host` pinned + copia parallela 4-thread + kernel GPU `uint4` scatter-upload single-launch.
  - Esegue **`Qwen 4 35B-A3B` (`18.78 GiB`)** dentro il limite WDDM di **`16.39 GiB`** con **0% di calcolo su CPU** e hit rate LRU del **95–100%** a regime.
- **Native Multi-Token Prediction (MTP) Speculative Decoding**
  - **Gemma 4 Assistant MTP (`model/gemma4_mtp.*`)**: carica direttamente `mtp-gemma-4-26B-A4B-it-Q4_0.gguf` in `225 MiB` VRAM, condivide la KV cache target (`blk.28` / `blk.29`, `0 B` VRAM KV extra) → **fino a `42.12 tok/s` (`92.22 GB/s`, `+72.6%`)** con accettazione fino all'`84.7%`.
  - **Qwen 4 Native `blk.40` MTP (`model/qwen4_mtp.*`)**: carica il sidecar `.q4mtp` (`55.6 MiB` pesi densi in Device VRAM + `396 MiB` expert MoE condivisi nella `GpuExpertCache` LRU a `0 B` VRAM extra) → **fino a `21.63 tok/s` (`66.17 GB/s`, `+50.4%`)** con accettazione del `68–78%`, output lossless bit-exact.
  - Rilevamento e caricamento automatico all'avvio e su hot-swap di modello.
- **Dual-Slot Full Conversation Prefix Cache (`runtime/kv_state.*`, `0 B` VRAM extra)**
  - **Slot Primario in VRAM**: salva lo snapshot dell'intera conversazione (`conversation_prefix` subito prima del tag assistant), facendo saltare il **95–99% del prefill** nei loop multi-turno di OpenCode/Pi (ripristino in ~2–4 ms; sui modelli pure-attention come Qwen3-Coder supporta anche ripristino parziale LCP).
  - **Slot Secondario in RAM Host (`0 B` VRAM)**: mantiene in cache il system prompt + tool (~5K token) anche quando apri una nuova chat da zero.
  - Sincronizzazione dual-slot completa anche per la KV cache di `Qwen4MtpDrafter`.
- **Architetture Supportate**
  - **Gemma 4 (`gemma4`)**: repack lossless `Q4_0 → Q4_ARC_G32` (`13.27 GiB`, 100% GPU), 25 layer SWA (`W=1024`) + 5 Global (`512d`, `V=K` condiviso, RoPE proporzionale), doppio FFN GeGLU parallelo + MoE `128×8`, tokenizer SPM-BPE e parser tool DSL nativo.
  - **GPT-OSS (`gpt-oss`)**: packer nativo `MXFP4` / `Q5_0` → `Q4_ARC_G32` + `Q8_ARC_G32` (`11.25 GiB` VRAM, 100% residente in GPU con >4.3 GiB liberi a 32K!), 24 layer alternati SWA (`W=128`) / Global con **Attention Sinks** appresi per-head, **YaRN RoPE** (`factor=32, mscale=1.3466`), MoE `32×4` Top-4→Softmax con SwiGLU OpenAI clampato e bias, più template e parser streaming **Harmony** completo (`analysis` / `commentary` / `final`).
  - **GLM-4.7-Flash (`deepseek2`)**: 47 layer **Multi-Head Latent Attention (MLA)** (`q_lora_rank=768, kv_lora_rank=512`, `NORM` RoPE interleaved, KV cache FP16 single-buffer da soli `846 MiB` @ 16K / `1.65 GiB` @ 32K), 1 layer FFN denso iniziale + 46 layer MoE `64×4` Sigmoid-bias (`exp_probs_b`, `scale=1.8`) + Shared Expert con `GpuExpertCache` LRU automatica (`0%` calcolo CPU), e parser XML nativo GLM-4.7 `<think>` / `<arg_key>`.
  - **Nemotron-3-Nano (`nemotron_h_moe`)**: 52 layer ibridi **Mamba-2 SSM** (23 layer Mamba-2 residenti nei registri GRF) + **23 layer MoE `128×6` `ReLU²` a 2 matrici** (packer `Q5_1` + Sigmoid-bias `scale=2.5` + Shared Expert `ReLU²` + `GpuExpertCache` LRU senza `gate`) + **solo 6 layer Attention NoPE GQA** (appena `431 MiB` di stato totale a **64K di contesto**!), con template XML nativo `<think>` / `<tool_call>`.
  - **Qwen 4 (`qwen4exp`)**: 4-stream `mHC`, sidecar **PLE / Engram** `mmap` Win32 a `0 B` VRAM (`10.7 GiB` `IQ4_NL`), **QSA Sparse Attention** (`top_k=2048, kpool=4`), MoE `256×8` + Shared Expert, **Vision** multimodale (`mmproj-F16.gguf` ViT streaming + 3D M-RoPE).
  - **Qwen3-Coder (`qwen3moe`)**: 48 layer Full-GQA + MoE `128×8` SwiGLU, parser XML `<tools>` / `<tool_call>`.
  - **Qwen 3.5 (`qwen35` / `qwen35moe`)**: dense & MoE ibridi DeltaNet + GQA.
- **Server Locale OpenAI + Live TUI Dashboard (`--tui`)**
  - Endpoint: `GET /health` (con telemetria VRAM e `last_error`), `GET /v1/models`, `POST /v1/chat/completions` (streaming SSE con `: keepalive`, `reasoning_effort` `off`/`low`/`medium`/`high`, tool calling, Vision `image_url`, abort cooperativo).
  - **Cambio Modello Automatico / Hot-Swap (`--models-dir`)**: cambia modello al volo quando lo selezioni su OpenCode o Pi (`0 B` leak VRAM).
  - **Live TUI Dashboard stile Strata**: sparkline in tempo reale per Speed, BW, VRAM, TTFT, CPU, RAM, MTP/Speculative e GPU Expert Cache, tabella `Recent requests`, 4 viste (`1-4`), `Space` freeze, `c` clear, `t` cambio tema (`Strata Lime` / `Arc Cyan`), `q` uscita pulita.

---

## Benchmark Misurati (Intel Arc B390 / Core Ultra X7 358H / 32 GB RAM Unificata)

| Modello | Configurazione | Prefill (Prompt Coding) | Decode (Standard) | Decode (Native MTP + `M>=4` Grouped) | Banda Effettiva |
|---|---|---:|---:|---:|---:|
| **`Gemma-4 26B-A4B IT QAT`** | `Q4_ARC_G32` (100% GPU) + MTP `Q4_0` | **302.5 tok/s** (`3.34×`) | 24.41 tok/s | **32.6 – 42.12 tok/s** (`+72.6%`) | **92.22 GB/s** |
| **`Qwen4-35B-A3B`** (`18.78 GiB` + PLE) | `q4_g128_hq` + GPU Expert Cache + MTP `blk.40` | **197.5 tok/s** (`1.84×`) | 14.38 – 16.77 tok/s | **19.94 – 21.63 tok/s** (`+50.4%`) | **66.17 GB/s** |
| **`Qwen3-Coder-30B-A3B`** | `q4_g128_hq` (100% GPU) | **232.2 tok/s** (`3.01×`) | **~26 tok/s** | N-Gram Speculative | ~60 GB/s |
| **`GPT-OSS-20B`** (`11.25 GiB` VRAM) | `q4_g128_hq` (`Q4_ARC_G32` MoE, 100% GPU) | **200.0 tok/s** | **22.58 tok/s** | N-Gram Speculative | **60.35 GB/s** |
| **`GLM-4.7-Flash`** (`15.78 GiB` MLA) | `q4_g128_hq` + KV MLA Single-Buf + GPU Expert Cache | 67.9 tok/s | **17.00 – 17.92 tok/s** | N-Gram Speculative | **51.48 GB/s** |
| **`Nemotron-3-Nano-30B-A3B`** (`17.91 GiB` @ **64K**) | `q4_g128_hq` (`Q4_ARC_G32` MoE 2-Mat) + Mamba-2 + GPU Cache | 63.3 tok/s | **18.02 tok/s** | N-Gram Speculative | **49.87 GB/s** |
| **`Qwen3.5-35B-A3B`** | `Q4_ARC_G128` | 180.4 tok/s | **36.95 tok/s** | **44.15 tok/s** (N-Gram) | ~88 GB/s |
| **`Qwen3.5-9B`** | `Q4_ARC_G32` | — | **31.49 tok/s** | — | ~165 GB/s* |

---

## Struttura del Progetto

```text
core/        DeviceContext (Level Zero Immediate CL), allocatore USM, MemoryTracker, TensorView (Q4/Q8/FP16/F32)
kernels/     Kernel GPU SYCL (XMX/DPAS GEMM & Grouped MoE, SIMD16 GEMV, GQA/QSA/MLA FlashDecoding, Mamba-2, DeltaNet, mHC/PLE, GPU Top-K Sampler)
model/       Loader mmap .q4arc, GpuExpertCache LRU, Gemma4MtpDrafter, Qwen4MtpDrafter, sidecar PLE, tokenizer BPE/SPM
vision/      Encoder ViT streaming per mmproj-F16.gguf (Windows WIC decoder, 2D Vision RoPE, qwen3vl_merger)
runtime/     HybridSequenceState, Dual-Slot PrefixStateCache (VRAM + Host), SpecCheckpointBuffer, N-Gram drafter, Sampler
server/      Server HTTP/SSE OpenAI (WinSock), template ChatML/Gemma4/Harmony/GLM-4.7/Nemotron, parser incrementale stream, ARChIE Live TUI
cli/         iearc_cli (benchmark/CLI + --mtp + --image), iearc_server (server API OpenAI ARChIE), sycl_device_check
tools/       Packer offline GGUF -> .q4arc / .q4mtp (gguf_to_q4arc.py, iq_tables.py)
tests/       14 suite CTest di verifica numerica GPU vs CPU FP32 e runtime
scripts/     Launcher interattivo ARChIE (start_archie.bat) + script 1-click Windows
```

---

## Prerequisiti e Compilazione (Windows)

- **GPU**: Intel Arc (Xe2 / Panther Lake / Lunar Lake / Battlemage) con driver Intel Graphics aggiornato (Level Zero).
- **Toolchain**: Visual Studio 2022/2026 C++ Desktop (`vcvars64.bat`), **Intel oneAPI Base Toolkit** (`icx` / `icpx`), CMake ≥ 3.25, Ninja, Python 3.10+ (`numpy` o `uv`).

```bat
call "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat"
call "C:\Program Files (x86)\Intel\oneAPI\setvars.bat"

:: 1. Build Release + CTest (14/14 suite)
cmake --preset windows-sycl-release
cmake --build --preset windows-sycl-release
ctest --test-dir build\windows-sycl-release --output-on-failure

:: 2. Build AOT Nativa per Intel Arc B390 (ptl-h — Consigliata)
cmake --preset windows-sycl-release-aot
cmake --build --preset windows-sycl-release-aot --target iearc_cli iearc_server
```
*(Per altre GPU Intel Arc, modifica `-device ptl-h` in `CMakePresets.json`.)*

---

## Conversione dei Modelli da GGUF

### Qwen4-35B-A3B (`UD-Q4_K_XL` + Native MTP `blk.40`)
```bat
:: Modello principale (mixed-precision HQ: layer sensibili Q8_ARC_G32 + expert MoE Q4_ARC_G128)
uv run --with numpy python tools\packer\gguf_to_q4arc.py ^
  --input percorso\a\Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf ^
  --output models\qwen4-35b-a3b.q4arc --mode q4_g128_hq --skip-mtp

:: Sidecar opzionale Native MTP blk.40 (rilevato automaticamente dal server ARChIE!)
uv run --with numpy python tools\packer\gguf_to_q4arc.py ^
  --input percorso\a\Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf ^
  --output models\qwen4-35b-a3b.q4mtp --mode q4_g128_hq --no-tokenizer --only-mtp
```
*(Lo split `00002-of-00002.gguf` viene montato direttamente a runtime via `--ple-gguf` a 0 B VRAM.)*

### Gemma-4 26B-A4B IT QAT (`UD-Q4_K_XL` — Lossless `Q4_0 -> Q4_ARC_G32`)
```bat
uv run --with numpy python tools\packer\gguf_to_q4arc.py ^
  --input percorso\a\gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf ^
  --output models\gemma4-26b-a4b.q4arc --mode q4_g32
```
*(Posiziona `mtp-gemma-4-26B-A4B-it-Q4_0.gguf` accanto al GGUF o in `models\` e ARChIE lo aggancia automaticamente!)*

### Qwen3-Coder-30B-A3B-Instruct (`Q4_K_M`)
```bat
uv run --with numpy python tools\packer\gguf_to_q4arc.py ^
  --input percorso\a\Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf ^
  --output models\qwen3-coder-30b-a3b.q4arc --mode q4_g128_hq
```

### GPT-OSS-20B (`UD-Q4_K_XL` / `MXFP4` + `Q5_0`)
```bat
uv run --with numpy python tools\packer\gguf_to_q4arc.py ^
  --input percorso\a\gpt-oss-20b-UD-Q4_K_XL.gguf ^
  --output models\gpt-oss-20b.q4arc --mode q4_g128_hq
```

### GLM-4.7-Flash (`UD-Q4_K_XL` — DeepSeek2 MLA + Sigmoid MoE)
```bat
uv run --with numpy python tools\packer\gguf_to_q4arc.py ^
  --input percorso\a\GLM-4.7-Flash-UD-Q4_K_XL.gguf ^
  --output models\glm-4.7-flash.q4arc --mode q4_g128_hq
```

### Nemotron-3-Nano-30B-A3B (`UD-Q4_K_XL` — Mamba-2 + NoPE GQA + `ReLU²` MoE)
```bat
uv run --with numpy python tools\packer\gguf_to_q4arc.py ^
  --input percorso\a\Nemotron-3-Nano-30B-A3B-UD-Q4_K_XL.gguf ^
  --output models\nemotron-3-nano-30b.q4arc --mode q4_g128_hq
```

---

## Avvio di ARChIE

### Launcher Interattivo (Consigliato)
```bat
scripts\start_archie.bat
```
*(Lo script precedente `scripts\start_iearc_server.bat` richiama automaticamente `start_archie.bat`.)*

### Benchmark rapido da CLI (con Native MTP)
```bat
build\windows-sycl-release-aot\iearc_cli.exe ^
  --model models\qwen4-35b-a3b.q4arc ^
  --ple-gguf percorso\a\Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf ^
  --mtp models\qwen4-35b-a3b.q4mtp --mtp-draft 4 ^
  --max-seq 8192 --max-tokens 160 --temp 0.6 --prompt "Write a Python LRUCache class."
```

---

## Collegamento a OpenCode e Pi Coding Agent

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
Avvia Pi con: `pi --provider iearc --model qwen4-35b-a3b`

---

## Licenza

MIT
