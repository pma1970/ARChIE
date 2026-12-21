# InferenceEngineARC (`iearc_server`)

**[English](README.md)** | **Italiano**

Un inference engine LLM minimale, modulare e ad alte prestazioni scritto da zero in **C++20 / SYCL (Intel oneAPI)** con server locale HTTP/SSE compatibile OpenAI, progettato specificamente per **GPU integrate Intel Arc (architettura Xe2 / Panther Lake)** con memoria unificata, ottimizzato per i modelli **Qwen 3-Coder (`qwen3moe`)**, **Qwen 3.5**, **Qwen 4 (`qwen4exp`)** e **Gemma 4 (`gemma4`)** e per l'integrazione con **OpenCode** e **Pi Coding Agent**.

---

## Funzionalità Principali

- **Kernel SYCL nativi per Intel Arc (Level Zero + AOT `ptl-h`)**
  - GEMM di prefill con accelerazione hardware **XMX / DPAS (`joint_matrix`)** (`Q4_ARC_G32`, `Q4_ARC_G128`, `Q8_ARC_G32`).
  - GEMV di decode **SIMD16** coalesced (`Q4_ARC` + `Q8_ARC_G32` vettorizzato Split-K/multi-riga) + GEMV multi-token (`M = 2..8`) per verifica speculativa leggendo i pesi dalla DRAM una sola volta.
  - Kernel fusi in SLM: `RMSNorm + Q4 GEMV`, `RMSNorm + Dual Gate/Up + SwiGLU`, Shared Expert fuso `Q8_ARC_G32` `Gate/Up + SwiGLU`, `Per-Head RMSNorm + Partial NeoX / 3D IMRoPE + scrittura KV Cache FP16`, **Head-Sharing Split-KV FlashDecoding** (`M = 1`) e **Gated DeltaNet** fuso (stato ricorrente `128×128` nei registri GRF Xe2).
  - Ogni kernel GPU è validato numericamente rispetto al riferimento CPU FP32 tramite **CTest (`11/11` suite)**.
- **Supporto Completo Gemma 4 (`gemma4`, es. `Gemma-4 26B-A4B IT QAT`)**
  - **Repack lossless Q4_0 → `Q4_ARC_G32` SoA** (`0.0` perdita di quantizzazione, `13.27 GiB` — **100% residente in VRAM GPU** anche a contesto 32K + Prefix Cache = `14.92 GiB`, zero spillover su CPU!).
  - **Attenzione Eterogenea SWA / Global**: 25 layer Sliding-Window (ring-buffer KV `W=1024`, 8 KV head × 256d) + 5 layer Global (2 KV head × **512d**, `V=K` condiviso pre-norm, NeoX RoPE proporzionale via `rope_freqs`, V-RMSNorm weightless, `scale=1.0`) + **FlashDecoding Split-KV a 512d**.
  - **Doppio FFN Parallelo GeGLU**: Shared MLP denso GeGLU + MoE `128×8` GeGLU con `ffn_gate_inp.scale`, `ffn_down_exps.scale`, `layer_output_scale` e logit soft-capping finale (`30.0 * tanh(x / 30.0)`).
  - **Tokenizer SPM-BPE nativo Gemma 4, Chat Template & Parser Tool-Calling DSL** (`<|channel>thought\n...<channel|>`, `<|tool_call>call:name{k:<|"|>v<|"|>}<tool_call|>`, gestione automatica stop-token `<turn|>` / `<|tool_response>`).
- **Supporto Completo Qwen3-Coder (`qwen3moe`, es. `Qwen3-Coder-30B-A3B-Instruct`)**
  - 48 layer Full-GQA (`32 Q / 4 KV × 128d`, QK-Norm + NeoX RoPE) + MoE puro `128×8` SwiGLU (`3.3B` attivi) impacchettati in `q4_g128_hq` (`15.76 GiB`, Attention e LM Head in 8-bit `Q8_ARC_G32`).
  - Template Instruct puro senza `<think>` + schema XML `<tools><function>` e parser `<tool_call><function=...>` per coding agentico immediato.
- **Supporto Completo Qwen 4 (`qwen4exp`) e Qwen 3.5**
  - **4-stream mHC Hyper-Connections** (`hc=4, low_rank=256`).
  - **Sidecar PLE / Engram a 0 B VRAM** (`model/ple_sidecar.*`): lettura `mmap` Win32 + prefetch parallelo NVMe `PrefetchVirtualMemory()` sulla tabella `IQ4_NL` da `10.7 GiB` senza occupare memoria GPU.
  - **QSA Sparse Attention Indexer (`top_k = 2048`, `kpool = 4`)**: Lightning Indexer 4-head ReLU + selezione esatta **radix-select 4-pass 8-bit in SLM** (zero-UB) + Split-KV FlashDecoding sparso per contesti lunghi (`> 2048` fino a `16K+`), con fast-path denso a costo zero sotto `2048`.
  - **Motore Ibrido MoE (`256×8`) Zero-WDDM-VRAM**: mantiene fino a `~15 GiB` di pesi in USM Device (rispettando il limite rigido WDDM di `16.39 GiB` su sistemi Windows da 32 GB), scaricando `token_embd` e i layer MoE in eccesso su `mmap` zero-copy eseguiti da un thread pool CPU AVX2 persistente.
- **Packer Offline Mixed-Precision `.q4arc` (`tools/packer/gguf_to_q4arc.py`)**
  - Formato binario proprietario allineato a 64 byte (Structure-of-Arrays) con tokenizer integrato.
  - **Modalità `q4_g128_hq`** (consigliata per modelli MoE `UD-Q4_K_XL`): `token_embd` in `FP16` mmap (`0 B` VRAM), tutti i layer sensibili non-MoE (`hc_*`, DeltaNet, Full Attention, Shared Experts, PLE, Indexer, LM Head) in 8-bit lossless **`Q8_ARC_G32`** (`~0.2%` errore L2 relativo) e i 256 expert MoE in **`Q4_ARC_G128`**.
  - Supporta tensori GGUF `F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`, `IQ4_NL`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`.
- **Vision Multimodale (`vision/` per `mmproj-F16.gguf`)**
  - Decoder PNG/JPEG/BMP/GIF/WebP tramite Windows WIC (zero dipendenze esterne).
  - Encoder ViT `mmap` a VRAM permanente zero: esegue i 27 layer ViT + `qwen3vl_merger` su GPU tramite un unico buffer di staging riciclato da `40.5 MiB` + **3D Interleaved M-RoPE (`pos_t, pos_h, pos_w`)**.
  - Supporto completo OpenAI `image_url` (`data:image/...;base64,...` e `file://`) su `/v1/chat/completions`.
- **Server Locale Compatibile OpenAI per OpenCode & Pi Coding Agent**
  - Endpoint: `GET /health`, `GET /v1/models`, `POST /v1/chat/completions` (streaming SSE e non-streaming).
  - Parser incrementale per separare `content`, `reasoning_content` (`<think>...</think>`) e chiamate tool XML `<tool_call>`.
  - **`PrefixStateCache` su GPU** (salva snapshot di KV + DeltaNet + PLE + QSA per azzerare il prefill multi-turno nei coding agent).
  - **Speculative Decoding lossless N-Gram prompt-lookup** con rollback completo degli stati ricorrenti e PLE.
  - **Cambio Modello Automatico / Hot-Swap (`--models-dir`)**: selezionando un modello diverso su OpenCode o Pi il server libera la VRAM in sicurezza (`0 B` leak), carica automaticamente il nuovo `.q4arc` (montando anche PLE e Vision per Qwen 4), invia `: keepalive` SSE per evitare timeout e aggiorna la TUI in diretta.
  - **Live TUI Dashboard in console stile Strata (`--tui`)**: sparkline e barre in tempo reale (Speed, Memory BW, VRAM USM, TTFT, CPU, System RAM, Speculative, Prefix Cache), tabella `Recent requests`, 4 viste (`1-4`), `Space` freeze, `t` cambio tema (`Strata Lime` / `Arc Cyan`) e `q` uscita pulita.
  - Gestione cooperativa della disconnessione client / abort dello stream.

---

## Benchmark Misurati (Intel Arc B390 / Core Ultra X7 358H / 32 GB RAM Unificata)

| Modello | Quantizzazione | Prefill | Decode (Standard) | Decode (Speculative) | Picco USM |
|---|---|---:|---:|---:|---:|
| `Qwen3.5-9B` | `Q4_ARC_G32` | — | **31.49 tok/s** | — | 5.2 GiB |
| `Qwen3.5-35B-A3B` (MoE 256×8) | `Q4_ARC_G128` | 180.4 tok/s | **36.95 tok/s** | **44.15 tok/s** | 15.34 GiB |
| `Qwen4-35B-A3B` (`qwen4exp` + PLE + QSA) | `q4_g128` | 151.3 tok/s | **33.14 tok/s** | **46.30 tok/s** | 15.56 GiB |
| `Qwen4-35B-A3B` (`qwen4exp` + PLE + QSA) | **`q4_g128_hq`** (`Q8_ARC_G32` sensibili, CLI 4K) | 136.8 tok/s | **23.43 tok/s** | **35.40 tok/s** (`108.3 GB/s`) | 15.72–15.97 GiB |
| `Qwen4-35B-A3B` (`iearc_server` 16K + PLE + Vision) | **`q4_g128_hq`** (`Q8_ARC_G32` sensibili) | — | **22.12 tok/s** | **28.46 tok/s** (codice cached) | < 15.9 GiB |
| `Gemma-4 26B-A4B IT QAT` (`gemma4` SWA+Global 32K) | **`Q4_ARC_G32`** (`Q4_0` lossless, 100% GPU) | 91.4 tok/s | **23.45 tok/s** | **25.21 tok/s** (`55.2 GB/s`) | 13.56 GiB (4K) / 14.92 GiB (32K+PC) |

---

## Struttura del Progetto

```text
core/        DeviceContext (Level Zero), allocatore USM, MemoryTracker, TensorView (Q4/Q8/FP16/F32)
kernels/     Kernel GPU SYCL (XMX/DPAS GEMM, SIMD16 GEMV, GQA/QSA FlashDecoding, DeltaNet, MoE, Qwen4 mHC/PLE) + ref CPU FP32
model/       Loader mmap .q4arc, tokenizer GPT-2 BPE, sidecar PLE mmap, grafo ibrido Qwen 3.5 / Qwen 4
vision/      Encoder ViT streaming per mmproj-F16.gguf (WIC decoder, 2D Vision RoPE, bidir attn, qwen3vl_merger)
runtime/     HybridSequenceState (KV + DeltaNet + PLE + QSA), PrefixStateCache, SpecCheckpointBuffer, N-Gram drafter, Sampler
server/      Server HTTP/SSE OpenAI leggero (WinSock), template ChatML/tool Qwen 3.5/4, parser incrementale stream
cli/         iearc_cli (benchmark/CLI + --image), iearc_server (server API OpenAI), sycl_device_check
tools/       Packer offline GGUF -> .q4arc (gguf_to_q4arc.py, iq_tables.py)
tests/       11 suite CTest di verifica numerica GPU vs CPU FP32
scripts/     Launcher interattivo (start_iearc_server.bat) + script 1-click Windows
```

---

## Prerequisiti (Windows)

- **GPU**: Intel Arc (Xe2 / Panther Lake / Lunar Lake / Battlemage) con driver Intel Graphics aggiornato (Level Zero).
- **Tool di compilazione**:
  - Visual Studio 2022 / 2026 con workload C++ Desktop (`vcvars64.bat`)
  - **Intel oneAPI Base Toolkit** (compilatore `icx` / `icpx` DPC++ e runtime Level Zero)
  - CMake ≥ 3.25 e Ninja
- **Packer offline**: Python 3.10+ con `numpy` (oppure `uv`).

---

## Compilazione e Test

Inizializza Visual Studio + oneAPI in una shell `cmd.exe`:

```bat
call "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat"
call "C:\Program Files (x86)\Intel\oneAPI\setvars.bat"
```

### 1. Build Release e Test Unitari (CTest 11/11)
```bat
cmake --preset windows-sycl-release
cmake --build --preset windows-sycl-release
ctest --test-dir build\windows-sycl-release --output-on-failure
```

### 2. Build AOT Nativa per Intel Arc B390 (`ptl-h` — Consigliata)
Elimina la compilazione JIT a freddo su Level Zero e attiva tutte le ottimizzazioni hardware:
```bat
cmake --preset windows-sycl-release-aot
cmake --build --preset windows-sycl-release-aot --target iearc_cli iearc_server
```
*(Per altre GPU Intel Arc, modifica `-device ptl-h` in `CMakePresets.json`.)*

---

## Conversione dei Modelli da GGUF a `.q4arc`

### Qwen4-35B-A3B (`UD-Q4_K_XL` — Modalità Mixed-Precision HQ consigliata)
Scarica `Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf`, `00002-of-00002.gguf` (sidecar PLE) e opzionalmente `mmproj-F16.gguf` (Vision), poi impacchetta lo split 1:
```bat
uv run --with numpy python tools\packer\gguf_to_q4arc.py ^
  --input percorso\a\Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf ^
  --output models\qwen4-35b-a3b.q4arc ^
  --mode q4_g128_hq ^
  --skip-mtp
```
*(Lo split `00002-of-00002.gguf` viene montato direttamente a runtime via `--ple-gguf` a 0 B VRAM, senza doverlo convertire!)*

### Gemma-4 26B-A4B IT QAT (`UD-Q4_K_XL` — Lossless `Q4_0 -> Q4_ARC_G32`)
```bat
uv run --with numpy python tools\packer\gguf_to_q4arc.py ^
  --input percorso\a\gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf ^
  --output models\gemma4-26b-a4b.q4arc ^
  --mode q4_g32
```

### Qwen3-Coder-30B-A3B-Instruct (`Q4_K_M` — Mixed-Precision HQ `q4_g128_hq`)
```bat
uv run --with numpy python tools\packer\gguf_to_q4arc.py ^
  --input percorso\a\Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf ^
  --output models\qwen3-coder-30b-a3b.q4arc ^
  --mode q4_g128_hq
```

### Qwen3.5-35B-A3B oppure Qwen3.5-9B
```bat
uv run --with numpy python tools\packer\gguf_to_q4arc.py ^
  --input percorso\a\Qwen3.5-35B-A3B-Q4_K_M.gguf ^
  --output models\qwen35-35b-a3b.q4arc ^
  --mode q4_g128
```

---

## Avvio del Server e della CLI

### Avvio Rapido Server OpenAI (Selettore Interattivo o 1-Click)
```bat
scripts\start_iearc_server.bat
```
Oppure gli script diretti (`scripts\start_gemma4_server.bat`, `scripts\start_qwen4_server.bat`, `scripts\start_qwen4_fable5_server.bat`):
```bat
build\windows-sycl-release-aot\iearc_server.exe ^
  --model models\qwen4-35b-a3b.q4arc ^
  --ple-gguf percorso\a\Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf ^
  --mmproj percorso\a\mmproj-F16.gguf ^
  --model-id qwen4-35b-a3b ^
  --host 127.0.0.1 --port 8080 --max-seq 32768 --max-tokens 16384 --chunk 128
```
*(Flag opzionali di default se omessi dal client: `--temp`, `--top-p`, `--top-k`, `--min-p`, `--repeat-penalty`, `--presence-penalty`, `--system`, `--no-think`.)*

### Test rapido CLI e Vision Multimodale
```bat
build\windows-sycl-release-aot\iearc_cli.exe ^
  --model models\qwen4-35b-a3b.q4arc ^
  --ple-gguf percorso\a\Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf ^
  --mmproj percorso\a\mmproj-F16.gguf ^
  --image screenshot.png ^
  --prompt "Descrivi il contenuto di questo screenshot." ^
  --speculative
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
Avvia Pi con: `pi --provider iearc --model qwen4-35b-a3b`

---

## Licenza

MIT
