@echo off
setlocal
call "C:\Program Files (x86)\Intel\oneAPI\setvars.bat" >nul
set "REPO=%~dp0.."
"%REPO%\build\windows-sycl-release-aot\iearc_server.exe" ^
  --model "%REPO%\models\qwen4-fable5-coding.q4arc" ^
  --ple-gguf "%USERPROFILE%\.lmstudio\models\unsloth\Qwen4-35B-A3B-GGUF\Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf" ^
  --mmproj "%USERPROFILE%\.lmstudio\models\unsloth\Qwen4-35B-A3B-GGUF\mmproj-F16.gguf" ^
  --model-id "qwen4-fable5-coding" ^
  --host 127.0.0.1 ^
  --port 8080 ^
  --max-seq 65536 ^
  --chunk 256 ^
  --tui %*
