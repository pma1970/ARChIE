@echo off
setlocal
call "C:\Program Files (x86)\Intel\oneAPI\setvars.bat" >nul

set "REPO=%~dp0.."
"%REPO%\build\windows-sycl-release-aot\iearc_server.exe" ^
  --model "%REPO%\models\qwen3-coder-30b-a3b.q4arc" ^
  --model-id qwen3-coder-30b-a3b ^
  --host 127.0.0.1 ^
  --port 8080 ^
  --max-seq 32768 ^
  --max-tokens 16384 ^
  --chunk 256 ^
  --no-think ^
  --tui %*
