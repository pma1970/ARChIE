@echo off
setlocal
call "C:\Program Files (x86)\Intel\oneAPI\setvars.bat" >nul

set "REPO=%~dp0.."
"%REPO%\build\windows-sycl-release-aot\iearc_server.exe" ^
  --model "%REPO%\models\gemma4-26b-a4b.q4arc" ^
  --model-id gemma4-26b-a4b ^
  --host 127.0.0.1 ^
  --port 8080 ^
  --max-seq 65536 ^
  --max-tokens 16384 ^
  --chunk 128 ^
  --tui %*
