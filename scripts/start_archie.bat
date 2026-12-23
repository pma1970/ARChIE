@echo off
setlocal EnableExtensions EnableDelayedExpansion
title ARChIE — Intel Arc SYCL Launcher

for /f "usebackq delims=" %%E in (`powershell -NoProfile -InputFormat None -Command "[char]27" ^< nul`) do set "ESC=%%E"
set "C_RST=%ESC%[0m"
set "C_BOLD=%ESC%[1m"
set "C_MAIN=%ESC%[38;2;238;242;248m"
set "C_DIM=%ESC%[38;2;140;148;160m"
set "C_MUT=%ESC%[38;2;92;99;112m"
set "C_CYAN=%ESC%[38;2;0;199;253m"
set "C_BLUE=%ESC%[38;2;43;127;255m"
set "C_LIME=%ESC%[38;2;140;224;0m"
set "C_AMB=%ESC%[38;2;245;166;35m"
set "C_COR=%ESC%[38;2;242;119;104m"
set "C_RED=%ESC%[38;2;255;95;86m"

set "REPO=%~dp0.."
for %%I in ("%REPO%") do set "REPO=%%~fI"
set "MODELS_DIR=%REPO%\models"

set "SERVER_EXE=%REPO%\build\windows-sycl-release-aot\iearc_server.exe"
if not exist "%SERVER_EXE%" (
    set "SERVER_EXE=%REPO%\build\windows-sycl-release\iearc_server.exe"
)
if not exist "%SERVER_EXE%" (
    echo %C_RED%[ERROR] iearc_server.exe non trovato in build\windows-sycl-release-aot o build\windows-sycl-release.%C_RST%
    pause
    exit /b 1
)

set "QWEN4_DIR=%USERPROFILE%\.lmstudio\models\unsloth\Qwen4-35B-A3B-GGUF"
set "GEMMA4_DIR=%USERPROFILE%\.lmstudio\models\unsloth\gemma-4-26B-A4B-it-qat-GGUF"
set "PLE_GGUF=%QWEN4_DIR%\Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf"
set "MMPROJ_GGUF=%QWEN4_DIR%\mmproj-F16.gguf"
set "GEMMA4_MTP=%GEMMA4_DIR%\mtp-gemma-4-26B-A4B-it-Q4_0.gguf"

if not defined ONEAPI_ROOT (
    call "C:\Program Files (x86)\Intel\oneAPI\setvars.bat" < nul >nul 2>&1
)
"%SERVER_EXE%" --banner < nul
echo.
echo   %C_LIME%%C_BOLD%Modelli disponibili%C_RST% %C_DIM%(%MODELS_DIR%)%C_RST%
echo.

set /a COUNT=0
for %%F in ("%MODELS_DIR%\*.q4arc") do (
    set /a COUNT+=1
    set "M_PATH_!COUNT!=%%~fF"
    set "M_FILE_!COUNT!=%%~nxF"

    set "SZ=?"
    for /f "usebackq delims=" %%S in (`powershell -NoProfile -InputFormat None -Command "[math]::Round((Get-Item -LiteralPath '%%~fF').Length / 1GB, 2).ToString('0.00', [System.Globalization.CultureInfo]::InvariantCulture)" ^< nul 2^>nul`) do (
        set "SZ=%%S"
    )

    set "ID=%%~nF"
    if /I "!ID!"=="qwen35-9b" set "ID=qwen3.5-9b"
    if /I "!ID!"=="qwen35-35b-a3b" set "ID=qwen3.5-35b-a3b"
    set "M_ID_!COUNT!=!ID!"

    set "IS_Q4=0"
    echo %%~nF | findstr /I "qwen4" >nul && set "IS_Q4=1"
    set "M_IS_Q4_!COUNT!=!IS_Q4!"

    set "IS_G4=0"
    echo %%~nF | findstr /I "gemma4" >nul && set "IS_G4=1"

    set "IS_Q3C=0"
    echo %%~nF | findstr /I "qwen3-coder" >nul && set "IS_Q3C=1"

    set "IS_OSS=0"
    echo %%~nF | findstr /I "gpt-oss" >nul && set "IS_OSS=1"

    set "IS_GLM4=0"
    echo %%~nF | findstr /I "glm-4" >nul && set "IS_GLM4=1"

    set "IS_NEMO=0"
    echo %%~nF | findstr /I "nemotron" >nul && set "IS_NEMO=1"

    set "TAG="
    if "!IS_Q4!"=="1" (
        set "DEF_S=32768"
        if exist "%PLE_GGUF%" set "TAG=!TAG! +PLE"
        if exist "%MODELS_DIR%\%%~nF.q4mtp" set "TAG=!TAG! +MTP"
        if exist "%MMPROJ_GGUF%" set "TAG=!TAG! +Vision"
    ) else if "!IS_G4!"=="1" (
        set "DEF_S=32768"
        set "TAG= +SWA"
        if exist "%GEMMA4_MTP%" set "TAG=!TAG! +MTP"
    ) else if "!IS_OSS!"=="1" (
        set "DEF_S=32768"
        set "TAG= +Harmony +SWA +YaRN"
    ) else if "!IS_GLM4!"=="1" (
        set "DEF_S=32768"
        set "TAG= +MLA +MoE64x4"
    ) else if "!IS_NEMO!"=="1" (
        set "DEF_S=65536"
        set "TAG= +Mamba2 +NoPE +MoE128x6"
    ) else if "!IS_Q3C!"=="1" (
        set "DEF_S=32768"
        set "TAG= +Coder-MoE"
    ) else (
        set "DEF_S=16384"
    )
    set "M_DEF_SEQ_!COUNT!=!DEF_S!"
    set "M_TAG_!COUNT!=!TAG!"

    echo   %C_LIME%[!COUNT!]%C_RST% %C_BOLD%%C_MAIN%!ID!%C_RST%  %C_DIM%^(!SZ! GiB%C_CYAN%!TAG!%C_DIM%^)%C_RST%
    echo       %C_MUT%models\%%~nxF%C_RST%
)

if %COUNT%==0 (
    echo   %C_RED%[ERROR] Nessun modello .q4arc trovato in "%MODELS_DIR%".%C_RST%
    pause
    exit /b 1
)

echo.
set "CHOICE=%~1"
:ask_choice
if not defined CHOICE (
    set /p "CHOICE=  Seleziona il modello [1-%COUNT%] (Q per uscire): " || exit /b 0
)
if defined CHOICE set "CHOICE=%CHOICE: =%"
if not defined CHOICE (
    echo   %C_AMB%Selezione non valida. Riprova.%C_RST%
    goto :ask_choice
)
if /I "%CHOICE%"=="Q" exit /b 0

for /f "delims=0123456789" %%X in ("%CHOICE%") do set "CHOICE="
if not defined CHOICE (
    echo   %C_AMB%Selezione non valida. Riprova.%C_RST%
    goto :ask_choice
)
set /a NUM_CHOICE=%CHOICE%
if %NUM_CHOICE% LSS 1 (
    echo   %C_AMB%Selezione fuori intervallo [1-%COUNT%].%C_RST%
    set "CHOICE="
    goto :ask_choice
)
if %NUM_CHOICE% GTR %COUNT% (
    echo   %C_AMB%Selezione fuori intervallo [1-%COUNT%].%C_RST%
    set "CHOICE="
    goto :ask_choice
)

set "SEL_PATH=!M_PATH_%NUM_CHOICE%!"
set "SEL_ID=!M_ID_%NUM_CHOICE%!"
set "SEL_IS_Q4=!M_IS_Q4_%NUM_CHOICE%!"
set "DEF_SEQ=!M_DEF_SEQ_%NUM_CHOICE%!"
set "SEL_TAG=!M_TAG_%NUM_CHOICE%!"

echo.
echo   %C_LIME%%C_BOLD%Context Length (--max-seq)%C_RST% %C_DIM%- scegli un preset oppure digita un numero libero%C_RST%
set "REC1=" & set "REC2=" & set "REC3=" & set "REC4=" & set "REC5=" & set "REC6="
if "%DEF_SEQ%"=="4096"   set "REC1= %C_LIME%[Consigliato]%C_RST%"
if "%DEF_SEQ%"=="8192"   set "REC2= %C_LIME%[Consigliato]%C_RST%"
if "%DEF_SEQ%"=="16384"  set "REC3= %C_LIME%[Consigliato]%C_RST%"
if "%DEF_SEQ%"=="32768"  set "REC4= %C_LIME%[Consigliato]%C_RST%"
if "%DEF_SEQ%"=="65536"  set "REC5= %C_LIME%[Consigliato]%C_RST%"
if "%DEF_SEQ%"=="131072" set "REC6= %C_LIME%[Consigliato]%C_RST%"
echo     %C_CYAN%[1]%C_RST%   4096  %C_DIM%(  4K) - Veloce, minima VRAM%C_RST%%REC1%
echo     %C_CYAN%[2]%C_RST%   8192  %C_DIM%(  8K) - Chat breve / test rapidi%C_RST%%REC2%
echo     %C_CYAN%[3]%C_RST%  16384  %C_DIM%( 16K) - Coding standard (max tok/s su Qwen 4)%C_RST%%REC3%
echo     %C_CYAN%[4]%C_RST%  32768  %C_DIM%( 32K) - Coding esteso (OpenCode / Pi)%C_RST%%REC4%
echo     %C_CYAN%[5]%C_RST%  65536  %C_DIM%( 64K) - Sessioni lunghe (ideale per Gemma 4)%C_RST%%REC5%
echo     %C_CYAN%[6]%C_RST% 131072  %C_DIM%(128K) - Ultra-long context (alta VRAM)%C_RST%%REC6%
echo.

:ask_ctx
set "CTX_IN="
set /p "CTX_IN=  Preset [1-6] o valore libero [Invio = %DEF_SEQ%]: "
if defined CTX_IN set "CTX_IN=%CTX_IN: =%"
if not defined CTX_IN (
    set "MAX_SEQ=%DEF_SEQ%"
    goto :ctx_done
)
if "%CTX_IN%"=="1" (set "MAX_SEQ=4096"   & goto :ctx_done)
if "%CTX_IN%"=="2" (set "MAX_SEQ=8192"   & goto :ctx_done)
if "%CTX_IN%"=="3" (set "MAX_SEQ=16384"  & goto :ctx_done)
if "%CTX_IN%"=="4" (set "MAX_SEQ=32768"  & goto :ctx_done)
if "%CTX_IN%"=="5" (set "MAX_SEQ=65536"  & goto :ctx_done)
if "%CTX_IN%"=="6" (set "MAX_SEQ=131072" & goto :ctx_done)

set "CTX_CHK=%CTX_IN%"
for /f "delims=0123456789" %%X in ("%CTX_CHK%") do set "CTX_CHK="
if not defined CTX_CHK (
    echo   %C_AMB%Valore non valido. Inserisci 1-6 oppure un numero intero ^(es. 12288 o 24576^).%C_RST%
    goto :ask_ctx
)
if %CTX_CHK% LSS 512 (
    echo   %C_AMB%Context length minimo consigliato: 512 token.%C_RST%
    goto :ask_ctx
)
set "MAX_SEQ=%CTX_CHK%"
:ctx_done

set "PORT="
set /p "PORT=  Porta HTTP --port [Invio = 8080]: "
if defined PORT set "PORT=%PORT: =%"
if not defined PORT set "PORT=8080"

set "EFFORT=medium"
set "THINK_IN="
set /p "THINK_IN=  Reasoning effort default [off/low/medium/high, Invio = medium]: "
if defined THINK_IN set "THINK_IN=%THINK_IN: =%"
if /I "%THINK_IN%"=="N" set "EFFORT=off"
if /I "%THINK_IN%"=="no" set "EFFORT=off"
if /I "%THINK_IN%"=="off" set "EFFORT=off"
if /I "%THINK_IN%"=="none" set "EFFORT=off"
if /I "%THINK_IN%"=="low" set "EFFORT=low"
if /I "%THINK_IN%"=="medium" set "EFFORT=medium"
if /I "%THINK_IN%"=="high" set "EFFORT=high"
set "THINK_OPT=--reasoning-effort %EFFORT%"

set "TUI_OPT=--tui"
set "TUI_IN="
set /p "TUI_IN=  ARChIE Live TUI Dashboard? [Invio = SI, N = NO]: "
if defined TUI_IN set "TUI_IN=%TUI_IN: =%"
if /I "%TUI_IN%"=="N" set "TUI_OPT=--no-tui"

set "EXTRA_ARGS="
if "%SEL_IS_Q4%"=="1" (
    if exist "%PLE_GGUF%" set "EXTRA_ARGS=!EXTRA_ARGS! --ple-gguf "%PLE_GGUF%""
    if exist "%MMPROJ_GGUF%" set "EXTRA_ARGS=!EXTRA_ARGS! --mmproj "%MMPROJ_GGUF%""
)

echo.
echo   %C_MUT%------------------------------------------------------------------------------%C_RST%
echo   %C_DIM%Engine    :%C_RST% %C_BOLD%%C_BLUE%ARC%C_MAIN%h%C_CYAN%IE%C_RST% %C_DIM%(Intel Arc SYCL / Xe2)%C_RST%
echo   %C_DIM%Modello   :%C_RST% %C_BOLD%%C_LIME%%SEL_ID%%C_RST%
echo   %C_DIM%File      :%C_RST% %C_MAIN%%SEL_PATH%%C_RST%
echo   %C_DIM%Endpoint  :%C_RST% %C_CYAN%http://127.0.0.1:%PORT%/v1%C_RST%
echo   %C_DIM%Context   :%C_RST% %C_MAIN%%MAX_SEQ% token%C_RST%
echo   %C_DIM%Reasoning :%C_RST% %C_LIME%%EFFORT%%C_RST% %C_DIM%^(default se non specificato dal client^)%C_RST%
if "%TUI_OPT%"=="--tui" (echo   %C_DIM%Live TUI  :%C_RST% %C_LIME%ON ^(1-4 views, Space freeze, c clear, t theme, q quit^)%C_RST%) else (echo   %C_DIM%Live TUI  :%C_RST% %C_DIM%OFF ^(classic logs^)%C_RST%)
if not "%SEL_TAG%"=="" echo   %C_DIM%Features  :%C_RST% %C_CYAN%%SEL_TAG%%C_RST%
echo   %C_MUT%------------------------------------------------------------------------------%C_RST%
echo.

if "%IEARC_DRY_RUN%"=="1" (
    echo [DRY-RUN] "%SERVER_EXE%" --model "%SEL_PATH%" --model-id "%SEL_ID%" --host 127.0.0.1 --port %PORT% --max-seq %MAX_SEQ% --chunk 256 %THINK_OPT% %TUI_OPT% %EXTRA_ARGS%
    exit /b 0
)

"%SERVER_EXE%" ^
  --model "%SEL_PATH%" ^
  --model-id "%SEL_ID%" ^
  --host 127.0.0.1 ^
  --port %PORT% ^
  --max-seq %MAX_SEQ% ^
  --chunk 256 ^
  %THINK_OPT% ^
  %TUI_OPT% ^
  %EXTRA_ARGS%
