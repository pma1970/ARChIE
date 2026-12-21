@echo off
setlocal EnableExtensions EnableDelayedExpansion

set "REPO=%~dp0.."
for %%I in ("%REPO%") do set "REPO=%%~fI"
set "MODELS_DIR=%REPO%\models"

set "SERVER_EXE=%REPO%\build\windows-sycl-release-aot\iearc_server.exe"
if not exist "%SERVER_EXE%" (
    set "SERVER_EXE=%REPO%\build\windows-sycl-release\iearc_server.exe"
)
if not exist "%SERVER_EXE%" (
    echo [ERROR] iearc_server.exe non trovato in build\windows-sycl-release-aot o build\windows-sycl-release.
    pause
    exit /b 1
)

set "QWEN4_DIR=%USERPROFILE%\.lmstudio\models\unsloth\Qwen4-35B-A3B-GGUF"
set "PLE_GGUF=%QWEN4_DIR%\Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf"
set "MMPROJ_GGUF=%QWEN4_DIR%\mmproj-F16.gguf"

echo ============================================================================
echo   InferenceEngineARC - Interactive Server Launcher (Intel Arc SYCL)
echo ============================================================================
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

    set "TAG="
    if "!IS_Q4!"=="1" (
        set "DEF_S=32768"
        if exist "%PLE_GGUF%" set "TAG=!TAG! +PLE"
        if exist "%MMPROJ_GGUF%" set "TAG=!TAG! +Vision"
    ) else if "!IS_G4!"=="1" (
        set "DEF_S=32768"
        set "TAG= +Gemma4-SWA"
    ) else (
        set "DEF_S=16384"
    )
    set "M_DEF_SEQ_!COUNT!=!DEF_S!"
    set "M_TAG_!COUNT!=!TAG!"

    echo   [!COUNT!] !ID!  ^(!SZ! GiB!TAG!^)
    echo       File: models\%%~nxF
)

if %COUNT%==0 (
    echo [ERROR] Nessun modello .q4arc trovato in "%MODELS_DIR%".
    pause
    exit /b 1
)

echo.
set "CHOICE=%~1"
:ask_choice
if not defined CHOICE (
    set /p "CHOICE=Seleziona il modello [1-%COUNT%] (Q per uscire): " || exit /b 0
)
if defined CHOICE set "CHOICE=%CHOICE: =%"
if not defined CHOICE (
    echo Selezione non valida. Riprova.
    goto :ask_choice
)
if /I "%CHOICE%"=="Q" exit /b 0

for /f "delims=0123456789" %%X in ("%CHOICE%") do set "CHOICE="
if not defined CHOICE (
    echo Selezione non valida. Riprova.
    goto :ask_choice
)
set /a NUM_CHOICE=%CHOICE%
if %NUM_CHOICE% LSS 1 (
    echo Selezione fuori intervallo [1-%COUNT%].
    set "CHOICE="
    goto :ask_choice
)
if %NUM_CHOICE% GTR %COUNT% (
    echo Selezione fuori intervallo [1-%COUNT%].
    set "CHOICE="
    goto :ask_choice
)

set "SEL_PATH=!M_PATH_%NUM_CHOICE%!"
set "SEL_ID=!M_ID_%NUM_CHOICE%!"
set "SEL_IS_Q4=!M_IS_Q4_%NUM_CHOICE%!"
set "DEF_SEQ=!M_DEF_SEQ_%NUM_CHOICE%!"
set "SEL_TAG=!M_TAG_%NUM_CHOICE%!"

echo.
set "MAX_SEQ="
set /p "MAX_SEQ=Context length --max-seq [Invio = %DEF_SEQ%]: "
if defined MAX_SEQ set "MAX_SEQ=%MAX_SEQ: =%"
if not defined MAX_SEQ set "MAX_SEQ=%DEF_SEQ%"

set "PORT="
set /p "PORT=Porta HTTP --port [Invio = 8080]: "
if defined PORT set "PORT=%PORT: =%"
if not defined PORT set "PORT=8080"

set "THINK_OPT="
set "THINK_IN="
set /p "THINK_IN=Thinking <think> attivo? [Invio = SI, N = NO]: "
if defined THINK_IN set "THINK_IN=%THINK_IN: =%"
if /I "%THINK_IN%"=="N" set "THINK_OPT=--no-think"

set "EXTRA_ARGS="
if "%SEL_IS_Q4%"=="1" (
    if exist "%PLE_GGUF%" set "EXTRA_ARGS=!EXTRA_ARGS! --ple-gguf "%PLE_GGUF%""
    if exist "%MMPROJ_GGUF%" set "EXTRA_ARGS=!EXTRA_ARGS! --mmproj "%MMPROJ_GGUF%""
)

echo.
echo ----------------------------------------------------------------------------
echo   Modello   : %SEL_ID%
echo   File      : %SEL_PATH%
echo   Endpoint  : http://127.0.0.1:%PORT%/v1
echo   Context   : %MAX_SEQ% token
if "%THINK_OPT%"=="" (echo   Thinking  : ON) else (echo   Thinking  : OFF)
if "%SEL_IS_Q4%"=="1" echo   Extra Q4  :%SEL_TAG%
echo ----------------------------------------------------------------------------
echo.

if "%IEARC_DRY_RUN%"=="1" (
    echo [DRY-RUN] "%SERVER_EXE%" --model "%SEL_PATH%" --model-id "%SEL_ID%" --host 127.0.0.1 --port %PORT% --max-seq %MAX_SEQ% --chunk 128 %THINK_OPT% %EXTRA_ARGS%
    exit /b 0
)

echo Inizializzazione Intel oneAPI...
call "C:\Program Files (x86)\Intel\oneAPI\setvars.bat" >nul

"%SERVER_EXE%" ^
  --model "%SEL_PATH%" ^
  --model-id "%SEL_ID%" ^
  --host 127.0.0.1 ^
  --port %PORT% ^
  --max-seq %MAX_SEQ% ^
  --chunk 128 ^
  %THINK_OPT% ^
  %EXTRA_ARGS%
