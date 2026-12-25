@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"

if not exist "extract_out" mkdir "extract_out"
set "LOG=extract_out\layer_bench_console.txt"
set "SHAPE_ARGS="
for %%F in (extract_out\graph_*_f1.tsv) do (
    set "SHAPE_ARGS=!SHAPE_ARGS! --shapes "%%F""
)

if defined SHAPE_ARGS (
    echo Running 17-Layer Bench using real shapes:!SHAPE_ARGS!
) else (
    echo No extract_out\graph_*_f1.tsv found; running 17-Layer Bench with assumed 1440p shapes.
)
echo.
"%~dp0xefg_layer_bench.exe" --warmup 60 --iters 100!SHAPE_ARGS! > "%LOG%" 2>&1
set "RC=%ERRORLEVEL%"

type "%LOG%"
echo.
if "%RC%"=="0" (
    echo ============================================================
    echo  DONE: layer_bench_*.tsv saved in extract_out\.
    echo  Please send the extract_out\ folder back to dev.
    echo ============================================================
) else (
    echo ============================================================
    echo  ERROR OR MISMATCH ^(exit code %RC%^). Check %LOG%.
    echo ============================================================
)
echo.
if /I not "%~1"=="--nopause" pause
exit /b %RC%
