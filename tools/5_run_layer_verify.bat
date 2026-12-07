@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"

if not exist "extract_out" mkdir "extract_out"
set "STOCK_DIR=extract_out\stock"
set "PROBE_LOG=extract_out\layer_verify_probe.txt"

echo [1/4] Dumping stock DXIL + RS and 2560x1440 graph...
"%~dp0xefg_graph_probe.exe" --out extract_out --width 2560 --height 1440 --dump-programs "%STOCK_DIR%" --frames 1 --warmup 2 --measure 1 > "%PROBE_LOG%" 2>&1
if errorlevel 1 (
    type "%PROBE_LOG%"
    echo ERROR: xefg_graph_probe failed.
    goto :err
)

set "GRAPH_TSV="
for %%F in (extract_out\graph_*_2560x1440_f*.tsv) do (
    if not defined GRAPH_TSV set "GRAPH_TSV=%%F"
)
if not defined GRAPH_TSV (
    echo ERROR: no 2560x1440 graph TSV found in extract_out\.
    goto :err
)
echo Using graph: %GRAPH_TSV%
echo.

set "FAIL_ANY=0"
set "STEP=2"
for %%D in (random saturate edge) do (
    echo [!STEP!/4] Verifying native vs stock [data=%%D]...
    "%~dp0xefg_layer_bench.exe" --stock-dir "%STOCK_DIR%" --graph "%GRAPH_TSV%" --data %%D --verify-only --out "extract_out\layer_verify_%%D.tsv" > "extract_out\layer_verify_%%D_console.txt" 2>&1
    if errorlevel 1 set "FAIL_ANY=1"
    type "extract_out\layer_verify_%%D_console.txt"
    echo.
    set /a STEP+=1
)

echo ============================================================
if "%FAIL_ANY%"=="0" (
    echo  DONE: All 3 datasets ^(random, saturate, edge^) MATCHED stock!
) else (
    echo  DONE WITH MISMATCHES: Inspect extract_out\layer_verify_*.tsv
)
echo  Please send extract_out\layer_verify_*.tsv back to dev.
echo ============================================================
if /I not "%~1"=="--nopause" pause
exit /b %FAIL_ANY%

:err
if /I not "%~1"=="--nopause" pause
exit /b 1
