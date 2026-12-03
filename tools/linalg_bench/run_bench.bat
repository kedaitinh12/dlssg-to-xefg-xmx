@echo off
setlocal
cd /d "%~dp0"

set "SINGLE_RES=%~1"
set "DXC_DIR=%~2"

if not exist "xefg_linalg_bench.exe" goto :need_build
if not exist "shaders\linalg\aa016078.dxil" goto :need_build
if not exist "shaders\dot4\aa016078.dxil" goto :need_build
goto :run_bench

:need_build
echo [info] Prebuilt binary/shaders not found; building via build_and_run.ps1...
if "%DXC_DIR%"=="" (
    powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0build_and_run.ps1" -AgilityDir ".\D3D12" > bench_build.log 2>&1
) else (
    powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0build_and_run.ps1" -DxcDir "%DXC_DIR%" -AgilityDir ".\D3D12" > bench_build.log 2>&1
)
if errorlevel 1 (
    type bench_build.log
    echo [error] Build failed. See bench_build.log
    pause
    exit /b 1
)

:run_bench
echo ============================================================ > bench_output.log
echo  XeFG 17-Layer SM 6.10 LinAlg vs Dot4 Benchmark (RDNA 4)     >> bench_output.log
echo ============================================================ >> bench_output.log

if not "%SINGLE_RES%"=="" (
    echo. >> bench_output.log
    echo === Resolution: %SINGLE_RES% === >> bench_output.log
    xefg_linalg_bench.exe --res %SINGLE_RES% --iters 100 --agility-dir ".\D3D12" --tsv "xefg_linalg_17layer_%SINGLE_RES%.tsv" >> bench_output.log 2>&1
) else (
    for %%R in (1080p 1440p 4k) do (
        echo [info] Running %%R...
        echo. >> bench_output.log
        echo === Resolution: %%R === >> bench_output.log
        xefg_linalg_bench.exe --res %%R --iters 100 --agility-dir ".\D3D12" --tsv "xefg_linalg_17layer_%%R.tsv" >> bench_output.log 2>&1
    )
)

type bench_output.log
echo.
echo ============================================================
echo  Saved logs (zip and send back):
echo    - bench_output.log
if not "%SINGLE_RES%"=="" (
    echo    - xefg_linalg_17layer_%SINGLE_RES%.tsv
) else (
    echo    - xefg_linalg_17layer_1080p.tsv
    echo    - xefg_linalg_17layer_1440p.tsv
    echo    - xefg_linalg_17layer_4k.tsv
)
echo ============================================================
pause
