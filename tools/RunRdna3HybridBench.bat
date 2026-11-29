@echo off
setlocal
cd /d "%~dp0"
set "OUT=%~dp0rdna3_hybrid_bench_report.txt"
if not exist "%~dp0xefg_rdna3_hybrid_bench.exe" (
    echo [ERROR] xefg_rdna3_hybrid_bench.exe not found next to this .bat file.
    pause
    exit /b 1
)
echo Running XeFG RDNA 3 Offline Hybrid Benchmark (DP4a vs CoopMat WMMA)...
echo This takes about 5-15 seconds. Please wait...
"%~dp0xefg_rdna3_hybrid_bench.exe" "%~dp0xefg_mfg_programs\vulkan" > "%OUT%" 2>&1
type "%OUT%"
echo.
echo Report saved to: "%OUT%"
pause
