@echo off
cd /d "%~dp0"
echo Running LinAlg probe...
xefg_linalg_bench.exe --probe-only --agility-dir ".\D3D12" > probe.txt 2>&1
echo Running exact-match verify + 1440p benchmark...
xefg_linalg_bench.exe --verify --res 1440p --iters 20 --agility-dir ".\D3D12" > verify.txt 2>&1
echo.
echo Done. Please send back probe.txt and verify.txt
pause
