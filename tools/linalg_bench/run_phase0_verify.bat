@echo off
cd /d "%~dp0"
echo Phase 0: exact match dot4 vs SM 6.10 LinAlg W32/W64 + timing at 1440p...
xefg_linalg_bench.exe --verify-layer 3452733 --res 1440p --warmup 20 --iters 200 --agility-dir ".\D3D12" > phase0_3452733.txt 2>&1
xefg_linalg_bench.exe --verify-layer 3ed03daf --res 1440p --warmup 20 --iters 200 --agility-dir ".\D3D12" > phase0_3ed03daf.txt 2>&1
type phase0_3452733.txt
type phase0_3ed03daf.txt
echo Done. Please send back phase0_3452733.txt and phase0_3ed03daf.txt
pause
