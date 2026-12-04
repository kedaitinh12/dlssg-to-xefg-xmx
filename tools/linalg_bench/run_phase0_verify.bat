@echo off
cd /d "%~dp0"
echo [1/2] Phase 0 shaders (3452733, 3ed03daf): dot4 vs LinAlg w32/w64 vs AMD ext RDNA4/RDNA3/RDNA3-emu...
xefg_linalg_bench.exe --verify-layer phase0 --res 1440p --warmup 20 --iters 200 --agility-dir ".\D3D12" > phase0_verify.txt 2>&1
echo [2/2] All 17 layers (native17 templates): dot4 vs LinAlg w64 vs AMD ext...
xefg_linalg_bench.exe --verify-layer all --res 1440p --warmup 10 --iters 100 --agility-dir ".\D3D12" > verify_all17.txt 2>&1
type phase0_verify.txt
type verify_all17.txt
echo Done. Please send back phase0_verify.txt and verify_all17.txt
pause
