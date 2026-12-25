@echo off
setlocal enabledelayedexpansion
title XeMFG XMX - RDNA 2 model 16 per-pass GPU A/B (stock vs dot4)

REM ============================================================================
REM RDNA 2 (RX 6000) in-game GPU A/B for model 16 (Network path = WMMA), with the
REM GPU time of every XeFG pass. Sets: stock XeFG shaders vs the dot4 override.
REM Writes dlssg_to_xefg_ab.csv (per set) and dlssg_to_xefg_ab_passes.csv (per pass).
REM This decides whether a faster model 16 path for GPUs without matrix cores is worth writing.
REM Put this file next to dlssg_to_xefg_intel_is_better.dll. Build 0ca637f or newer.
REM DX12 games only: the Vulkan path never reads dlssg_to_xefg_ab.txt or writes the CSV.
REM ============================================================================

set "HERE=%~dp0"
set "LOG=%HERE%dlssg_to_xefg_intel_is_better.log"
call :xefg_pick_log
set "AB=%HERE%dlssg_to_xefg_ab.txt"
set "CSV=%HERE%dlssg_to_xefg_ab.csv"
set "OUT=%HERE%rdna2_pass_ab_logs"
set "PCSV=%HERE%dlssg_to_xefg_ab_passes.csv"
if not exist "%OUT%" mkdir "%OUT%"
set "GPU=rdna2"

:menu
cls
echo ============================================================================
echo  XeMFG XMX - RDNA 2 model 16 per-pass GPU A/B (stock / dot4)
echo ============================================================================
if exist "%AB%" (echo  A/B: ARMED) else (echo  A/B: off)
echo.
echo   A  Arm the A/B test
echo   S  Save the results after playing
echo   R  Reset (remove the A/B file and test variables)
echo   Q  Quit
echo.
set "choice="
set /p "choice=Choose: "
if /i "%choice%"=="A" goto arm
if /i "%choice%"=="S" goto save
if /i "%choice%"=="R" goto reset
if /i "%choice%"=="Q" exit /b 0
goto menu

:arm
> "%AB%" echo # written by xefg_rdna2_pass_ab_test.bat
>> "%AB%" echo frames=240 warmup=60 delay=300 passes=1
>> "%AB%" echo stock: route=stock
>> "%AB%" echo dot4: route=dot4
if exist "%CSV%" del /q "%CSV%"
if exist "%PCSV%" del /q "%PCSV%"
for %%V in (XEFG_D3D12_NATIVE_WMMA XEFG_NATIVE_CHAIN XEFG_RDNA3_PERLAYER XEFG_WMMA_LAYER_OFF XEFG_GPU_PROFILER XEFG_RDNA2_DOT4) do reg delete HKCU\Environment /v %%V /f >nul 2>&1
REM RDNA 2 runs stock by default; the dot4 set needs the dot4 override loaded
reg add HKCU\Environment /v XEFG_RDNA2_DOT4 /t REG_SZ /d 1 /f >nul
setx XEFG_TEST_REFRESH 1 >nul
reg delete HKCU\Environment /v XEFG_TEST_REFRESH /f >nul 2>&1
echo.
echo  Armed. DX12 games only ^(a Vulkan game never writes the CSV^). NOW:
echo   1. Fully close the game AND Steam / the launcher (tray icon -^> Exit), start them again.
echo   2. Start the game, FG 3x. In the OptiScaler menu choose Network path = WMMA (NOT Auto or
echo      DP4A Performance - this test needs model 16), restart the game, go to your test scene.
echo   3. Stand still or move slowly in ONE spot for about 3 minutes.
echo      The mod switches stock / dot4 by itself; the picture may change slightly.
echo   4. Close the game normally, come back here and press S.
echo.
pause
goto menu

:save
call :xefg_pick_log
REM The DX12 path writes these results; a Vulkan game never does
set "VKGAME=no"
if exist "%LOG%" findstr /c:"Vulkan XeFG context" "%LOG%" >nul && set "VKGAME=yes"
if "%VKGAME%"=="yes" if not exist "%CSV%" (
  echo  This is a Vulkan game: the A/B CSV is only written in DX12 games. Use a DX12 game with DLSS FG.
  pause
  goto menu
)
if not exist "%CSV%" (
  echo  No dlssg_to_xefg_ab.csv next to the DLL yet. Play longer ^(3 min^) and close the game normally.
  pause
  goto menu
)
set /a N=0
for %%F in ("%OUT%\*_ab.csv") do set /a N+=1
set /a N+=1
set "NAME=%N%_%GPU%"
copy /y "%CSV%" "%OUT%\%NAME%_ab.csv" >nul
if exist "%PCSV%" copy /y "%PCSV%" "%OUT%\%NAME%_passes.csv" >nul
if exist "%LOG%" copy /y "%LOG%" "%OUT%\%NAME%.log" >nul
set "BUILD=unknown"
if exist "%LOG%" for /f "tokens=5-8" %%A in ('findstr /c:"Session: build" "%LOG%"') do set "BUILD=%%A %%B %%C %%D"
set "STAMP=-"
if exist "%LOG%" (
  findstr /c:"programs_build \"state\":\"match\"" "%LOG%" >nul && set "STAMP=match"
  findstr /c:"programs_build_mismatch" "%LOG%" >nul && set "STAMP=MISMATCH"
)
set "ARMED=no"
if exist "%LOG%" findstr /c:"In-game A/B armed" "%LOG%" >nul && set "ARMED=yes"
set "MODEL=-"
if exist "%LOG%" (
  findstr /c:"First XeFG::Execute: model=18 (active=18)" "%LOG%" >nul && set "MODEL=dp4a18"
  findstr /c:"First XeFG::Execute: model=16 (active=16)" "%LOG%" >nul && set "MODEL=wmma16"
)
set "FALLBACK=no"
if exist "%LOG%" findstr /c:"falling back to DP4a model 18" "%LOG%" >nul && set "FALLBACK=yes"
set "SECONDMOD=no"
if exist "%LOG%" findstr /c:"second_xefg_module" "%LOG%" >nul && set "SECONDMOD=yes"
set "PASSES=no"
set /a PLINES=0
if exist "%PCSV%" for /f "usebackq delims=" %%L in ("%PCSV%") do set /a PLINES+=1
if !PLINES! GTR 1 set "PASSES=yes"
echo.
echo  Saved %NAME%   build=%BUILD%  programs=%STAMP%  ab_armed=%ARMED%  path=%MODEL% passes=%PASSES%
echo %NAME%  build=%BUILD% programs=%STAMP% ab_armed=%ARMED% path=%MODEL% passes=%PASSES%>> "%OUT%\results.txt"
if "%STAMP%"=="MISMATCH" echo  WARNING: DLL and xefg_mfg_programs are from different builds. Copy the WHOLE package and redo.
if "%ARMED%"=="no" echo  WARNING: the log has no "In-game A/B armed" line. Was the game restarted after pressing A?
if "%FALLBACK%"=="yes" (
  echo  WARNING: model 16 fell back to DP4a model 18; stock vs dot4 did not test model 16.
  if "%SECONDMOD%"=="yes" echo  HINT: two libxess_fg.dll copies were loaded ^(second_xefg_module^). Retry with XEFG_HOST=0.
)
if not "%MODEL%"=="wmma16" echo  WARNING: active model was not model 16 ^(active=16^). Choose WMMA in the menu, restart the game and redo.
if "%PASSES%"=="no" echo  WARNING: dlssg_to_xefg_ab_passes.csv is missing or empty ^(header only^) - play the full 3 minutes on model 16 and close the game normally.
echo.
echo  First lines of the result:
powershell -NoProfile -Command "Get-Content -LiteralPath '%OUT%\%NAME%_ab.csv' -TotalCount 12"
echo.
echo  Press R when finished, then zip the "rdna2_pass_ab_logs" folder and send it.
pause
goto menu

:reset
if exist "%AB%" del /q "%AB%"
for %%V in (XEFG_D3D12_NATIVE_WMMA XEFG_NATIVE_CHAIN XEFG_RDNA3_PERLAYER XEFG_WMMA_LAYER_OFF XEFG_GPU_PROFILER XEFG_RDNA2_DOT4) do reg delete HKCU\Environment /v %%V /f >nul 2>&1
setx XEFG_TEST_REFRESH 1 >nul
reg delete HKCU\Environment /v XEFG_TEST_REFRESH /f >nul 2>&1
echo  Reset done. Restart Steam before normal play.
echo  In the OptiScaler menu press "Reset to defaults" for Network path (or pick DP4A Performance) and Save,
echo  so the game goes back to the automatic choice for RDNA 2.
pause
goto menu

:xefg_pick_log
rem v17r124a: when the game folder is read-only the mod logs under %LOCALAPPDATA%\dlssg-to-xefg (one folder per game)
set "LOG=%HERE%dlssg_to_xefg_intel_is_better.log"
if exist "%LOG%" exit /b 0
for /f "delims=" %%F in ('dir /b /s /o:d "%LOCALAPPDATA%\dlssg-to-xefg\dlssg_to_xefg_intel_is_better.log" 2^>nul') do set "LOG=%%F"
exit /b 0
