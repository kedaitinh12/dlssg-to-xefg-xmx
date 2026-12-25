@echo off
setlocal EnableExtensions EnableDelayedExpansion
title XeMFG XMX - MV edge fix A/B, 5 min per mode (build 482+)

rem Put this file next to dlssg_to_xefg_intel_is_better.dll
set "HERE=%~dp0"
set "LOG=%HERE%dlssg_to_xefg_intel_is_better.log"
call :xefg_pick_log
set "OUT=%HERE%mv_edge_fix_logs"
if not exist "%OUT%" mkdir "%OUT%"

:menu
cls
echo ============================================================
echo  XeMFG XMX - motion-vector edge fix A/B (trails behind objects)
echo ============================================================
echo  NVIDIA RTX, DX12 game, same scene and settings for every run,
echo  FG 3x, same upscaler preset, DLSS-NR off.
echo  Textures ONE step lower than usual (Forza: High instead of Ultra).
echo  OptiScaler.ini: [Log] LogLevel=2. Do NOT change "MV edge fix" in
echo  the OptiScaler menu: this script sets it, the menu would override.
echo.
echo  Current test variables:
reg query HKCU\Environment 2>nul | findstr /i "XEFG_MV_EDGE_FIX XEFG_SPLAT_PAD XEFG_GPU_PROFILER XEFG_CUDA_LAYER_OFF XEFG_CUDA_FORCE"
echo.
echo   1  Run 1: edge fix OFF (reference)
echo   2  Run 2: edge fix mode 1 (edges only)
echo   3  Run 3: edge fix mode 2 (dilate + edges)
echo.
echo   S  Save the run you just played
echo   R  Reset (remove all test variables)
echo   Q  Quit
echo.
echo  Do 1, 2, 3 (5 minutes each). Press S after EVERY run.
echo.
set "choice="
set /p "choice=Choose: "
if /i "%choice%"=="1" call :set "" run1_edge_off & goto done
if /i "%choice%"=="2" call :set "1" run2_edge_mode1 & goto done
if /i "%choice%"=="3" call :set "2" run3_edge_mode2 & goto done
if /i "%choice%"=="S" goto save
if /i "%choice%"=="R" call :set "" reset & goto resetdone
if /i "%choice%"=="Q" exit /b 0
goto menu

:set
rem %1 = XEFG_MV_EDGE_FIX value ("" = unset = off), %2 = run name ("reset" = remove everything)
for %%V in (XEFG_MV_EDGE_FIX XEFG_SPLAT_PAD XEFG_CUDA_LAYER_OFF XEFG_GPU_PROFILER XEFG_CUDA_FORCE) do (
  reg delete HKCU\Environment /v %%V /f >nul 2>&1
)
if not "%~2"=="reset" (
  reg add HKCU\Environment /v XEFG_GPU_PROFILER /t REG_SZ /d 1 /f >nul
  if not "%~1"=="" reg add HKCU\Environment /v XEFG_MV_EDGE_FIX /t REG_SZ /d "%~1" /f >nul
)
rem setx broadcasts the change so Explorer/Steam pick up every add and delete above
setx XEFG_TEST_REFRESH 1 >nul
reg delete HKCU\Environment /v XEFG_TEST_REFRESH /f >nul 2>&1
> "%OUT%_current.txt" echo %~2
exit /b 0

:done
echo.
echo  Set. NOW:
echo   1. Fully close the game AND Steam / the launcher (tray icon -^> Exit).
echo   2. Start Steam again, start the game, FG 3x, go to the SAME test spot.
echo   3. Play 5 MINUTES the same way each run (same route, same car).
echo      Use a timer. Note any stutter and when it started.
echo      Watch the edges of the car and moving objects for trails.
echo      Record a short clip of each run if you can.
echo   4. Close the game, come back here and press S.
echo  When all three runs are saved, press R.
echo.
pause
goto menu

:resetdone
echo.
echo  Reset done. Restart Steam before normal play.
pause
goto menu

:save
call :xefg_pick_log
if not exist "%LOG%" (
  echo  No log found at "%LOG%". Is this file next to the mod DLL?
  pause
  goto menu
)
set "RUN=unnamed"
if exist "%OUT%_current.txt" set /p RUN=<"%OUT%_current.txt"
set "FPS="
set /p "FPS=FPS you saw (number): "
set "RESULT="
set /p "RESULT=Image  C = clean  or  G = ghosting/trails ? "
set "TAG=unknown"
if /i "%RESULT%"=="C" set "TAG=clean"
if /i "%RESULT%"=="G" set "TAG=ghost"
set "STUT="
set /p "STUT=Stutter  N = none  or  minute it started (1-5) ? "
if "%STUT%"=="" set "STUT=?"
if /i "%STUT%"=="N" set "STUT=none"

set /a N=0
if exist "%OUT%\results.txt" for /f %%L in ('type "%OUT%\results.txt" ^| find /c /v ""') do set /a N=%%L
set /a N+=1
set "NAME=%N%_%RUN%_%FPS%fps_%TAG%"
copy /y "%LOG%" "%OUT%\%NAME%.log" >nul
set "OPTI=no"
for %%O in ("%HERE%OptiScaler.log" "%HERE%..\OptiScaler.log") do if exist "%%~fO" if "!OPTI!"=="no" (
  copy /y "%%~fO" "%OUT%\%NAME%_OptiScaler.log" >nul
  set "OPTI=yes"
)

set "BUILD=unknown"
for /f "tokens=5-8" %%A in ('findstr /c:"Session: build" "%LOG%"') do set "BUILD=%%A %%B %%C %%D"
set "BUILD=%BUILD:,=%"
set "CUDA=no"
findstr /c:"cuda_route \"state\":\"active\"" "%LOG%" >nul && set "CUDA=active"
findstr /c:"cuda_route \"state\":\"latched_off\"" "%LOG%" >nul && set "CUDA=LATCHED_OFF"
set "PAD=no_line"
findstr /c:"\"padSplat\":true" "%LOG%" >nul && set "PAD=on"
findstr /c:"\"padSplat\":false" "%LOG%" >nul && set "PAD=off"
findstr /c:"\"padSplat\":true" "%LOG%" >nul && findstr /c:"\"padSplat\":false" "%LOG%" >nul && set "PAD=mixed"
set "SMALL=?"
findstr /c:"\"smallInputs\":true" "%LOG%" >nul && set "SMALL=yes"
findstr /c:"\"smallInputs\":false" "%LOG%" >nul && set "SMALL=no"
set "SWAP=no"
findstr /c:"cuda_padded_splat" "%LOG%" >nul && set "SWAP=yes"
set "EDGE=off"
findstr /c:"mv_edge_fix \"state\":\"active\",\"mode\":1" "%LOG%" >nul && set "EDGE=mode1"
findstr /c:"mv_edge_fix \"state\":\"active\",\"mode\":2" "%LOG%" >nul && set "EDGE=mode2"
findstr /c:"mv_edge_fix \"state\":\"skipped\"" "%LOG%" >nul && set "EDGE=SKIPPED"
set "NEWBUILD=no"
findstr /c:"mv_edge_fix" "%LOG%" >nul && set "NEWBUILD=yes"
if /i "%RUN%"=="run1_edge_off" findstr /c:"xefg_host \"attach\"" "%LOG%" >nul && set "NEWBUILD=maybe"
set "GPUT=0"
for /f %%C in ('findstr /c:"GPU time (60-frame avg)" "%LOG%" ^| find /c /v ""') do set "GPUT=%%C"
set "LASTGT=-"
for /f "tokens=7" %%T in ('findstr /c:"GPU time (60-frame avg)" "%LOG%"') do set "LASTGT=%%T"
set "FALLBACK=no"
findstr /c:"cuda_route_fault" "%LOG%" >nul && set "FALLBACK=YES"
set "RESETS=0"
for /f %%C in ('findstr /c:"fg_reset " "%LOG%" ^| find /c /v ""') do set "RESETS=%%C"
set "STORM=no"
findstr /c:"game_reset_storm" "%LOG%" >nul && set "STORM=YES"
set "VRAMGUARD=0"
for /f %%C in ('findstr /c:"Adaptive VRAM guard engaged" "%LOG%" ^| find /c /v ""') do set "VRAMGUARD=%%C"
set "MAXMIB=?"
for /f %%M in ('powershell -NoProfile -Command "$m=0; Select-String -Path $env:LOG -Pattern 'dxgi_local_mib.:([0-9.]+)','-> ([0-9]+) MiB','\(([0-9]+) MiB /' -AllMatches | ForEach-Object { $_.Matches } | ForEach-Object { $v=[double]$_.Groups[1].Value; if ($v -gt $m) { $m=$v } }; [int]$m"') do set "MAXMIB=%%M"
set "REMOVED=no"
findstr /c:"device removed" "%LOG%" >nul && set "REMOVED=YES"

>> "%OUT%\results.txt" echo %NAME%  build=%BUILD% build474=%NEWBUILD% cuda=%CUDA% smallInputs=%SMALL% padSplat=%PAD% swapped=%SWAP% edge_fix=%EDGE% gpu_time_lines=%GPUT% last_gpu_ms=%LASTGT% fallback=%FALLBACK% fg_reset=%RESETS% reset_storm=%STORM% max_vram_mib=%MAXMIB% vram_guard=%VRAMGUARD% device_removed=%REMOVED% stutter=%STUT% optiscaler_log=%OPTI%
echo.
echo  Saved %NAME%
echo    build            : %BUILD%  (474 or newer: %NEWBUILD%)
echo    CUDA route       : %CUDA%
echo    small inputs     : %SMALL%
echo    padded splat     : %PAD%  (swapped on CUDA: %SWAP%)
echo    MV edge fix      : %EDGE%
echo    GPU time lines   : %GPUT%  (last: %LASTGT% ms per real frame)
echo    CUDA fault       : %FALLBACK%
echo    fg_reset lines   : %RESETS%  (reset storm: %STORM%)
echo    max VRAM seen    : %MAXMIB% MiB  (VRAM guard engaged: %VRAMGUARD%x)
echo    device removed   : %REMOVED%
echo    stutter          : %STUT%
echo    OptiScaler.log   : %OPTI%
if "%FALLBACK%"=="YES" echo  WARNING: the CUDA route hit a fault and turned itself off mid-session. Send the log.
if "%NEWBUILD%"=="no" echo  WARNING: this build is older than 474. Install a newer one and redo this run.
if "%REMOVED%"=="YES" echo  WARNING: the GPU device was removed (crash/hang). Send this log even if the run looked fine.
if "%OPTI%"=="no" echo  Note: OptiScaler.log not found next to this file; send it by hand if you can.
if "%CUDA%"=="LATCHED_OFF" echo  WARNING: CUDA was switched off because an earlier session crashed. Send the log, then press R.
if "%CUDA%"=="no" echo  WARNING: the CUDA route was not active. Check the Network path and send the log anyway.
if /i "%RUN%"=="run1_edge_off" if not "%EDGE%"=="off" echo  WARNING: the edge fix was not off in run 1. Press 1 again, restart Steam and redo.
if /i "%RUN%"=="run2_edge_mode1" if not "%EDGE%"=="mode1" echo  WARNING: edge fix mode 1 was not active (%EDGE%). Restart Steam and redo run 2; send the log if it says SKIPPED.
if /i "%RUN%"=="run3_edge_mode2" if not "%EDGE%"=="mode2" echo  WARNING: edge fix mode 2 was not active (%EDGE%). Restart Steam and redo run 3; send the log if it says SKIPPED.
if "%GPUT%"=="0" echo  WARNING: no GPU time lines - Steam was probably not restarted. Redo this run.
echo.
echo  When all three runs are saved, press R, then zip the "mv_edge_fix_logs" folder and send it.
pause
goto menu

:xefg_pick_log
rem v17r124a: when the game folder is read-only the mod logs under %LOCALAPPDATA%\dlssg-to-xefg (one folder per game)
set "LOG=%HERE%dlssg_to_xefg_intel_is_better.log"
if exist "%LOG%" exit /b 0
for /f "delims=" %%F in ('dir /b /s /o:d "%LOCALAPPDATA%\dlssg-to-xefg\dlssg_to_xefg_intel_is_better.log" 2^>nul') do set "LOG=%%F"
exit /b 0
