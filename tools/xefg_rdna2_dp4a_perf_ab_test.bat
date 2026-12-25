@echo off
setlocal EnableExtensions EnableDelayedExpansion
title XeMFG XMX - RDNA 2 Fallback vs DP4A Performance A/B (build 461+)

rem Put this file next to dlssg_to_xefg_intel_is_better.dll
set "HERE=%~dp0"
set "LOG=%HERE%dlssg_to_xefg_intel_is_better.log"
call :xefg_pick_log
set "OUT=%HERE%rdna2_dp4a_perf_logs"
if not exist "%OUT%" mkdir "%OUT%"

:menu
cls
echo ============================================================
echo  XeMFG XMX - RDNA 2 (RX 6000): Fallback vs DP4A Performance
echo ============================================================
echo  AMD RX 6000, DX12 game, same scene and settings for every run, FG 3x.
echo  You switch the Network path in the OptiScaler menu between runs.
echo.
echo  Current test variables:
reg query HKCU\Environment 2>nul | findstr /i "XEFG_GPU_PROFILER XEFG_SHARE_FLOWS XEFG_SPLAT_PAD XEFG_DP4A_PORT DLSSG_TO_XEFG_PORT XEFG_DP4A_PERFORMANCE_FORCE"
echo.
echo   1  Run 1: Network path = Fallback (DP4a)
echo   2  Run 2: Network path = DP4A Performance
echo.
echo   S  Save the run you just played
echo   R  Reset (remove all test variables)
echo   Q  Quit
echo.
echo  Do 1, then 2. Press S after EVERY run.
echo.
set "choice="
set /p "choice=Choose: "
if /i "%choice%"=="1" call :set run1_fallback & set "WANT=Fallback (DP4a)" & goto done
if /i "%choice%"=="2" call :set run2_dp4a_performance & set "WANT=DP4A Performance" & goto done
if /i "%choice%"=="S" goto save
if /i "%choice%"=="R" call :set reset & goto resetdone
if /i "%choice%"=="Q" exit /b 0
goto menu

:set
rem %1 = run name ("reset" = remove everything). ShareFlows / splat / port / force overrides are removed so both paths use their defaults.
for %%V in (XEFG_GPU_PROFILER XEFG_SHARE_FLOWS XEFG_SPLAT_PAD DLSSG_TO_XEFG_PADDED_SPLAT XEFG_DP4A_PORT DLSSG_TO_XEFG_PORT XEFG_DP4A_PERFORMANCE_FORCE) do (
  reg delete HKCU\Environment /v %%V /f >nul 2>&1
)
if not "%~1"=="reset" reg add HKCU\Environment /v XEFG_GPU_PROFILER /t REG_SZ /d 1 /f >nul
rem setx broadcasts the change so Explorer/Steam pick up every add and delete above
setx XEFG_TEST_REFRESH 1 >nul
reg delete HKCU\Environment /v XEFG_TEST_REFRESH /f >nul 2>&1
> "%OUT%_current.txt" echo %~1
exit /b 0

:done
echo.
echo  Set. NOW:
echo   1. Fully close the game AND Steam / the launcher (tray icon -^> Exit).
echo   2. Start Steam again, start the game.
echo   3. In the OptiScaler menu set Network path = %WANT%, FG 3x.
echo   4. Restart the game once so the log starts clean, go to the test scene.
echo   5. Stand in one spot for about 60 s (move the camera only a little).
echo      Note the FPS and watch for ghosting / trails.
echo   6. Close the game, come back here and press S.
echo  When both runs are saved, press R.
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

set /a N=0
if exist "%OUT%\results.txt" for /f %%L in ('type "%OUT%\results.txt" ^| find /c /v ""') do set /a N=%%L
set /a N+=1
set "NAME=%N%_%RUN%_%FPS%fps_%TAG%"
copy /y "%LOG%" "%OUT%\%NAME%.log" >nul

set "BUILD=unknown"
for /f "tokens=5-8" %%A in ('findstr /c:"Session: build" "%LOG%"') do set "BUILD=%%A %%B %%C %%D"
set "BUILD=%BUILD:,=%"
REM The DX12 path writes these results; a Vulkan game never does
set "VKGAME=no"
if exist "%LOG%" findstr /c:"Vulkan XeFG context" "%LOG%" >nul && set "VKGAME=yes"
set "NETPATH=other"
if "%VKGAME%"=="yes" set "NETPATH=vulkan_game"
findstr /c:"Network path: Fallback (DP4a), model 18" "%LOG%" >nul && set "NETPATH=fallback"
findstr /c:"Network path: DP4A Performance, model 18" "%LOG%" >nul && set "NETPATH=dp4a_performance"
set "SAWFB=no" & set "SAWDP=no"
findstr /c:"Network path: Fallback (DP4a), model 18" "%LOG%" >nul && set "SAWFB=yes"
findstr /c:"Network path: DP4A Performance, model 18" "%LOG%" >nul && set "SAWDP=yes"
if "%SAWFB%%SAWDP%"=="yesyes" set "NETPATH=MIXED"
set "FLAGS=-"
for /f "tokens=3*" %%A in ('findstr /c:"dp4a_performance \"matrix\"" "%LOG%"') do set "FLAGS=%%B"
for /f "tokens=3*" %%A in ('findstr /c:"fallback \"share_flows\"" "%LOG%"') do set "FLAGS=%%B"
set "PORT=none"
findstr /c:"\"port\":\"dot\"" "%LOG%" >nul && set "PORT=partial"
set /a NPARTS=0
findstr /c:"dp4a_port_active" "%LOG%" | findstr /c:"\"part\":\"coarse\"" >nul && set /a NPARTS+=1
findstr /c:"dp4a_port_active" "%LOG%" | findstr /c:"\"part\":\"refine\"" >nul && set /a NPARTS+=1
findstr /c:"dp4a_port_active" "%LOG%" | findstr /c:"\"part\":\"unet\"" >nul && set /a NPARTS+=1
if %NPARTS% GTR 0 set "PORT=%NPARTS%/3"
findstr /c:"\"parts\":\"3/3\"" "%LOG%" >nul && set "PORT=3/3"
set "DP4ASTATE=ok"
findstr /c:"dp4a_performance \"state\":\"fell_back\"" "%LOG%" >nul && set "DP4ASTATE=FELL_BACK"
findstr /c:"dp4a_performance \"state\":\"latched_off\"" "%LOG%" >nul && set "DP4ASTATE=LATCHED_OFF"
set "PAD=-"
findstr /c:"\"padSplat\":false" "%LOG%" >nul && set "PAD=off"
findstr /c:"\"padSplat\":true" "%LOG%" >nul && set "PAD=on"
set "GPUT=0"
for /f %%C in ('findstr /c:"GPU time (60-frame avg)" "%LOG%" ^| find /c /v ""') do set "GPUT=%%C"
set "LASTGT=-"
for /f "tokens=7" %%T in ('findstr /c:"GPU time (60-frame avg)" "%LOG%"') do set "LASTGT=%%T"

>> "%OUT%\results.txt" echo %NAME%  build=%BUILD% path=%NETPATH% port=%PORT% dp4a_state=%DP4ASTATE% pad=%PAD% gpu_time_lines=%GPUT% last_gpu_ms=%LASTGT% flags=%FLAGS%
echo.
echo  Saved %NAME%
echo    build            : %BUILD%
echo    Network path     : %NETPATH%
echo    flags            : %FLAGS%
echo    int8 dot port    : %PORT%  (DP4A Performance only)
echo    DP4A Perf state  : %DP4ASTATE%
echo    padded splat     : %PAD%
echo    GPU time lines   : %GPUT%  (last: %LASTGT% ms per real frame)
if "%VKGAME%"=="yes" echo  WARNING: this is a Vulkan game. DP4A Performance and this test are DX12-only - use a DX12 game with DLSS FG.
if "%VKGAME%"=="yes" goto saved_tail
if "%NETPATH%"=="MIXED" echo  WARNING: the Network path changed during this session ^(both Fallback and DP4A Performance^). Set it BEFORE playing, restart the game and redo.
if /i "%RUN%"=="run1_fallback" if not "%NETPATH%"=="fallback" echo  WARNING: Network path was not Fallback (DP4a). Set it in the menu and redo run 1.
if /i "%RUN%"=="run2_dp4a_performance" if not "%NETPATH%"=="dp4a_performance" echo  WARNING: Network path was not DP4A Performance. Set it in the menu and redo run 2.
if /i "%RUN%"=="run2_dp4a_performance" if "%NETPATH%"=="dp4a_performance" if not "%PORT%"=="3/3" echo  WARNING: the int8 dot port is not fully active (%PORT%). Use build 461 or newer and send the log anyway.
if "%DP4ASTATE%"=="FELL_BACK" echo  WARNING: DP4A Performance fell back to Fallback during the run. Send the log.
if "%DP4ASTATE%"=="LATCHED_OFF" echo  WARNING: DP4A Performance was off because an earlier session crashed. Send the log, then press R.
if "%GPUT%"=="0" echo  WARNING: no GPU time lines - Steam was probably not restarted. Redo this run.
:saved_tail
echo.
echo  When both runs are saved, press R, then zip the "rdna2_dp4a_perf_logs" folder and send it.
pause
goto menu

:xefg_pick_log
rem v17r124a: when the game folder is read-only the mod logs under %LOCALAPPDATA%\dlssg-to-xefg (one folder per game)
set "LOG=%HERE%dlssg_to_xefg_intel_is_better.log"
if exist "%LOG%" exit /b 0
for /f "delims=" %%F in ('dir /b /s /o:d "%LOCALAPPDATA%\dlssg-to-xefg\dlssg_to_xefg_intel_is_better.log" 2^>nul') do set "LOG=%%F"
exit /b 0
