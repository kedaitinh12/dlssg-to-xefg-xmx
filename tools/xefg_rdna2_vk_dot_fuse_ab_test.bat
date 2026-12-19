@echo off
setlocal EnableExtensions EnableDelayedExpansion
title XeMFG XMX - RDNA 2 Vulkan dot fuse A/B test (build 476+)

rem Put this file next to dlssg_to_xefg_intel_is_better.dll
set "HERE=%~dp0"
set "LOG=%HERE%dlssg_to_xefg_intel_is_better.log"
call :xefg_pick_log
set "OUT=%HERE%rdna2_dot_fuse_logs"
if not exist "%OUT%" mkdir "%OUT%"

:menu
cls
echo ============================================================
echo  XeMFG XMX - RDNA 2 (RX 6000) Vulkan dot fuse A/B test
echo ============================================================
echo  AMD RX 6000, Windows, VULKAN game (not DX12), VulkanHooks=true
echo  in OptiScaler.ini, same spot and settings for every run, FG 3x.
echo.
echo  Current test variables:
reg query HKCU\Environment 2>nul | findstr /i "XEFG_VK_FUSE_DOTS XEFG_GPU_PROFILER"
echo.
echo   1  Run 1: dot fuse ON  (default)
echo   2  Run 2: dot fuse OFF (XEFG_VK_FUSE_DOTS=0)
echo   3  Run 3: dot fuse ON  again (repeat of run 1)
echo.
echo   S  Save the run you just played
echo   R  Reset (remove all test variables)
echo   Q  Quit
echo.
echo  Do 1, 2, 3 in this order. Press S after EVERY run.
echo.
set "choice="
set /p "choice=Choose: "
if /i "%choice%"=="1" call :set 1 run1_fuse_on & goto done
if /i "%choice%"=="2" call :set 0 run2_fuse_off & goto done
if /i "%choice%"=="3" call :set 1 run3_fuse_on_again & goto done
if /i "%choice%"=="S" goto save
if /i "%choice%"=="R" call :set 1 reset & goto resetdone
if /i "%choice%"=="Q" exit /b 0
goto menu

:set
rem %1 = fuse on(1)/off(0), %2 = run name ("reset" = remove everything)
for %%V in (XEFG_VK_FUSE_DOTS XEFG_GPU_PROFILER) do (
  reg delete HKCU\Environment /v %%V /f >nul 2>&1
)
if not "%~2"=="reset" reg add HKCU\Environment /v XEFG_GPU_PROFILER /t REG_SZ /d 1 /f >nul
if "%~1"=="0" reg add HKCU\Environment /v XEFG_VK_FUSE_DOTS /t REG_SZ /d 0 /f >nul
rem setx broadcasts the change so Explorer/Steam pick up every add and delete above
setx XEFG_TEST_REFRESH 1 >nul
reg delete HKCU\Environment /v XEFG_TEST_REFRESH /f >nul 2>&1
> "%OUT%_current.txt" echo %~2
exit /b 0

:done
echo.
echo  Set. NOW:
echo   1. Fully close the game AND Steam / the launcher (tray icon -^> Exit).
echo   2. Start Steam again, start the game, FG 3x, go to the test spot.
echo   3. Wait 20 s (the first start after an update may stutter while
echo      shaders compile), then stand still for 60 s, camera moving only
echo      a little. Note the FPS. Watch for ghosting, trails or broken frames.
echo   4. Close the game, come back here and press S.
echo  When all 3 runs are saved, press R.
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
set /p "RESULT=Image  C = clean  or  G = ghosting/trails/broken ? "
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
set "VKHOOKS=on"
findstr /c:"VulkanHooks is off" "%LOG%" >nul && set "VKHOOKS=OFF"
set "XVK=no"
findstr /c:"device ready:" "%LOG%" >nul && set "XVK=yes"
set "FUSE=none"
findstr /c:"dot_fuse \"state\":\"on\"" "%LOG%" >nul && set "FUSE=on"
findstr /c:"\"reason\":\"env_off\"" "%LOG%" >nul && set "FUSE=off_env"
findstr /c:"\"reason\":\"not_accelerated\"" "%LOG%" >nul && set "FUSE=NOT_ACCELERATED"
findstr /c:"\"reason\":\"not_amd\"" "%LOG%" >nul && set "FUSE=NOT_AMD"
set /a PROGS=0
set /a PAIRS=0
for /f "delims=" %%L in ('findstr /c:"dot+add pairs" "%LOG%"') do (
  set "LINE=%%L"
  set "LINE=!LINE:*fused =!"
  for /f "tokens=1" %%P in ("!LINE!") do set /a PAIRS+=%%P
  set /a PROGS+=1
)
set "NETPATH=-"
for /f "tokens=*" %%A in ('findstr /c:"Network path:" "%LOG%"') do set "NETPATH=%%A"
set "NETPATH=%NETPATH:*Network path: =%"
set "GPUT=0"
for /f %%C in ('findstr /c:"GPU time (60-frame avg)" "%LOG%" ^| findstr /c:"api=vulkan" ^| find /c /v ""') do set "GPUT=%%C"
set "LASTGT=-"
for /f "tokens=7" %%T in ('findstr /c:"GPU time (60-frame avg)" "%LOG%" ^| findstr /c:"api=vulkan"') do set "LASTGT=%%T"

>> "%OUT%\results.txt" echo %NAME%  build=%BUILD% vulkan_hooks=%VKHOOKS% xvk=%XVK% fuse=%FUSE% fused_programs_logged=%PROGS% fused_pairs_logged=%PAIRS% gpu_time_lines=%GPUT% last_gpu_ms=%LASTGT% path="%NETPATH%"
echo.
echo  Saved %NAME%
echo    build            : %BUILD%
echo    Vulkan hooks     : %VKHOOKS%
echo    xvk device       : %XVK%
echo    dot fuse         : %FUSE%
echo    fused (logged)   : %PROGS% programs, %PAIRS% pairs
echo    Network path     : %NETPATH%
echo    GPU time lines   : %GPUT%  (last: %LASTGT% ms per real frame)
if "%VKHOOKS%"=="OFF" echo  WARNING: VulkanHooks is off in OptiScaler.ini. Set VulkanHooks=true and redo.
if "%XVK%"=="no" echo  WARNING: no Vulkan frame generation device in the log. Is this a Vulkan game? This test does not apply to DX12 games.
if "%FUSE%"=="none" if "%XVK%"=="yes" echo  WARNING: no dot_fuse line. The mod is older than build 476 - update it and redo.
if "%FUSE%"=="NOT_ACCELERATED" echo  NOTE: your driver does not report accelerated dot accumulate, so fuse stays off. Nothing more to test - send this log.
if /i "%RUN%"=="run2_fuse_off" if not "%FUSE%"=="off_env" echo  WARNING: XEFG_VK_FUSE_DOTS=0 did not reach the game. Restart Steam and redo run 2.
if /i not "%RUN%"=="run2_fuse_off" if "%FUSE%"=="off_env" echo  WARNING: the OFF variable was still set. Press the run number again, restart Steam and redo.
if "%GPUT%"=="0" echo  WARNING: no GPU time lines. Restart Steam and redo.
echo.
echo  When all 3 runs are saved, press R, then zip the "rdna2_dot_fuse_logs" folder and send it.
pause
goto menu

:xefg_pick_log
rem v17r124a: when the game folder is read-only the mod logs under %LOCALAPPDATA%\dlssg-to-xefg (one folder per game)
set "LOG=%HERE%dlssg_to_xefg_intel_is_better.log"
if exist "%LOG%" exit /b 0
for /f "delims=" %%F in ('dir /b /s /o:d "%LOCALAPPDATA%\dlssg-to-xefg\dlssg_to_xefg_intel_is_better.log" 2^>nul') do set "LOG=%%F"
exit /b 0
