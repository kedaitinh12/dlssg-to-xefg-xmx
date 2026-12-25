@echo off
setlocal EnableExtensions EnableDelayedExpansion
title XeMFG XMX - RTX CUDA Flow layer A/B (v17r64+)

rem Put this file next to dlssg_to_xefg_intel_is_better.dll
set "HERE=%~dp0"
set "LOG=%HERE%dlssg_to_xefg_intel_is_better.log"
call :xefg_pick_log
set "OUT=%HERE%rtx_cuda_flow_logs"
if not exist "%OUT%" mkdir "%OUT%"
rem The three Flow layers some builds keep on shaders (bits 11-13 of the 17-layer table)
set "FLOWOFF=fc1b8a04,3459485,3452733"

:menu
cls
echo ============================================================
echo  XeMFG XMX - RTX CUDA tensor-core route: Flow layers A/B
echo ============================================================
echo  NVIDIA RTX, DX12 game, same scene and settings for every run,
echo  FG 3x, your usual Network path (the log must show CUDA active).
echo.
echo  Current test variables:
reg query HKCU\Environment 2>nul | findstr /i "XEFG_CUDA_LAYER_OFF XEFG_GPU_PROFILER XEFG_CUDA_FORCE"
echo.
echo   1  Run 1: all layers on CUDA (reference)
echo   2  Run 2: the 3 Flow layers back on shaders (%FLOWOFF%)
echo.
echo   S  Save the run you just played
echo   R  Reset (remove all test variables)
echo   Q  Quit
echo.
echo  Do 1, then 2. Press S after EVERY run.
echo.
set "choice="
set /p "choice=Choose: "
if /i "%choice%"=="1" call :set "" run1_all_cuda & goto done
if /i "%choice%"=="2" call :set "%FLOWOFF%" run2_flow_on_shaders & goto done
if /i "%choice%"=="S" goto save
if /i "%choice%"=="R" call :set "" reset & goto resetdone
if /i "%choice%"=="Q" exit /b 0
goto menu

:set
rem %1 = XEFG_CUDA_LAYER_OFF value ("" = unset), %2 = run name ("reset" = remove everything)
for %%V in (XEFG_CUDA_LAYER_OFF XEFG_GPU_PROFILER XEFG_CUDA_FORCE) do (
  reg delete HKCU\Environment /v %%V /f >nul 2>&1
)
if not "%~2"=="reset" (
  reg add HKCU\Environment /v XEFG_GPU_PROFILER /t REG_SZ /d 1 /f >nul
  if not "%~1"=="" reg add HKCU\Environment /v XEFG_CUDA_LAYER_OFF /t REG_SZ /d "%~1" /f >nul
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
echo   2. Start Steam again, start the game, FG 3x, go to the test scene.
echo   3. Stand in one spot for about 60 s (move the camera only a little).
echo      Note the FPS and watch for ghosting / trails.
echo   4. Close the game, come back here and press S.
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
set "CUDA=no"
findstr /c:"cuda_route \"state\":\"active\"" "%LOG%" >nul && set "CUDA=active"
findstr /c:"cuda_route \"state\":\"latched_off\"" "%LOG%" >nul && set "CUDA=LATCHED_OFF"
set "MASK=none"
findstr /c:"cuda_layer_mask" "%LOG%" >nul && set "MASK=set"
set "GPUT=0"
for /f %%C in ('findstr /c:"GPU time (60-frame avg)" "%LOG%" ^| find /c /v ""') do set "GPUT=%%C"
set "LASTGT=-"
for /f "tokens=7" %%T in ('findstr /c:"GPU time (60-frame avg)" "%LOG%"') do set "LASTGT=%%T"
set "FALLBACK=no"
findstr /c:"cuda_route_fault" "%LOG%" >nul && set "FALLBACK=YES"

>> "%OUT%\results.txt" echo %NAME%  build=%BUILD% cuda=%CUDA% mask=%MASK% gpu_time_lines=%GPUT% last_gpu_ms=%LASTGT% fallback=%FALLBACK%
echo.
echo  Saved %NAME%
echo    build            : %BUILD%
echo    CUDA route       : %CUDA%
echo    layer mask       : %MASK%
echo    GPU time lines   : %GPUT%  (last: %LASTGT% ms per real frame)
echo    CUDA fault       : %FALLBACK%
if "%FALLBACK%"=="YES" echo  WARNING: the CUDA route hit a fault and turned itself off mid-session. Send the log.
if "%CUDA%"=="LATCHED_OFF" echo  WARNING: CUDA was switched off because an earlier session crashed. Send the log, then press R.
if "%CUDA%"=="no" echo  WARNING: the CUDA route was not active. Check the Network path and send the log anyway.
if "%GPUT%"=="0" echo  WARNING: no GPU time lines - Steam was probably not restarted. Redo this run.
if /i "%RUN%"=="run2_flow_on_shaders" if "%MASK%"=="none" echo  WARNING: the layer mask did not reach the game. Restart Steam and redo run 2.
if /i "%RUN%"=="run1_all_cuda" if "%MASK%"=="set" echo  WARNING: a layer mask was still set in run 1. Press R, then 1, restart Steam and redo.
echo.
echo  When both runs are saved, press R, then zip the "rtx_cuda_flow_logs" folder and send it.
pause
goto menu

:xefg_pick_log
rem v17r124a: when the game folder is read-only the mod logs under %LOCALAPPDATA%\dlssg-to-xefg (one folder per game)
set "LOG=%HERE%dlssg_to_xefg_intel_is_better.log"
if exist "%LOG%" exit /b 0
for /f "delims=" %%F in ('dir /b /s /o:d "%LOCALAPPDATA%\dlssg-to-xefg\dlssg_to_xefg_intel_is_better.log" 2^>nul') do set "LOG=%%F"
exit /b 0
