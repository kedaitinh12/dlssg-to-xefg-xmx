@echo off
setlocal EnableExtensions EnableDelayedExpansion
title XeMFG XMX - CUDA padded splat A/B (v17r74+, build 463)

rem Put this file next to dlssg_to_xefg_intel_is_better.dll
set "HERE=%~dp0"
set "LOG=%HERE%dlssg_to_xefg_intel_is_better.log"
call :xefg_pick_log
set "OUT=%HERE%cuda_pad_splat_logs"
if not exist "%OUT%" mkdir "%OUT%"

:menu
cls
echo ============================================================
echo  XeMFG XMX - CUDA route: padded splat (edge trail fix) A/B
echo ============================================================
echo  NVIDIA RTX, DX12 game, same scene and settings for every run,
echo  FG 2x, same upscaler preset, DLSS-NR off, Network path = CUDA.
echo.
echo  Current test variables:
reg query HKCU\Environment 2>nul | findstr /i "XEFG_SPLAT_PAD XEFG_GPU_PROFILER XEFG_CUDA_LAYER_OFF XEFG_CUDA_FORCE"
echo.
echo   1  Run 1: padded splat OFF (old behaviour, reference)
echo   2  Run 2: padded splat ON (default of this build)
echo.
echo   S  Save the run you just played
echo   R  Reset (remove all test variables)
echo   Q  Quit
echo.
echo  Do 1, then 2. Press S after EVERY run.
echo.
set "choice="
set /p "choice=Choose: "
if /i "%choice%"=="1" call :set "0" run1_pad_off & goto done
if /i "%choice%"=="2" call :set "" run2_pad_on & goto done
if /i "%choice%"=="S" goto save
if /i "%choice%"=="R" call :set "" reset & goto resetdone
if /i "%choice%"=="Q" exit /b 0
goto menu

:set
rem %1 = XEFG_SPLAT_PAD value ("" = unset = default on), %2 = run name ("reset" = remove everything)
for %%V in (XEFG_SPLAT_PAD XEFG_CUDA_LAYER_OFF XEFG_GPU_PROFILER XEFG_CUDA_FORCE) do (
  reg delete HKCU\Environment /v %%V /f >nul 2>&1
)
if not "%~2"=="reset" (
  reg add HKCU\Environment /v XEFG_GPU_PROFILER /t REG_SZ /d 1 /f >nul
  if not "%~1"=="" reg add HKCU\Environment /v XEFG_SPLAT_PAD /t REG_SZ /d "%~1" /f >nul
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
echo   2. Start Steam again, start the game, FG 2x, go to the SAME test spot.
echo   3. Drive / move for about 60 s the same way each run.
echo      Watch the edges of the car and moving objects for trails.
echo      Record a short clip of each run if you can.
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
set "PAD=no_line"
findstr /c:"\"padSplat\":true" "%LOG%" >nul && set "PAD=on"
findstr /c:"\"padSplat\":false" "%LOG%" >nul && set "PAD=off"
findstr /c:"\"padSplat\":true" "%LOG%" >nul && findstr /c:"\"padSplat\":false" "%LOG%" >nul && set "PAD=mixed"
set "SMALL=?"
findstr /c:"\"smallInputs\":true" "%LOG%" >nul && set "SMALL=yes"
findstr /c:"\"smallInputs\":false" "%LOG%" >nul && set "SMALL=no"
set "SWAP=no"
findstr /c:"cuda_padded_splat" "%LOG%" >nul && set "SWAP=yes"
set "NEWBUILD=no"
findstr /c:"splat_inputs" "%LOG%" >nul && set "NEWBUILD=yes"
set "GPUT=0"
for /f %%C in ('findstr /c:"GPU time (60-frame avg)" "%LOG%" ^| find /c /v ""') do set "GPUT=%%C"
set "LASTGT=-"
for /f "tokens=7" %%T in ('findstr /c:"GPU time (60-frame avg)" "%LOG%"') do set "LASTGT=%%T"
set "FALLBACK=no"
findstr /c:"cuda_route_fault" "%LOG%" >nul && set "FALLBACK=YES"

>> "%OUT%\results.txt" echo %NAME%  build=%BUILD% build463=%NEWBUILD% cuda=%CUDA% smallInputs=%SMALL% padSplat=%PAD% swapped=%SWAP% gpu_time_lines=%GPUT% last_gpu_ms=%LASTGT% fallback=%FALLBACK%
echo.
echo  Saved %NAME%
echo    build            : %BUILD%  (463 or newer: %NEWBUILD%)
echo    CUDA route       : %CUDA%
echo    small inputs     : %SMALL%
echo    padded splat     : %PAD%  (swapped on CUDA: %SWAP%)
echo    GPU time lines   : %GPUT%  (last: %LASTGT% ms per real frame)
echo    CUDA fault       : %FALLBACK%
if "%FALLBACK%"=="YES" echo  WARNING: the CUDA route hit a fault and turned itself off mid-session. Send the log.
if "%NEWBUILD%"=="no" echo  WARNING: this build is older than 463 (v17r74). Install a newer one and redo this run.
if "%CUDA%"=="LATCHED_OFF" echo  WARNING: CUDA was switched off because an earlier session crashed. Send the log, then press R.
if "%CUDA%"=="no" echo  WARNING: the CUDA route was not active. Check the Network path and send the log anyway.
if "%GPUT%"=="0" echo  WARNING: no GPU time lines - Steam was probably not restarted. Redo this run.
if "%SMALL%"=="no" echo  NOTE: the game gives full-size motion vectors here, so the fix does not apply. Send the log anyway.
if /i "%RUN%"=="run1_pad_off" if not "%PAD%"=="off" echo  WARNING: padding was not off in run 1. Press 1 again, restart Steam and redo.
if /i "%RUN%"=="run2_pad_on" if "%SMALL%"=="yes" if not "%SWAP%"=="yes" echo  WARNING: padding did not reach the CUDA route in run 2. Press 2 again, restart Steam and redo.
echo.
echo  When both runs are saved, press R, then zip the "cuda_pad_splat_logs" folder and send it.
pause
goto menu

:xefg_pick_log
rem v17r124a: when the game folder is read-only the mod logs under %LOCALAPPDATA%\dlssg-to-xefg (one folder per game)
set "LOG=%HERE%dlssg_to_xefg_intel_is_better.log"
if exist "%LOG%" exit /b 0
for /f "delims=" %%F in ('dir /b /s /o:d "%LOCALAPPDATA%\dlssg-to-xefg\dlssg_to_xefg_intel_is_better.log" 2^>nul') do set "LOG=%%F"
exit /b 0
