@echo off
setlocal EnableExtensions EnableDelayedExpansion
title XeMFG XMX - RTX test on build 467 (DLSSG edge fix A/B + XeFG output)

rem Put this file next to dlssg_to_xefg_intel_is_better.dll
set "HERE=%~dp0"
set "LOG=%HERE%dlssg_to_xefg_intel_is_better.log"
call :xefg_pick_log
set "OUT=%HERE%rtx_build467_logs"
if not exist "%OUT%" mkdir "%OUT%"

:menu
cls
echo ============================================================
echo  XeMFG XMX - NVIDIA RTX test, build 467
echo ============================================================
echo  DX12, same spot and settings every run, FG 2x, DLSS-NR off,
echo  your usual DLSS preset, Network path = CUDA (default).
echo.
echo  Current test variables:
reg query HKCU\Environment 2>nul | findstr /i "XEFG_SPLAT_PAD XEFG_GPU_PROFILER XEFG_HOST XEFG_TENSOR_CORES XEFG_CUDA_LAYER_OFF XEFG_CUDA_FORCE"
echo.
echo   1  Run 1: FG Output = DLSSG, edge fix OFF (XEFG_SPLAT_PAD=0)
echo   2  Run 2: FG Output = DLSSG, edge fix ON (default)
echo   3  Run 3: FG Output = XeFG (the mod attaches by itself)
echo.
echo   S  Save the run you just played
echo   R  Reset (remove all test variables)
echo   Q  Quit
echo.
echo  Do 1, 2, 3 in order. Press S after EVERY run.
echo.
set "choice="
set /p "choice=Choose: "
if /i "%choice%"=="1" call :set "0" run1_dlssg_pad_off & set "WANT=DLSSG" & goto done
if /i "%choice%"=="2" call :set "" run2_dlssg_pad_on & set "WANT=DLSSG" & goto done
if /i "%choice%"=="3" call :set "" run3_xefg_output & set "WANT=XeFG" & goto done
if /i "%choice%"=="S" goto save
if /i "%choice%"=="R" call :set "" reset & goto resetdone
if /i "%choice%"=="Q" exit /b 0
goto menu

:set
rem %1 = XEFG_SPLAT_PAD ("" = unset = default on), %2 = run name ("reset" = remove everything)
for %%V in (XEFG_SPLAT_PAD XEFG_GPU_PROFILER XEFG_HOST XEFG_TENSOR_CORES XEFG_CUDA_LAYER_OFF XEFG_CUDA_FORCE) do (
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
echo   2. Start Steam again, start the game in DX12.
echo   3. In the OptiScaler menu set FG Output = %WANT%, FG 2x. Restart the game if you changed it.
echo   4. Go to the test spot. Part 1 (20-30 s): move and pan the camera, watch the edges
echo      of your character, enemies and the HUD for trails. Part 2 (60 s): stand still,
echo      move the camera only a little, note the FPS at the end.
echo   5. Close the game, come back here and press S.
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
set /p "FPS=FPS you saw at the end of part 2 (number): "
set "RESULT="
set /p "RESULT=Image in part 1  C = clean  or  G = ghosting/trails ? "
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
set "NEWBUILD=no"
findstr /c:"xefg_host \"attach\"" "%LOG%" >nul && set "NEWBUILD=yes"
set "PATHUSED=none"
findstr /c:"Creating XeFG context:" "%LOG%" >nul && set "PATHUSED=DLSSG"
findstr /c:"xefg_host_init" "%LOG%" >nul && set "PATHUSED=XeFG"
findstr /c:"Creating XeFG context:" "%LOG%" >nul && findstr /c:"xefg_host_init" "%LOG%" >nul && set "PATHUSED=both"
set "CUDA=no"
findstr /c:"cuda_route \"state\":\"active\"" "%LOG%" >nul && set "CUDA=active"
findstr /c:"Host CUDA tensor-core route ready" "%LOG%" >nul && set "CUDA=active"
findstr /c:"cuda_route \"state\":\"latched_off\"" "%LOG%" >nul && set "CUDA=LATCHED_OFF"
set "FAULT=no"
findstr /c:"cuda_route_fault" "%LOG%" >nul && set "FAULT=YES"
set "SMALL=?"
findstr /c:"\"smallInputs\":true" "%LOG%" >nul && set "SMALL=yes"
findstr /c:"\"smallInputs\":false" "%LOG%" >nul && set "SMALL=no"
set "PAD=-"
findstr /c:"\"padSplat\":false" "%LOG%" >nul && set "PAD=off"
findstr /c:"\"padSplat\":true" "%LOG%" >nul && set "PAD=on"
set "SWAP=no"
findstr /c:"cuda_padded_splat" "%LOG%" >nul && set "SWAP=yes"
set "ATTACH=none"
findstr /c:"xefg_host \"attach\":\"auto_detour\"" "%LOG%" >nul && set "ATTACH=auto_detour"
findstr /c:"xefg_host \"attach\":\"skipped\"" "%LOG%" >nul && set "ATTACH=skipped"
set "GPUT=0"
for /f %%C in ('findstr /c:"GPU time (60-frame avg)" "%LOG%" ^| find /c /v ""') do set "GPUT=%%C"
set "LASTGT=-"
for /f "tokens=7" %%T in ('findstr /c:"GPU time (60-frame avg)" "%LOG%"') do set "LASTGT=%%T"

>> "%OUT%\results.txt" echo %NAME%  build=%BUILD% build467=%NEWBUILD% path=%PATHUSED% cuda=%CUDA% fault=%FAULT% smallInputs=%SMALL% padSplat=%PAD% swapped=%SWAP% attach=%ATTACH% gpu_time_lines=%GPUT% last_gpu_ms=%LASTGT%
echo.
echo  Saved %NAME%
echo    build            : %BUILD%  (467 or newer: %NEWBUILD%)
echo    FG path used     : %PATHUSED%
echo    CUDA route       : %CUDA%   (fault: %FAULT%)
echo    small inputs     : %SMALL%
echo    edge fix         : %PAD%  (active on CUDA: %SWAP%)
echo    XeFG host attach : %ATTACH%
echo    GPU time lines   : %GPUT%  (last: %LASTGT% ms per real frame)
if "%NEWBUILD%"=="no" echo  WARNING: this build is older than 467. Install a newer one and redo this run.
if "%PATHUSED%"=="none" echo  WARNING: frame generation did not run through the mod. Is the game in DX12 and FG on? Redo this run.
if "%CUDA%"=="LATCHED_OFF" echo  WARNING: CUDA was switched off because an earlier session crashed. Send the log, then press R.
if "%FAULT%"=="YES" echo  WARNING: the CUDA route hit a fault and turned itself off. Send the log.
if "%GPUT%"=="0" echo  WARNING: no GPU time lines - Steam was probably not restarted. Redo this run.
if "%SMALL%"=="no" if /i not "%RUN%"=="run3_xefg_output" echo  NOTE: this game gives full-size motion vectors, so the edge fix does not apply here. Runs 1 and 2 will look the same; that is expected.
if /i "%RUN%"=="run1_dlssg_pad_off" if not "%PATHUSED%"=="DLSSG" echo  WARNING: run 1 needs FG Output = DLSSG. Fix it in the OptiScaler menu and redo.
if /i "%RUN%"=="run2_dlssg_pad_on" if not "%PATHUSED%"=="DLSSG" echo  WARNING: run 2 needs FG Output = DLSSG. Fix it in the OptiScaler menu and redo.
if /i "%RUN%"=="run1_dlssg_pad_off" if "%PAD%"=="on" echo  WARNING: the edge fix was not off in run 1. Press 1 again, restart Steam and redo.
if /i "%RUN%"=="run2_dlssg_pad_on" if "%SMALL%"=="yes" if not "%SWAP%"=="yes" echo  WARNING: the edge fix did not reach the CUDA route in run 2. Press 2 again, restart Steam and redo.
if /i "%RUN%"=="run3_xefg_output" if not "%PATHUSED%"=="XeFG" echo  WARNING: run 3 needs FG Output = XeFG. Fix it in the OptiScaler menu, restart the game and redo.
if /i "%RUN%"=="run3_xefg_output" if not "%ATTACH%"=="auto_detour" echo  WARNING: the mod did not attach to XeFG output. Send the log anyway.
echo.
echo  When all 3 runs are saved, press R, then zip the "rtx_build467_logs" folder and send it.
pause
goto menu

:xefg_pick_log
rem v17r124a: when the game folder is read-only the mod logs under %LOCALAPPDATA%\dlssg-to-xefg (one folder per game)
set "LOG=%HERE%dlssg_to_xefg_intel_is_better.log"
if exist "%LOG%" exit /b 0
for /f "delims=" %%F in ('dir /b /s /o:d "%LOCALAPPDATA%\dlssg-to-xefg\dlssg_to_xefg_intel_is_better.log" 2^>nul') do set "LOG=%%F"
exit /b 0
