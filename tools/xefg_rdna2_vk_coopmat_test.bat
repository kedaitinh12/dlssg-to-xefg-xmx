@echo off
setlocal EnableExtensions EnableDelayedExpansion
title XeMFG XMX - RDNA 2 Vulkan cooperative matrix opt-in test (v17r64+)

rem Put this file next to dlssg_to_xefg_intel_is_better.dll
set "HERE=%~dp0"
set "LOG=%HERE%dlssg_to_xefg_intel_is_better.log"
call :xefg_pick_log
set "OUT=%HERE%rdna2_coopmat_logs"
if not exist "%OUT%" mkdir "%OUT%"

:menu
cls
echo ============================================================
echo  XeMFG XMX - RDNA 2 (RX 6000) Vulkan cooperative matrix test
echo ============================================================
echo  AMD RX 6000, Windows, VULKAN game, VulkanHooks=true in OptiScaler.ini,
echo  same scene and settings for every run, FG 3x.
echo.
echo  Current test variables:
reg query HKCU\Environment 2>nul | findstr /i "XEFG_RDNA2_COOPMAT XEFG_GPU_PROFILER"
echo.
echo   1  Run 1: cooperative matrix opt-in (XEFG_RDNA2_COOPMAT=1)
echo   2  Run 2: default (DP4a, reference)
echo.
echo   S  Save the run you just played
echo   R  Reset (remove all test variables)
echo   Q  Quit
echo.
echo  Do 1, then 2. Press S after EVERY run.
echo.
set "choice="
set /p "choice=Choose: "
if /i "%choice%"=="1" call :set 1 run1_coopmat_optin & goto done
if /i "%choice%"=="2" call :set 0 run2_default_dp4a & goto done
if /i "%choice%"=="S" goto save
if /i "%choice%"=="R" call :set 0 reset & goto resetdone
if /i "%choice%"=="Q" exit /b 0
goto menu

:set
rem %1 = opt-in on(1)/off(0), %2 = run name ("reset" = remove everything)
for %%V in (XEFG_RDNA2_COOPMAT XEFG_GPU_PROFILER) do (
  reg delete HKCU\Environment /v %%V /f >nul 2>&1
)
if not "%~2"=="reset" reg add HKCU\Environment /v XEFG_GPU_PROFILER /t REG_SZ /d 1 /f >nul
if "%~1"=="1" reg add HKCU\Environment /v XEFG_RDNA2_COOPMAT /t REG_SZ /d 1 /f >nul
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
echo   3. Play ~30 s: pan the camera fast, watch edges of moving objects,
echo      characters and the HUD for ghosting / trails. Note the FPS.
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
set "VKHOOKS=on"
findstr /c:"VulkanHooks is off" "%LOG%" >nul && set "VKHOOKS=OFF"
REM On RDNA 2 the driver's cooperative matrix is only enabled on the device when the opt-in reached the game.
REM "rdna2_optin" is only logged when the driver has no extension, so look for the device line too.
set "OPTIN=no"
findstr /c:"\"rdna2_optin\":true" "%LOG%" >nul && set "OPTIN=yes"
findstr /c:"VK_KHR_cooperative_matrix enabled" "%LOG%" >nul && set "OPTIN=yes"
set "COOP=off"
findstr /c:"coopmat_device" "%LOG%" >nul && set "COOP=installed"
findstr /c:"coopmat ready" "%LOG%" >nul && set "COOP=installed"
findstr /c:"Vulkan cooperative matrix (WMMA/XMX): on" "%LOG%" >nul && set "COOP=ACTIVE"
findstr /c:"\"reason\":\"no_extension\"" "%LOG%" >nul && set "COOP=NO_EXTENSION"
findstr /c:"Vulkan cooperative matrix skipped on AMD RDNA 2" "%LOG%" >nul && set "COOP=blocked"
set "PARITY=-"
findstr /c:"\"status\":\"ok\",\"program\"" "%LOG%" >nul && set "PARITY=ok"
findstr /c:"rdna2_parity_mismatch" "%LOG%" >nul && set "PARITY=MISMATCH"
set "GPUT=0"
for /f %%C in ('findstr /c:"GPU time (60-frame avg)" "%LOG%" ^| find /c /v ""') do set "GPUT=%%C"
set "LASTGT=-"
for /f "tokens=7" %%T in ('findstr /c:"GPU time (60-frame avg)" "%LOG%"') do set "LASTGT=%%T"

>> "%OUT%\results.txt" echo %NAME%  build=%BUILD% vulkan_hooks=%VKHOOKS% optin=%OPTIN% coopmat=%COOP% parity=%PARITY% gpu_time_lines=%GPUT% last_gpu_ms=%LASTGT%
echo.
echo  Saved %NAME%
echo    build            : %BUILD%
echo    Vulkan hooks     : %VKHOOKS%
echo    opt-in seen      : %OPTIN%
echo    coopmat          : %COOP%  (ACTIVE = model 16 ran on it; installed = available but not used)
echo    parity           : %PARITY%
echo    GPU time lines   : %GPUT%  (last: %LASTGT% ms per real frame)
if "%VKHOOKS%"=="OFF" echo  WARNING: VulkanHooks is off in OptiScaler.ini. Set VulkanHooks=true and redo.
if /i "%RUN%"=="run1_coopmat_optin" if "%OPTIN%"=="no" echo  WARNING: the opt-in did not reach the game. Restart Steam and redo run 1.
if /i "%RUN%"=="run1_coopmat_optin" if "%COOP%"=="installed" echo  NOTE: cooperative matrix is available but was not used. Set Network path = WMMA in the menu and redo run 1.
if /i "%RUN%"=="run1_coopmat_optin" if "%COOP%"=="NO_EXTENSION" echo  NOTE: your driver has no cooperative matrix on this GPU. Nothing more to test - send the log.
if "%PARITY%"=="MISMATCH" echo  NOTE: the parity guard switched cooperative matrix off. That is the result we need - SEND THIS LOG.
if /i "%RUN%"=="run2_default_dp4a" if "%OPTIN%"=="yes" echo  WARNING: the opt-in was still on in run 2. Press R, then 2, restart Steam and redo.
echo.
echo  When both runs are saved, press R, then zip the "rdna2_coopmat_logs" folder and send it.
pause
goto menu

:xefg_pick_log
rem v17r124a: when the game folder is read-only the mod logs under %LOCALAPPDATA%\dlssg-to-xefg (one folder per game)
set "LOG=%HERE%dlssg_to_xefg_intel_is_better.log"
if exist "%LOG%" exit /b 0
for /f "delims=" %%F in ('dir /b /s /o:d "%LOCALAPPDATA%\dlssg-to-xefg\dlssg_to_xefg_intel_is_better.log" 2^>nul') do set "LOG=%%F"
exit /b 0
