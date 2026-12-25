@echo off
setlocal EnableExtensions EnableDelayedExpansion
title XeMFG XMX - RDNA 3 Vulkan coopmat ISA stats (build 484+)

rem Put this file and xefg_rdna3_isa_stats_summary.ps1 next to dlssg_to_xefg_intel_is_better.dll
set "HERE=%~dp0"
set "LOG=%HERE%dlssg_to_xefg_intel_is_better.log"
call :xefg_pick_log
set "OUT=%HERE%rdna3_isa_logs"
set "PS1=%HERE%xefg_rdna3_isa_stats_summary.ps1"
if not exist "%OUT%" mkdir "%OUT%"

:menu
cls
echo ============================================================
echo  XeMFG XMX - RDNA 3 Vulkan coopmat ISA statistics
echo ============================================================
echo  Radeon RX 7000 (RDNA 3), DX12 or Vulkan game, Windows.
echo  OptiScaler menu: Network path = WMMA (model 16), FG 3x.
echo  This only reads shader statistics; image and FPS are unchanged.
echo.
echo  Current test variables:
reg query HKCU\Environment 2>nul | findstr /i "XEFG_VK_ISA_STATS"
echo.
echo   1  Turn ISA statistics ON
echo   S  Save the run you just played
echo   R  Reset (remove the variable) - do this when done
echo   Q  Quit
echo.
set "choice="
set /p "choice=Choose: "
if /i "%choice%"=="1" call :set 1 & goto done
if /i "%choice%"=="S" goto save
if /i "%choice%"=="R" call :set reset & goto resetdone
if /i "%choice%"=="Q" exit /b 0
goto menu

:set
reg delete HKCU\Environment /v XEFG_VK_ISA_STATS /f >nul 2>&1
if not "%~1"=="reset" reg add HKCU\Environment /v XEFG_VK_ISA_STATS /t REG_SZ /d 1 /f >nul
rem setx broadcasts the change so Explorer/Steam pick it up
setx XEFG_TEST_REFRESH 1 >nul
reg delete HKCU\Environment /v XEFG_TEST_REFRESH /f >nul 2>&1
exit /b 0

:done
echo.
echo  Set. NOW:
echo   1. Fully close the game AND Steam / the launcher (tray icon -^> Exit).
echo   2. Start Steam again, start the game, Network path = WMMA, FG 3x.
echo   3. Play 30 seconds with FG running (the statistics are written once).
echo   4. Close the game, come back here and press S.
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
if not exist "%PS1%" (
  echo  xefg_rdna3_isa_stats_summary.ps1 is missing. Put it next to this file.
  pause
  goto menu
)
set /a N=0
for %%F in ("%OUT%\*_isa.log") do set /a N+=1
set /a N+=1
set "NAME=%N%_isa"
copy /y "%LOG%" "%OUT%\%NAME%.log" >nul
echo.
powershell -NoProfile -ExecutionPolicy Bypass -File "%PS1%" "%OUT%\%NAME%.log" "%OUT%\%NAME%_summary.txt"
echo.
findstr /c:"coopmat_route_vk \"state\":\"active\"" "%LOG%" >nul || echo  WARNING: the Vulkan WMMA route did not start. Network path = WMMA? Redo or send the log.
echo.
echo  Saved %OUT%\%NAME%.log and %NAME%_summary.txt
echo  Press R, then zip the "rdna3_isa_logs" folder and send it.
pause
goto menu

:xefg_pick_log
rem v17r124a: when the game folder is read-only the mod logs under %LOCALAPPDATA%\dlssg-to-xefg (one folder per game)
set "LOG=%HERE%dlssg_to_xefg_intel_is_better.log"
if exist "%LOG%" exit /b 0
for /f "delims=" %%F in ('dir /b /s /o:d "%LOCALAPPDATA%\dlssg-to-xefg\dlssg_to_xefg_intel_is_better.log" 2^>nul') do set "LOG=%%F"
exit /b 0
