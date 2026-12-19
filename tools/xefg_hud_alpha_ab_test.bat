@echo off
setlocal EnableExtensions EnableDelayedExpansion
title XeMFG XMX - HUD alpha blending A/B (H2, build 524+)

rem Put this file next to dlssg_to_xefg_intel_is_better.dll
set "HERE=%~dp0"
set "LOG=%HERE%dlssg_to_xefg_intel_is_better.log"
call :xefg_pick_log
set "OUT=%HERE%hud_alpha_logs"
if not exist "%OUT%" mkdir "%OUT%"

:menu
cls
echo ============================================================
echo  XeMFG XMX - HUD alpha blending A/B  (build 524+)
echo ============================================================
echo  Needs a DX12 game that gives HUD-less frames (DLSSG HUDLess).
echo  BEFORE run 1, once: OptiScaler menu -^> XeMFG XMX -^> HUD ^& UI:
echo    HUDless UI = ON, HUD protection tier = "Tier 2 (HUD-Diff Composite)"
echo  Same save, same spot, same settings every run. FG 2x or 3x, keep it the same.
echo.
echo  Current test variables:
reg query HKCU\Environment 2>nul | findstr /i "XEFG_HUD_ALPHA XEFG_GPU_PROFILER"
echo.
echo   1  Run 1: binary HUD composite (old way)       [required]
echo   2  Run 2: HUD alpha blending (XEFG_HUD_ALPHA=1) [required]
echo   3  Run 3: HUD alpha + grayscale debug view      [optional, screenshots]
echo.
echo   S  Save the run you just played
echo   R  Reset (remove all test variables)
echo   Q  Quit
echo.
echo  Press S after EVERY run.
echo.
set "choice="
set /p "choice=Choose: "
if /i "%choice%"=="1" call :set "0" run1_binary & goto done
if /i "%choice%"=="2" call :set "1" run2_alpha & goto done
if /i "%choice%"=="3" call :set "1" run3_alpha_debug & goto done3
if /i "%choice%"=="S" goto save
if /i "%choice%"=="R" call :set "" reset & goto resetdone
if /i "%choice%"=="Q" exit /b 0
goto menu

:set
rem %1 = XEFG_HUD_ALPHA ("" = unset), %2 = run name ("reset" = remove everything)
for %%V in (XEFG_HUD_ALPHA XEFG_GPU_PROFILER) do (
  reg delete HKCU\Environment /v %%V /f >nul 2>&1
)
if not "%~2"=="reset" (
  reg add HKCU\Environment /v XEFG_GPU_PROFILER /t REG_SZ /d "1" /f >nul
  if not "%~1"=="" reg add HKCU\Environment /v XEFG_HUD_ALPHA /t REG_SZ /d "%~1" /f >nul
)
rem setx broadcasts the change so Explorer/Steam pick up every add and delete above
setx XEFG_TEST_REFRESH 1 >nul
reg delete HKCU\Environment /v XEFG_TEST_REFRESH /f >nul 2>&1
> "%OUT%\_current.txt" echo %~2
exit /b 0

:done
echo.
echo  Set. NOW:
echo   1. Fully close Steam (tray icon -^> Exit) and start it again.
echo   2. Start the game. Check HUD protection tier = Tier 2 (HUD-Diff Composite).
echo   3. Turn on "Per-stage GPU profiler" in the XeMFG XMX menu and note the
echo      HUD ms value shown in Status after ~30 s.
echo   4. Same save and spot. Play ~3 minutes with the HUD visible. Look closely at
echo      see-through HUD: subtitles, text with shadows, minimap edges, health bars.
echo      Take 2-3 screenshots of the same HUD spots (same in every run).
echo   5. Exit to desktop, wait 10 s, come back here and press S.
echo.
pause
goto menu

:done3
echo.
echo  Set. NOW:
echo   1. Fully close Steam and start it again. Start the game.
echo   2. XeMFG XMX menu -^> HUD ^& UI: turn ON "HUD alpha debug (grayscale)".
echo      Black = scene, white = solid HUD, gray = see-through HUD edges.
echo   3. Take screenshots of the same HUD spots as before, then turn the debug view OFF.
echo   4. Exit, wait 10 s, come back here and press S.
echo.
pause
goto menu

:resetdone
echo.
echo  Reset done. Restart Steam before normal play.
echo  You can set HUD protection tier back to Auto in the menu.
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
if exist "%OUT%\_current.txt" set /p RUN=<"%OUT%\_current.txt"
set "LOOK="
set /p "LOOK=HUD edges vs run 1:  B = better  S = same  W = worse  (run 1: press S) ? "
set "HUDMS="
set /p "HUDMS=HUD ms from Status (number, empty if not seen): "

set /a N=0
if exist "%OUT%\results.txt" for /f %%L in ('type "%OUT%\results.txt" ^| find /c /v ""') do set /a N=%%L
set /a N+=1
set "NAME=%N%_%RUN%_look-%LOOK%"
copy /y "%LOG%" "%OUT%\%NAME%.log" >nul

set "OPTI=not_found"
for %%P in ("%HERE%..\..\..\" "%HERE%..\..\..\..\" "%HERE%" "%HERE%..\") do (
  if "!OPTI!"=="not_found" if exist "%%~POptiScaler.log" (
    copy /y "%%~POptiScaler.log" "%OUT%\%NAME%_OptiScaler.log" >nul
    set "OPTI=copied"
  )
)

rem Build check: #524 was built on Dec 17 2026 after 12:00 UTC
set "MON=?" & set "DAY=0" & set "YEAR=0" & set "HH=0" & set "BT="
for /f "tokens=5-8" %%A in ('findstr /c:"Session: build" "%LOG%"') do (
  set "MON=%%A" & set "DAY=%%B" & set "YEAR=%%C" & set "BT=%%D"
)
set "YEAR=%YEAR:,=%"
if defined BT set "HH=%BT:~0,2%"
if "%HH:~0,1%"=="0" set "HH=%HH:~1,1%"
set "BUILDOK=no"
if %YEAR% GTR 2026 set "BUILDOK=yes"
if "%YEAR%"=="2026" if /i "%MON%"=="Dec" if %DAY% GTR 17 set "BUILDOK=yes"
if "%YEAR%"=="2026" if /i "%MON%"=="Dec" if %DAY% EQU 17 if %HH% GEQ 12 set "BUILDOK=yes"

set "ENVALPHA=unset"
findstr /c:"env_overrides" "%LOG%" | findstr /c:"hud_alpha\":\"on" >nul && set "ENVALPHA=on"
findstr /c:"env_overrides" "%LOG%" | findstr /c:"hud_alpha\":\"off" >nul && set "ENVALPHA=off"
set "ALPHALINE=none"
for /f "tokens=1,* delims={" %%A in ('findstr /c:"] hud_alpha {" "%LOG%"') do set "ALPHALINE={%%B"
set "HASALPHA=no"
findstr /c:"] hud_alpha {" "%LOG%" >nul && set "HASALPHA=yes"
set "READ=?"
echo %ALPHALINE% | findstr /c:"\"read\":\"uav\"" >nul && set "READ=uav"
echo %ALPHALINE% | findstr /c:"\"read\":\"copy\"" >nul && set "READ=copy"
echo %ALPHALINE% | findstr /c:"\"read\":\"off\"" >nul && set "READ=off"

set "T2=no"
findstr /c:"HUD protection tier: HUD T2" "%LOG%" >nul && set "T2=yes"
set "T2N=0"
for /f %%C in ('findstr /c:"HUD protection tier: HUD T2" "%LOG%" ^| find /c /v ""') do set "T2N=%%C"
set "T3N=0"
for /f %%C in ('findstr /c:"HUD protection tier: HUD T3" "%LOG%" ^| find /c /v ""') do set "T3N=%%C"
set "TIERLAST=-"
for /f "tokens=*" %%A in ('findstr /c:"HUD protection tier:" "%LOG%"') do set "TIERLAST=%%A"
set "TIERLAST=!TIERLAST:*HUD protection tier: =!"
set "OVERLAY=0"
for /f %%C in ('findstr /c:"hud_tier \"state\":\"overlay\"" "%LOG%" ^| find /c /v ""') do set "OVERLAY=%%C"

rem Average GPU time per generated frame (microseconds), from XEFG_GPU_PROFILER=1 lines
set /a GSUM=0, GCNT=0, RSUM=0
for /f "tokens=7,10" %%A in ('findstr /c:"GPU time (60-frame avg):" "%LOG%"') do (
  for /f "tokens=1,2 delims=." %%I in ("%%A") do set /a RSUM+=%%I*1000+1%%J-1000
  for /f "tokens=1,2 delims=." %%I in ("%%B") do set /a GSUM+=%%I*1000+1%%J-1000
  set /a GCNT+=1
)
set "GAVG=-" & set "RAVG=-"
if %GCNT% GTR 0 (
  set /a GAVG=GSUM/GCNT
  set /a RAVG=RSUM/GCNT
)
set "CLEAN=no"
findstr /c:"Session end (clean exit)" "%LOG%" >nul && set "CLEAN=yes"

>> "%OUT%\results.txt" echo %NAME%  build=%MON% %DAY% %YEAR% %BT% ok=%BUILDOK% env_hud_alpha=%ENVALPHA% hud_alpha=!ALPHALINE! read=%READ% t2_seen=%T2% t2_lines=%T2N% t3_lines=%T3N% tier_last=!TIERLAST! overlay_lines=%OVERLAY% gpu_us_real=%RAVG% gpu_us_gen=%GAVG% gpu_samples=%GCNT% hud_ms_menu=%HUDMS% clean_exit=%CLEAN% optiscaler_log=%OPTI%
echo.
echo  Saved %NAME%
echo    build          : %MON% %DAY% %YEAR% %BT%  (524 or newer: %BUILDOK%)
echo    XEFG_HUD_ALPHA : %ENVALPHA%
echo    hud_alpha      : !ALPHALINE!
echo    HUD tier       : T2 seen=%T2%  T2 lines=%T2N%  T3 lines=%T3N%  last=!TIERLAST!
echo    GPU time       : %RAVG% us/real frame, %GAVG% us/gen frame (%GCNT% samples)
echo    HUD ms (menu)  : %HUDMS%
echo    clean exit     : %CLEAN%
if "%BUILDOK%"=="no" echo  WARNING: older than build 524. Update the mod and redo this run.
if "%T2%"=="no" echo  WARNING: Tier 2 never ran. Check HUDless UI = ON and HUD protection tier = Tier 2. This game may not give HUD-less frames.
if /i "%RUN%"=="run1_binary" if not "%ENVALPHA%"=="off" echo  WARNING: XEFG_HUD_ALPHA=0 did not reach the game. Restart Steam and redo run 1.
if /i not "%RUN%"=="run1_binary" if not "%ENVALPHA%"=="on" echo  WARNING: XEFG_HUD_ALPHA=1 did not reach the game. Restart Steam and redo.
if /i not "%RUN%"=="run1_binary" if "%T2%"=="yes" if "%HASALPHA%"=="no" echo  WARNING: no hud_alpha line. Send the log anyway.
if /i not "%RUN%"=="run1_binary" if "%READ%"=="off" echo  NOTE: alpha fell back to the old binary path (see hud_alpha reason). Send the log.
if "%GCNT%"=="0" echo  NOTE: no GPU time lines. XEFG_GPU_PROFILER=1 did not reach the game.
if "%OPTI%"=="not_found" echo  NOTE: OptiScaler.log not found. Please attach it yourself.
echo.
echo  When you are done, press R, put your screenshots into "hud_alpha_logs",
echo  zip the folder and send it. Tell us the game name.
pause
goto menu

:xefg_pick_log
rem v17r124a: when the game folder is read-only the mod logs under %LOCALAPPDATA%\dlssg-to-xefg (one folder per game)
set "LOG=%HERE%dlssg_to_xefg_intel_is_better.log"
if exist "%LOG%" exit /b 0
for /f "delims=" %%F in ('dir /b /s /o:d "%LOCALAPPDATA%\dlssg-to-xefg\dlssg_to_xefg_intel_is_better.log" 2^>nul') do set "LOG=%%F"
exit /b 0
