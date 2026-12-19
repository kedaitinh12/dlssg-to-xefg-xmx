@echo off
setlocal EnableExtensions EnableDelayedExpansion
title XeMFG XMX - frame warp probe (B2, log only)

rem Frame warp D0 probe (v17r104+): XEFG_WARP_PROBE=1 reads raw mouse deltas and the game camera,
rem and logs one "warp_probe {...}" line every 5 s. It does NOT change the picture.
rem v17r127 (build 576+): per-axis trust, Normal/Aim scales per axis and a per-axis warp latch (log only).
rem   1 = scripted mouse run at your normal mouse sensitivity
rem   2 = same run with the in-game mouse sensitivity at HALF or DOUBLE (checks the calibration)
rem Put this file next to dlssg_to_xefg_intel_is_better.dll
set "HERE=%~dp0"
set "LOG=%HERE%dlssg_to_xefg_intel_is_better.log"
call :xefg_pick_log
set "OUT=%HERE%warp_probe_logs"
if not exist "%OUT%" mkdir "%OUT%"

:menu
cls
echo ============================================================
echo  XeMFG XMX - frame warp probe  (B2, log only, build 576+)
echo ============================================================
echo  Current test variables:
reg query HKCU\Environment 2>nul | findstr /i "XEFG_WARP_PROBE" || echo    none set
echo.
echo   1  Run 1: normal mouse sensitivity (about 4 minutes)
echo   2  Run 2: in-game mouse sensitivity at HALF or DOUBLE (about 4 minutes)
echo   S  Save the run you just played
echo   R  Reset (remove the variable)
echo   Q  Quit
echo.
set "choice="
set /p "choice=Choose: "
if /i "%choice%"=="1" goto run1
if /i "%choice%"=="2" goto run2
if /i "%choice%"=="S" goto save
if /i "%choice%"=="R" goto reset
if /i "%choice%"=="Q" exit /b 0
goto menu

:run1
> "%OUT%\_current.txt" echo run1_normal_sens
goto arm

:run2
> "%OUT%\_current.txt" echo run2_other_sens
echo.
echo  Before playing: set the in-game mouse sensitivity to HALF or DOUBLE your normal value.
echo  Write both values down, S will ask for them. Put it back after this run.

:arm
reg add HKCU\Environment /v XEFG_WARP_PROBE /t REG_SZ /d 1 /f >nul
call :refresh
echo.
echo  Set. NOW:
echo   1. Fully close the game AND Steam (tray icon -^> Exit), start them again.
echo   2. Start a FIRST-PERSON or third-person game you aim with the MOUSE (no controller).
echo      FG on (any multiplier), your usual settings.
echo   3. In one open area, about 4 minutes in total:
echo        20 s  stand still, do not touch the mouse
echo        60 s  walk and run while turning left and right
echo        60 s  on a horse or vehicle, turning left and right; first-person game: sprint and jump instead
echo        60 s  aim (hold aim / scope) and look around slowly, up-down too
echo        40 s  play normally
echo      No cutscenes, menus or map screens during these 4 minutes if possible.
echo   4. Exit to desktop normally, wait 10 s, come back here and press S.
echo.
pause
goto menu

:reset
reg delete HKCU\Environment /v XEFG_WARP_PROBE /f >nul 2>&1
call :refresh
echo.
echo  Reset done. Restart Steam before normal play.
pause
goto menu

:refresh
rem setx broadcasts the change so Explorer/Steam pick up the adds and deletes above
setx XEFG_TEST_REFRESH 1 >nul
reg delete HKCU\Environment /v XEFG_TEST_REFRESH /f >nul 2>&1
exit /b 0

:save
call :xefg_pick_log
if not exist "%LOG%" (
  echo  No log found at "%LOG%". Is this file next to the mod DLL?
  pause
  goto menu
)
set "RUN=unnamed"
if exist "%OUT%\_current.txt" set /p RUN=<"%OUT%\_current.txt"
set /a N=0
if exist "%OUT%\results.txt" for /f %%L in ('type "%OUT%\results.txt" ^| find /c /v ""') do set /a N=%%L
set /a N+=1
set "NAME=%N%_%RUN%"
copy /y "%LOG%" "%OUT%\%NAME%.log" >nul
set "OPTI=not_found"
for %%P in ("%HERE%..\..\..\" "%HERE%..\..\..\..\" "%HERE%" "%HERE%..\") do (
  if "!OPTI!"=="not_found" if exist "%%~POptiScaler.log" (
    copy /y "%%~POptiScaler.log" "%OUT%\%NAME%_OptiScaler.log" >nul
    set "OPTI=copied"
  )
)

set "GAME="
set /p "GAME=Game name: "
set "SENS=-"
set /p "SENS=In-game mouse sensitivity used (number as shown in the game): "
set "MOUSE=-"
set /p "MOUSE=Mouse DPI and polling rate (for example 800/1000), Enter if unknown: "

rem Probe lines: write them to a file and search the file (lines hold quotes)
findstr /c:"] warp_probe " "%LOG%" > "%OUT%\_warp_lines.txt" 2>nul
set "HOOKS=no"
findstr /c:"\"state\":\"hooks_installed\"" "%OUT%\_warp_lines.txt" >nul && set "HOOKS=yes"
set "RAWDATA=no"
findstr /c:"\"raw_input_data\":true" "%OUT%\_warp_lines.txt" >nul && set "RAWDATA=yes"
set "LINES=0"
for /f %%C in ('findstr /c:"warp_probe {" "%OUT%\_warp_lines.txt" ^| find /c /v ""') do set "LINES=%%C"
set "TRUSTED=no"
findstr /c:"\"trusted\":true" "%OUT%\_warp_lines.txt" >nul && set "TRUSTED=yes"
set "MOVED=no"
findstr /c:"warp_probe {" "%OUT%\_warp_lines.txt" | findstr /v /c:"\"samples\":0," >nul && set "MOVED=yes"
set "LAGFOUND=no"
findstr /c:"warp_probe {" "%OUT%\_warp_lines.txt" | findstr /v /c:"\"lag_frames\":-1," >nul && set "LAGFOUND=yes"
rem B2 fields (v17r127): count probe lines where each trust is on, and lines where the latch let an axis warp
set "B2=no"
findstr /c:"\"latch_yaw_ok\"" "%OUT%\_warp_lines.txt" >nul && set "B2=yes"
for %%K in (trusted trusted_yaw trusted_pitch) do (
  set "CNT_%%K=0"
  for /f %%C in ('findstr /c:"\"%%K\":true" "%OUT%\_warp_lines.txt" ^| find /c /v ""') do set "CNT_%%K=%%C"
)
for %%K in (latch_yaw_ok latch_pitch_ok) do (
  set "CNT_%%K=0"
  for /f %%C in ('findstr /c:"warp_probe {" "%OUT%\_warp_lines.txt" ^| findstr /v /c:"\"%%K\":0," ^| find /c /v ""') do set "CNT_%%K=%%C"
)
set "CNT_aim=0"
for /f %%C in ('findstr /c:"\"mode_yaw\":\"aim\"" "%OUT%\_warp_lines.txt" ^| find /c /v ""') do set "CNT_aim=%%C"
del /q "%OUT%\_warp_lines.txt" >nul 2>&1
set "PATHLINE=-"
for /f "tokens=*" %%A in ('findstr /c:"] Network path: " "%LOG%"') do set "PATHLINE=%%A"
set "PATHLINE=!PATHLINE:*Network path: =!"
set "HUNG=no"
findstr /c:"device removed detected by watchdog" "%LOG%" >nul && set "HUNG=yes"

>> "%OUT%\results.txt" echo %NAME%  game=!GAME! sens=!SENS! mouse=!MOUSE! path=!PATHLINE! hooks=%HOOKS% raw_input_data=%RAWDATA% probe_lines=%LINES% samples_seen=%MOVED% trusted=%TRUSTED% lag_found=%LAGFOUND% device_hung=%HUNG% b2=%B2% lines_trusted=!CNT_trusted! trusted_yaw=!CNT_trusted_yaw! trusted_pitch=!CNT_trusted_pitch! latch_yaw_lines=!CNT_latch_yaw_ok! latch_pitch_lines=!CNT_latch_pitch_ok! aim_lines=!CNT_aim! optiscaler_log=%OPTI%
echo.
echo  Saved %NAME%
echo    Network path   : !PATHLINE!
echo    hooks          : %HOOKS%   (raw input data hook: %RAWDATA%)
echo    probe lines    : %LINES%   (camera samples seen: %MOVED%)
echo    calibration    : trusted=%TRUSTED%   lag found=%LAGFOUND%
echo    device hung    : %HUNG%
echo    trusted lines  : both=!CNT_trusted!  yaw=!CNT_trusted_yaw!  pitch=!CNT_trusted_pitch!  (of %LINES%)
echo    latch could warp: yaw lines=!CNT_latch_yaw_ok!  pitch lines=!CNT_latch_pitch_ok!   aim mode lines=!CNT_aim!
if "%B2%"=="no" echo  WARNING: this mod build has no B2 fields. Use build 576 or newer and redo.
if "%HOOKS%"=="no" echo  WARNING: the probe never started. XEFG_WARP_PROBE did not reach the game, or FG never ran. Restart Steam and redo.
if "%HOOKS%"=="yes" if "%LINES%"=="0" echo  WARNING: no probe lines. Play at least 1 minute with FG on and redo.
if "%HOOKS%"=="yes" if not "%LINES%"=="0" if "%MOVED%"=="no" echo  NOTE: no camera samples. This game may not send camera data to the mod. Send the logs anyway.
if "%HOOKS%"=="yes" if "%MOVED%"=="yes" if "%TRUSTED%"=="no" echo  NOTE: calibration never trusted. Send the logs anyway; say if you used a controller.
if "%OPTI%"=="not_found" echo  NOTE: OptiScaler.log not found. Please attach it yourself.
echo.
echo  When you are done, press R, zip the "warp_probe_logs" folder and send it.
pause
goto menu

:xefg_pick_log
rem v17r124a: when the game folder is read-only the mod logs under %LOCALAPPDATA%\dlssg-to-xefg (one folder per game)
set "LOG=%HERE%dlssg_to_xefg_intel_is_better.log"
if exist "%LOG%" exit /b 0
for /f "delims=" %%F in ('dir /b /s /o:d "%LOCALAPPDATA%\dlssg-to-xefg\dlssg_to_xefg_intel_is_better.log" 2^>nul') do set "LOG=%%F"
exit /b 0
