@echo off
setlocal EnableExtensions EnableDelayedExpansion
title XeMFG XMX - D3D12 queue probe (Overlap O0, build 557+)

rem Overlap O0: logs, for 10 real frames, which D3D12 queues run the game and the frame generation and how they
rem wait for each other. Log only, the picture does not change. XEFG_QUEUE_PROBE=1.
rem   1 = OptiScaler FG Output = DLSSG (Streamline path)
rem   2 = OptiScaler FG Output = XeFG  (host mode)
rem Put this file next to dlssg_to_xefg_intel_is_better.dll
set "HERE=%~dp0"
set "LOG=%HERE%dlssg_to_xefg_intel_is_better.log"
set "OUT=%HERE%queue_probe_logs"
if not exist "%OUT%" mkdir "%OUT%"

:menu
cls
echo ============================================================
echo  XeMFG XMX - D3D12 queue probe  (Overlap O0, log only)
echo ============================================================
echo  Current test variables:
reg query HKCU\Environment 2>nul | findstr /i "XEFG_QUEUE_PROBE" || echo    none set
echo.
echo   1  Run 1: OptiScaler FG Output = DLSSG
echo   2  Run 2: OptiScaler FG Output = XeFG (optional)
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
> "%OUT%\_current.txt" echo run1_dlssg
set "FGOUT=DLSSG"
goto armed

:run2
> "%OUT%\_current.txt" echo run2_xefg_host
set "FGOUT=XeFG"
goto armed

:armed
reg add HKCU\Environment /v XEFG_QUEUE_PROBE /t REG_SZ /d 1 /f >nul
call :refresh
echo.
echo  Set. NOW:
echo   1. Fully close the game AND Steam (tray icon -^> Exit), start them again.
echo   2. In the OptiScaler menu: FG Output = %FGOUT%, frame generation ON, FG 3x if you can (2x is fine too).
echo      If you changed FG Output, click Save and restart the game once.
echo   3. Play normally for about 1 minute. The probe waits ~120 frames, then records 10 frames by itself.
echo   4. Exit to desktop normally, wait 10 s, come back here and press S.
echo.
pause
goto menu

:reset
reg delete HKCU\Environment /v XEFG_QUEUE_PROBE /f >nul 2>&1
call :refresh
if exist "%OUT%\_current.txt" del /q "%OUT%\_current.txt"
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

rem Build check: #557 was built on Dec 19 2026 after 01:00 UTC
set "MON=?" & set "DAY=0" & set "YEAR=0" & set "HH=0" & set "BT="
for /f "tokens=5-8" %%A in ('findstr /c:"Session: build" "%LOG%"') do (
  set "MON=%%A" & set "DAY=%%B" & set "YEAR=%%C" & set "BT=%%D"
)
set "YEAR=%YEAR:,=%"
if defined BT set "HH=%BT:~0,2%"
if "%HH:~0,1%"=="0" set "HH=%HH:~1,1%"
set "BUILDOK=no"
if %YEAR% GTR 2026 set "BUILDOK=yes"
if "%YEAR%"=="2026" if /i "%MON%"=="Dec" if %DAY% GTR 19 set "BUILDOK=yes"
if "%YEAR%"=="2026" if /i "%MON%"=="Dec" if %DAY% EQU 19 if %HH% GEQ 1 set "BUILDOK=yes"

set "PATHLINE=-"
for /f "tokens=*" %%A in ('findstr /c:"] Network path: " "%LOG%"') do set "PATHLINE=%%A"
set "PATHLINE=!PATHLINE:*Network path: =!"

rem probe lines hold quotes: write them to a file and search the file
findstr /c:"] queue_probe" "%LOG%" > "%OUT%\_probe.txt" 2>nul
set "ARMED=no"
findstr /c:"queue_probe {\"state\":\"armed\"" "%OUT%\_probe.txt" >nul && set "ARMED=yes"
set "DONE=no"
findstr /c:"queue_probe {\"state\":\"done\"" "%OUT%\_probe.txt" >nul && set "DONE=yes"
set "LINES=0"
for /f %%C in ('findstr /c:"queue_probe {\"t_us\"" "%OUT%\_probe.txt" ^| find /c /v ""') do set "LINES=%%C"
set "SUMMARY=no"
findstr /c:"] queue_probe_summary {" "%OUT%\_probe.txt" > "%OUT%\_summary.txt" 2>nul && set "SUMMARY=yes"
set "PATTERN=-"
for %%P in (a_b_serial other unknown) do (
  findstr /c:"\"pattern\":\"%%P\"" "%OUT%\_summary.txt" >nul 2>&1 && set "PATTERN=%%P"
)
set "SAMEQ=-"
findstr /c:"\"same_queue\":true" "%OUT%\_summary.txt" >nul 2>&1 && set "SAMEQ=yes"
findstr /c:"\"same_queue\":false" "%OUT%\_summary.txt" >nul 2>&1 && set "SAMEQ=no"
set "BLAST=-"
findstr /c:"\"b_after_last_eval\":true" "%OUT%\_summary.txt" >nul 2>&1 && set "BLAST=yes"
findstr /c:"\"b_after_last_eval\":false" "%OUT%\_summary.txt" >nul 2>&1 && set "BLAST=no"
set "HOST=-"
findstr /c:"\"host\":true" "%OUT%\_summary.txt" >nul 2>&1 && set "HOST=yes"
findstr /c:"\"host\":false" "%OUT%\_summary.txt" >nul 2>&1 && set "HOST=no"
del /q "%OUT%\_probe.txt" "%OUT%\_summary.txt" >nul 2>&1
set "HUNG=no"
findstr /c:"device removed detected by watchdog" "%LOG%" >nul && set "HUNG=yes"
findstr /c:"D3D12 device removed" "%LOG%" >nul && set "HUNG=yes"

>> "%OUT%\results.txt" echo %NAME%  build=%MON% %DAY% %YEAR% %BT% ok=%BUILDOK% path=!PATHLINE! armed=%ARMED% done=%DONE% event_lines=%LINES% summary=%SUMMARY% pattern=%PATTERN% same_queue=%SAMEQ% b_after_last_eval=%BLAST% host=%HOST% device_hung=%HUNG% optiscaler_log=%OPTI%
echo.
echo  Saved %NAME%
echo    build        : %MON% %DAY% %YEAR% %BT%  (557+: %BUILDOK%)
echo    Network path : !PATHLINE!
echo    probe        : armed=%ARMED%  done=%DONE%  event lines=%LINES%
echo    result       : pattern=%PATTERN%  same queue=%SAMEQ%  B after last eval=%BLAST%  host=%HOST%
echo    device hung  : %HUNG%
if "%BUILDOK%"=="no" echo  WARNING: older than build 557. Update the mod and redo this run.
if "%ARMED%"=="no" echo  WARNING: the probe never started. XEFG_QUEUE_PROBE did not reach the game, or FG never ran. Restart Steam and redo.
if "%ARMED%"=="yes" if "%DONE%"=="no" echo  WARNING: the probe did not finish. Play at least 1 minute with frame generation ON and redo.
if /i "%RUN%"=="run2_xefg_host" if "%HOST%"=="no" echo  WARNING: this was not host mode. Set OptiScaler FG Output = XeFG, Save, restart the game and redo.
if /i "%RUN%"=="run1_dlssg" if "%HOST%"=="yes" echo  WARNING: this was host mode. Set OptiScaler FG Output = DLSSG, Save, restart the game and redo.
if "%OPTI%"=="not_found" echo  NOTE: OptiScaler.log not found. Please attach it yourself.
echo.
echo  When you are done, press R, zip the "queue_probe_logs" folder and send it.
pause
goto menu
