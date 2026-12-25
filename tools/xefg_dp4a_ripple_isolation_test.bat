@echo off
setlocal EnableExtensions EnableDelayedExpansion
title XeMFG XMX - DP4A Performance ripple isolation (3x)

rem Finds which DP4A Performance feature causes the edge ripple on one generated frame in 3x.
rem   0 = baseline (everything as usual, should show the ripple)
rem   1 = share flow nets off            (XEFG_SHARE_FLOWS=0)
rem   2 = flow up / flow scale off       (XEFG_DISABLE_FALLBACK_FLOW_SCALE=1)
rem   3 = DP4A network port (dot) off    (XEFG_DP4A_PORT=0)
rem Each run sets only its own variable and removes the others.
rem Put this file next to dlssg_to_xefg_intel_is_better.dll
set "HERE=%~dp0"
set "LOG=%HERE%dlssg_to_xefg_intel_is_better.log"
call :xefg_pick_log
set "OUT=%HERE%dp4a_ripple_logs"
if not exist "%OUT%" mkdir "%OUT%"

:menu
cls
echo ============================================================
echo  XeMFG XMX - DP4A Performance ripple isolation  (FG 3x)
echo ============================================================
echo  Current test variables:
reg query HKCU\Environment 2>nul | findstr /i "XEFG_SHARE_FLOWS XEFG_DISABLE_FALLBACK_FLOW_SCALE XEFG_DP4A_PORT" || echo    none set
if exist "%OUT%\_current.txt" (
  set /p CUR=<"%OUT%\_current.txt"
  echo  Armed run    : !CUR!
)
echo.
echo   0  Run 0: baseline, everything as usual
echo   1  Run 1: share flow nets OFF
echo   2  Run 2: flow up OFF
echo   3  Run 3: DP4A network port OFF
echo   S  Save the run you just played
echo   R  Reset (remove all test variables)
echo   Q  Quit
echo.
set "choice="
set /p "choice=Choose: "
if /i "%choice%"=="0" goto run0
if /i "%choice%"=="1" goto run1
if /i "%choice%"=="2" goto run2
if /i "%choice%"=="3" goto run3
if /i "%choice%"=="S" goto save
if /i "%choice%"=="R" goto reset
if /i "%choice%"=="Q" exit /b 0
goto menu

:clearvars
reg delete HKCU\Environment /v XEFG_SHARE_FLOWS /f >nul 2>&1
reg delete HKCU\Environment /v XEFG_DISABLE_FALLBACK_FLOW_SCALE /f >nul 2>&1
reg delete HKCU\Environment /v XEFG_DP4A_PORT /f >nul 2>&1
exit /b 0

:run0
call :clearvars
> "%OUT%\_current.txt" echo run0_baseline
goto armed

:run1
call :clearvars
reg add HKCU\Environment /v XEFG_SHARE_FLOWS /t REG_SZ /d 0 /f >nul
> "%OUT%\_current.txt" echo run1_share_flows_off
goto armed

:run2
call :clearvars
reg add HKCU\Environment /v XEFG_DISABLE_FALLBACK_FLOW_SCALE /t REG_SZ /d 1 /f >nul
> "%OUT%\_current.txt" echo run2_flow_up_off
goto armed

:run3
call :clearvars
reg add HKCU\Environment /v XEFG_DP4A_PORT /t REG_SZ /d 0 /f >nul
> "%OUT%\_current.txt" echo run3_dp4a_port_off
goto armed

:armed
rem A DP4A Performance crash latch from an earlier session would run every test on Fallback (Test J, Control
rem Resonant: the game never exits cleanly, so only the menu Retry clears it). Each run starts without it.
if exist "%LOCALAPPDATA%\dlssg-to-xefg\dp4a_perf_crash_latch.txt" (
  del /q "%LOCALAPPDATA%\dlssg-to-xefg\dp4a_perf_crash_latch.txt" >nul 2>&1
  echo  Cleared an old DP4A Performance crash latch.
)
call :refresh
echo.
echo  Set. NOW:
echo   1. Fully close the game AND Steam (tray icon -^> Exit), start them again.
echo   2. In the OptiScaler menu: FG 3x, XeMFG XMX -^> Network path = DP4A Performance,
echo      "Share flow nets between fake frames" CHECKED (the bat turns it off itself in run 1).
echo   3. Go to the SAME spot as your video and do the SAME camera move for about 1 minute.
echo      Record a short clip if you can (60 fps or more).
echo   4. Exit to desktop normally, wait 10 s, come back here and press S.
echo.
pause
goto menu

:reset
call :clearvars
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
call :xefg_pick_log
if not exist "%LOG%" (
  echo  No log found at "%LOG%". Is this file next to the mod DLL?
  pause
  goto menu
)
set "RUN=unnamed"
if exist "%OUT%\_current.txt" set /p RUN=<"%OUT%\_current.txt"
set "ANS="
set /p "ANS=Did the ripple show?  Y = yes, N = no (clean), U = unsure: "
set "RIPPLE=unsure"
if /i "!ANS!"=="Y" set "RIPPLE=yes"
if /i "!ANS!"=="N" set "RIPPLE=no"
set /a N=0
if exist "%OUT%\results.txt" for /f %%L in ('type "%OUT%\results.txt" ^| find /c /v ""') do set /a N=%%L
set /a N+=1
set "NAME=%N%_%RUN%_ripple-%RIPPLE%"
copy /y "%LOG%" "%OUT%\%NAME%.log" >nul
set "OPTI=not_found"
for %%P in ("%HERE%..\..\..\" "%HERE%..\..\..\..\" "%HERE%" "%HERE%..\") do (
  if "!OPTI!"=="not_found" if exist "%%~POptiScaler.log" (
    copy /y "%%~POptiScaler.log" "%OUT%\%NAME%_OptiScaler.log" >nul
    set "OPTI=copied"
  )
)

set "PATHLINE=-"
for /f "tokens=*" %%A in ('findstr /c:"] Network path: " "%LOG%"') do set "PATHLINE=%%A"
set "PATHLINE=!PATHLINE:*Network path: =!"
set "DP4A=no"
findstr /c:"Network path: DP4A Performance" "%LOG%" >nul && set "DP4A=yes"
set "LATCH=no"
findstr /c:"Network path: DP4A Performance (" "%LOG%" >nul && set "LATCH=yes"

rem dp4a_performance lines hold quotes: write them to a file and search the file
findstr /c:"] dp4a_performance " "%LOG%" > "%OUT%\_dp4a_lines.txt" 2>nul
set "SHARE=-"
findstr /c:"\"share_flows\":true" "%OUT%\_dp4a_lines.txt" >nul && set "SHARE=on"
findstr /c:"\"share_flows\":false" "%OUT%\_dp4a_lines.txt" >nul && set "SHARE=off"
set "DOT=off"
findstr /c:"\"port\":\"dot\"" "%OUT%\_dp4a_lines.txt" >nul && set "DOT=on"
set "PARTS=0/3"
findstr /c:"\"parts\":\"1/3\"" "%OUT%\_dp4a_lines.txt" >nul && set "PARTS=1/3"
findstr /c:"\"parts\":\"2/3\"" "%OUT%\_dp4a_lines.txt" >nul && set "PARTS=2/3"
findstr /c:"\"parts\":\"3/3\"" "%OUT%\_dp4a_lines.txt" >nul && set "PARTS=3/3"
del /q "%OUT%\_dp4a_lines.txt" >nul 2>&1
set "FLOWUP=off"
findstr /c:"] fallback_flow_scale \"state\":\"active\"" "%LOG%" >nul && set "FLOWUP=on"
set "PADDED=no"
findstr /c:"\"padded_splat\":true" "%LOG%" >nul && set "PADDED=yes"
set "HUNG=no"
findstr /c:"device removed detected by watchdog" "%LOG%" >nul && set "HUNG=yes"

>> "%OUT%\results.txt" echo %NAME%  ripple=%RIPPLE% path=!PATHLINE! share_flows=%SHARE% flow_up=%FLOWUP% dot_port=%DOT% parts=%PARTS% padded_splat=%PADDED% device_hung=%HUNG% optiscaler_log=%OPTI%
echo.
echo  Saved %NAME%
echo    Network path : !PATHLINE!
echo    share flows  : %SHARE%
echo    flow up      : %FLOWUP%
echo    dot port     : %DOT%   (parts %PARTS%)
echo    padded splat : %PADDED%
echo    device hung  : %HUNG%
if "%DP4A%"=="no" echo  WARNING: Network path was not DP4A Performance. Select it in the menu, Save Settings, and redo this run.
if "%LATCH%"=="yes" echo  WARNING: DP4A Performance was paused or fell back, so this run tested Fallback, not the features. Press the run number again ^(it clears the latch^), and if it comes back, the game crashed with DP4A Performance on: send that log.
if /i "%RUN%"=="run1_share_flows_off" if not "%SHARE%"=="off" echo  WARNING: share flows did not turn off. Restart Steam fully and redo this run.
if /i "%RUN%"=="run2_flow_up_off" if "%FLOWUP%"=="on" echo  WARNING: flow up still ran. Restart Steam fully and redo this run.
if /i "%RUN%"=="run3_dp4a_port_off" if "%DOT%"=="on" echo  WARNING: the dot port still ran. Restart Steam fully and redo this run.
if /i "%RUN%"=="run0_baseline" if "%SHARE%"=="off" echo  WARNING: share flows was off in the baseline. Check "Share flow nets" in the menu, Save Settings, and redo.
if /i "%RUN%"=="run0_baseline" if "%FLOWUP%"=="off" echo  NOTE: flow up never ran in the baseline. Play longer at 3x and redo, or send the logs anyway.
if "%OPTI%"=="not_found" echo  NOTE: OptiScaler.log not found. Please attach it yourself.
echo.
echo  Next: do the next run. When done, press R, zip "dp4a_ripple_logs" with your clips and send it.
pause
goto menu

:xefg_pick_log
rem v17r124a: when the game folder is read-only the mod logs under %LOCALAPPDATA%\dlssg-to-xefg (one folder per game)
set "LOG=%HERE%dlssg_to_xefg_intel_is_better.log"
if exist "%LOG%" exit /b 0
for /f "delims=" %%F in ('dir /b /s /o:d "%LOCALAPPDATA%\dlssg-to-xefg\dlssg_to_xefg_intel_is_better.log" 2^>nul') do set "LOG=%%F"
exit /b 0
