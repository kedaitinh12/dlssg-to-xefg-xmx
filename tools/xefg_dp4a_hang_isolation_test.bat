@echo off
setlocal EnableExtensions EnableDelayedExpansion
title XeMFG XMX - DP4A Performance GPU hang isolation (GTX 10xx, build 524+)

rem Put this file next to dlssg_to_xefg_intel_is_better.dll
set "HERE=%~dp0"
set "LOG=%HERE%dlssg_to_xefg_intel_is_better.log"
call :xefg_pick_log
set "OUT=%HERE%dp4a_hang_logs"
if not exist "%OUT%" mkdir "%OUT%"

:menu
cls
echo ============================================================
echo  XeMFG XMX - DP4A Performance GPU hang test  (build 524+)
echo ============================================================
echo  Same save and settings every run: DX12, FG 3x.
echo  Every run turns on DRED crash diagnostics (XEFG_FORCE_DRED=1).
echo  Play each run up to 10 minutes, or until it hangs.
echo.
echo  Current test variables:
reg query HKCU\Environment 2>nul | findstr /i "XEFG_FORCE_DRED XEFG_SHARE_FLOWS"
echo.
echo   1  Run 1: DP4A Performance, RTSS/Afterburner CLOSED        [required]
echo   2  Run 2: DP4A Performance, RTSS/Afterburner RUNNING       [only if run 1 did NOT hang]
echo   3  Run 3: Fallback (DP4a), RTSS CLOSED                     [only if run 1 hung]
echo   4  Run 4: DP4A Performance + XEFG_SHARE_FLOWS=0, RTSS CLOSED [only if run 1 hung]
echo.
echo   S  Save the run you just played
echo   R  Reset (remove all test variables)
echo   Q  Quit
echo.
echo  Press S after EVERY run, also when it hung or crashed.
echo.
set "choice="
set /p "choice=Choose: "
if /i "%choice%"=="1" call :set "" run1_dp4a_rtss_off & set "WANT=DP4A Performance" & set "RTSS=CLOSE" & goto done
if /i "%choice%"=="2" call :set "" run2_dp4a_rtss_on & set "WANT=DP4A Performance" & set "RTSS=RUN" & goto done
if /i "%choice%"=="3" call :set "" run3_fallback_rtss_off & set "WANT=Fallback (DP4a)" & set "RTSS=CLOSE" & goto done
if /i "%choice%"=="4" call :set "0" run4_dp4a_noshare_rtss_off & set "WANT=DP4A Performance" & set "RTSS=CLOSE" & goto done
if /i "%choice%"=="S" goto save
if /i "%choice%"=="R" call :set "" reset & goto resetdone
if /i "%choice%"=="Q" exit /b 0
goto menu

:set
rem %1 = XEFG_SHARE_FLOWS ("" = unset), %2 = run name ("reset" = remove everything)
for %%V in (XEFG_FORCE_DRED XEFG_SHARE_FLOWS) do (
  reg delete HKCU\Environment /v %%V /f >nul 2>&1
)
if not "%~2"=="reset" (
  reg add HKCU\Environment /v XEFG_FORCE_DRED /t REG_SZ /d "1" /f >nul
  if not "%~1"=="" reg add HKCU\Environment /v XEFG_SHARE_FLOWS /t REG_SZ /d "%~1" /f >nul
)
rem setx broadcasts the change so Explorer/Steam pick up every add and delete above
setx XEFG_TEST_REFRESH 1 >nul
reg delete HKCU\Environment /v XEFG_TEST_REFRESH /f >nul 2>&1
> "%OUT%\_current.txt" echo %~2
exit /b 0

:done
echo.
echo  Set. NOW:
if "%RTSS%"=="CLOSE" echo   1. Close RivaTuner Statistics Server AND MSI Afterburner completely
if "%RTSS%"=="CLOSE" echo      (tray icon -^> Exit, check Task Manager: no RTSS.exe).
if "%RTSS%"=="RUN"   echo   1. Start RivaTuner Statistics Server / MSI Afterburner as you normally use it.
echo   2. Fully close Steam (tray icon -^> Exit) and start it again.
echo   3. Start the game. OptiScaler menu -^> XeMFG XMX tab -^> Network path = %WANT%.
echo      If a yellow "paused after previous crash" line shows, press Retry under it.
echo   4. FG 3x, same save, play up to 10 minutes (or until it hangs).
echo   5. Exit to desktop (or let it crash), wait 10 s, come back here and press S.
echo      If the game crashed, also copy the newest .dmp from the game's crash folder
echo      (the DumpCache folder you sent before) into "dp4a_hang_logs".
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
if exist "%OUT%\_current.txt" set /p RUN=<"%OUT%\_current.txt"
set "HUNGQ="
set /p "HUNGQ=Did the game hang or crash? (y/n): "
set "MINS="
set /p "MINS=Minutes played (number): "

set /a N=0
if exist "%OUT%\results.txt" for /f %%L in ('type "%OUT%\results.txt" ^| find /c /v ""') do set /a N=%%L
set /a N+=1
set "NAME=%N%_%RUN%_hang-%HUNGQ%_%MINS%min"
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

set "DRED=no"
findstr /c:"DRED crash diagnostics enabled" "%LOG%" >nul && set "DRED=yes"
set "PATHLINE=-"
for /f "tokens=*" %%A in ('findstr /c:"] Network path: " "%LOG%"') do set "PATHLINE=%%A"
set "PATHLINE=!PATHLINE:*Network path: =!"
set "LATCHED=no"
findstr /c:"latched -> Fallback" "%LOG%" >nul && set "LATCHED=yes"
findstr /c:"dp4a_performance \"state\":\"latched_off\"" "%LOG%" >nul && set "LATCHED=yes"
set "SHARE=?"
findstr /c:"dp4a_performance \"matrix\"" "%LOG%" | findstr /c:"\"share_flows\":true" >nul && set "SHARE=on"
findstr /c:"dp4a_performance \"matrix\"" "%LOG%" | findstr /c:"\"share_flows\":false" >nul && set "SHARE=off"
set "FLOWUP=?"
findstr /c:"dp4a_performance \"matrix\"" "%LOG%" | findstr /c:"\"flow_up\":true" >nul && set "FLOWUP=on"
findstr /c:"dp4a_performance \"matrix\"" "%LOG%" | findstr /c:"\"flow_up\":false" >nul && set "FLOWUP=off"
set "HUNG=no"
findstr /c:"device removed detected by watchdog" "%LOG%" >nul && set "HUNG=yes"
set "PAGEFAULT=no"
findstr /c:"DRED page fault VA=" "%LOG%" >nul && set "PAGEFAULT=yes"
set "UNFINISHED=0"
for /f %%C in ('findstr /c:"DRED unfinished list" "%LOG%" ^| find /c /v ""') do set "UNFINISHED=%%C"
set "CLEAN=no"
findstr /c:"Session end (clean exit)" "%LOG%" >nul && set "CLEAN=yes"
set "EVALS=0"
set "EVLINE="
for /f "tokens=*" %%A in ('findstr /c:"eval_summary [D3D12/" "%LOG%"') do set "EVLINE=%%A"
if defined EVLINE (
  set "AFTER=!EVLINE:*evals=!"
  if not "!AFTER!"=="!EVLINE!" for /f "tokens=1 delims= =" %%F in ("!AFTER!") do set "EVALS=%%F"
)
set "RTSSNOW=no"
tasklist /fi "imagename eq RTSS.exe" 2>nul | find /i "RTSS.exe" >nul && set "RTSSNOW=yes"

>> "%OUT%\results.txt" echo %NAME%  build=%MON% %DAY% %YEAR% %BT% ok=%BUILDOK% dred=%DRED% path=!PATHLINE! latched=%LATCHED% share_flows=%SHARE% flow_up=%FLOWUP% device_hung=%HUNG% page_fault=%PAGEFAULT% unfinished_lists=%UNFINISHED% clean_exit=%CLEAN% evals=%EVALS% rtss_running_now=%RTSSNOW% optiscaler_log=%OPTI%
echo.
echo  Saved %NAME%
echo    build           : %MON% %DAY% %YEAR% %BT%  (524 or newer: %BUILDOK%)
echo    DRED forced     : %DRED%
echo    network path    : !PATHLINE!
echo    share_flows     : %SHARE%    flow_up: %FLOWUP%
echo    device hung     : %HUNG%    DRED page fault: %PAGEFAULT%    unfinished lists: %UNFINISHED%
echo    clean exit      : %CLEAN%    evaluations: %EVALS%
echo    RTSS running now: %RTSSNOW%
if "%BUILDOK%"=="no" echo  WARNING: older than build 524. Update the mod and redo this run.
if "%DRED%"=="no" echo  WARNING: DRED was not enabled. Fully restart Steam and redo this run.
if /i not "%RUN%"=="run3_fallback_rtss_off" if "%LATCHED%"=="yes" if "%SHARE%"=="?" echo  WARNING: DP4A Performance was paused by the crash latch. Press Retry in the menu and redo.
if /i not "%RUN%"=="run3_fallback_rtss_off" if "%SHARE%"=="?" echo  WARNING: DP4A Performance never ran. Select it in the menu and redo.
if /i "%RUN%"=="run3_fallback_rtss_off" if not "%SHARE%"=="?" echo  WARNING: DP4A Performance ran in this session. Select Fallback (DP4a) before playing and redo.
if /i "%RUN%"=="run4_dp4a_noshare_rtss_off" if "%SHARE%"=="on" echo  WARNING: XEFG_SHARE_FLOWS=0 did not reach the game. Restart Steam and redo run 4.
if /i "%HUNGQ%"=="y" if "%HUNG%"=="no" echo  NOTE: you said it hung, but the log has no device-removed line. Please describe what happened.
if "%HUNG%"=="yes" echo  NOTE: please also copy the newest .dmp into "dp4a_hang_logs".
if "%OPTI%"=="not_found" echo  NOTE: OptiScaler.log not found. Please attach it yourself.
echo.
echo  When you are done, press R, then zip the "dp4a_hang_logs" folder and send it.
pause
goto menu

:xefg_pick_log
rem v17r124a: when the game folder is read-only the mod logs under %LOCALAPPDATA%\dlssg-to-xefg (one folder per game)
set "LOG=%HERE%dlssg_to_xefg_intel_is_better.log"
if exist "%LOG%" exit /b 0
for /f "delims=" %%F in ('dir /b /s /o:d "%LOCALAPPDATA%\dlssg-to-xefg\dlssg_to_xefg_intel_is_better.log" 2^>nul') do set "LOG=%%F"
exit /b 0
