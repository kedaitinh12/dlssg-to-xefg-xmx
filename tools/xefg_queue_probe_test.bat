@echo off
setlocal EnableExtensions EnableDelayedExpansion
title XeMFG XMX - D3D12 queue probe (Overlap O0 + O0b, build 578+)

rem Overlap O0: logs, for 10 real frames, which D3D12 queues run the game and the frame generation and how they
rem wait for each other. Log only, the picture does not change. XEFG_QUEUE_PROBE=1.
rem   1 = OptiScaler FG Output = DLSSG (Streamline path)
rem   2 = OptiScaler FG Output = XeFG  (host mode)
rem Put this file next to dlssg_to_xefg_intel_is_better.dll
set "HERE=%~dp0"
set "LOG=%HERE%dlssg_to_xefg_intel_is_better.log"
call :xefg_pick_log
set "OUT=%HERE%queue_probe_logs"
if not exist "%OUT%" mkdir "%OUT%"

:menu
cls
echo ============================================================
echo  XeMFG XMX - D3D12 queue probe  (Overlap O0, log only)
echo ============================================================
echo  Current test variables:
reg query HKCU\Environment 2>nul | findstr /i "XEFG_QUEUE_PROBE XEFG_MFG_DIRECT_OUTPUT XEFG_MFG_COPIES_VERIFY" || echo    none set
echo.
echo   1  Run 1: OptiScaler FG Output = DLSSG
echo   2  Run 2: OptiScaler FG Output = XeFG (host mode, please do this one too)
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
rem With FG Output = XeFG OptiScaler loads Intel's libxess_fg.dll and never this dll as FGNvngxReplacement (Miles
rem Morales, #580). Only the early copy (an .asi in OptiScaler's plugins folder, LoadAsiPlugins=true) attaches the host.
set "PLUG=%HERE%..\..\..\plugins"
if not exist "%PLUG%" mkdir "%PLUG%"
copy /y "%HERE%dlssg_to_xefg_intel_is_better.dll" "%PLUG%\dlssg_to_xefg_intel_is_better.asi" >nul
if errorlevel 1 (echo  WARNING: could not copy the .asi into "%PLUG%". Copy it by hand, see step 0 below.) else (echo  Copied dlssg_to_xefg_intel_is_better.asi into OptiScaler's plugins folder.)
set "ASIOK=no"
for %%P in ("%HERE%..\..\..\" "%HERE%..\..\..\..\") do (
  if exist "%%~POptiScaler.ini" findstr /r /i /c:"^ *LoadAsiPlugins *= *true" "%%~POptiScaler.ini" >nul && set "ASIOK=yes"
)
if "%ASIOK%"=="no" echo  STEP 0: open OptiScaler.ini and set LoadAsiPlugins = true under [Plugins] ^(or in the menu^), then Save.
goto armed

:armed
rem leftovers from other tests change the result: remove them
reg delete HKCU\Environment /v XEFG_MFG_DIRECT_OUTPUT /f >nul 2>&1
reg delete HKCU\Environment /v XEFG_MFG_COPIES_VERIFY /f >nul 2>&1
reg add HKCU\Environment /v XEFG_QUEUE_PROBE /t REG_SZ /d 1 /f >nul
call :refresh
rem a log from an earlier launch must not be saved as this run's (the dll may not load at all)
if exist "%LOG%" del /q "%LOG%" >nul 2>&1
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

rem Build check: #578 (v17r128, probe installs on the native device) was built on Dec 19 2026 after 17:50 UTC
set "MON=?" & set "DAY=0" & set "YEAR=0" & set "HH=0" & set "MM=0" & set "BT="
for /f "tokens=5-8" %%A in ('findstr /c:"Session: build" "%LOG%"') do (
  set "MON=%%A" & set "DAY=%%B" & set "YEAR=%%C" & set "BT=%%D"
)
set "YEAR=%YEAR:,=%"
if defined BT set "HH=%BT:~0,2%"
if "%HH:~0,1%"=="0" set "HH=%HH:~1,1%"
if defined BT set "MM=%BT:~3,2%"
if "%MM:~0,1%"=="0" set "MM=%MM:~1,1%"
set "BUILDOK=no"
if %YEAR% GTR 2026 set "BUILDOK=yes"
if "%YEAR%"=="2026" if /i "%MON%"=="Dec" if %DAY% GTR 19 set "BUILDOK=yes"
if "%YEAR%"=="2026" if /i "%MON%"=="Dec" if %DAY% EQU 19 if %HH% GTR 17 set "BUILDOK=yes"
if "%YEAR%"=="2026" if /i "%MON%"=="Dec" if %DAY% EQU 19 if %HH% EQU 17 if %MM% GEQ 50 set "BUILDOK=yes"

set "PATHLINE=-"
for /f "tokens=*" %%A in ('findstr /c:"] Network path: " "%LOG%"') do set "PATHLINE=%%A"
set "PATHLINE=!PATHLINE:*Network path: =!"

rem probe lines hold quotes: write them to a file and search the file
findstr /c:"] queue_probe" "%LOG%" > "%OUT%\_probe.txt" 2>nul
set "ARMED=no"
findstr /c:"queue_probe {\"state\":\"armed\"" "%OUT%\_probe.txt" >nul && set "ARMED=yes"
set "INSTALLING=no"
findstr /c:"queue_probe {\"state\":\"installing\"" "%OUT%\_probe.txt" >nul && set "INSTALLING=yes"
set "INSTALLSTALL=no"
findstr /c:"queue_probe_install" "%LOG%" >nul && set "INSTALLSTALL=yes"
set "DONE=no"
findstr /c:"queue_probe {\"state\":\"done\"" "%OUT%\_probe.txt" >nul && set "DONE=yes"
set "LINES=0"
for /f %%C in ('findstr /c:"queue_probe {\"t_us\"" "%OUT%\_probe.txt" ^| find /c /v ""') do set "LINES=%%C"
set "SUMMARY=no"
findstr /c:"] queue_probe_summary {" "%OUT%\_probe.txt" > "%OUT%\_summary.txt" 2>nul && set "SUMMARY=yes"
set "PATTERN=-"
for %%P in (a_b_serial a_b_per_eval_serial other unknown) do (
  findstr /c:"\"pattern\":\"%%P\"" "%OUT%\_summary.txt" >nul 2>&1 && set "PATTERN=%%P"
)
set "SAMEQ=-"
findstr /c:"\"same_queue\":true" "%OUT%\_summary.txt" >nul 2>&1 && set "SAMEQ=yes"
findstr /c:"\"same_queue\":false" "%OUT%\_summary.txt" >nul 2>&1 && set "SAMEQ=no"
set "BLAST=-"
findstr /c:"\"b_after_last_eval\":true" "%OUT%\_summary.txt" >nul 2>&1 && set "BLAST=yes"
findstr /c:"\"b_after_last_eval\":false" "%OUT%\_summary.txt" >nul 2>&1 && set "BLAST=no"
set "BPEREVAL=-"
findstr /c:"\"b_per_eval\":true" "%OUT%\_summary.txt" >nul 2>&1 && set "BPEREVAL=yes"
findstr /c:"\"b_per_eval\":false" "%OUT%\_summary.txt" >nul 2>&1 && set "BPEREVAL=no"
set "HOST=-"
rem the summary writes "host":true only in host mode; no key means the DLSSG path
if "%SUMMARY%"=="yes" set "HOST=no"
findstr /c:"\"host\":true" "%OUT%\_summary.txt" >nul 2>&1 && set "HOST=yes"
findstr /c:"\"host\":false" "%OUT%\_summary.txt" >nul 2>&1 && set "HOST=no"
rem O0b host mode: tag validity per resource type, then the host_reads_done verdict
set "TAGV="
for %%T in (depth mv hudless ui backbuffer) do (
  set "TV=-"
  for %%V in (none only_now until_present mixed unknown) do (
    findstr /c:"\"%%T\":\"%%V\"" "%OUT%\_summary.txt" >nul 2>&1 && set "TV=%%V"
  )
  set "TAGV=!TAGV! %%T=!TV!"
)
findstr /c:"] host_reads_done {" "%LOG%" > "%OUT%\_hrd.txt" 2>nul
set "HRD_EL=-"
findstr /c:"\"eligible\":true" "%OUT%\_hrd.txt" >nul 2>&1 && set "HRD_EL=yes"
findstr /c:"\"eligible\":false" "%OUT%\_hrd.txt" >nul 2>&1 && set "HRD_EL=no"
set "HRD_WHY=-"
for %%R in (ok fg_off no_tags unknown_validity until_present_depth until_present_mv until_present_hudless until_present_ui until_present_other) do (
  findstr /c:"\"reason\":\"%%R\"" "%OUT%\_hrd.txt" >nul 2>&1 && set "HRD_WHY=%%R"
)
del /q "%OUT%\_probe.txt" "%OUT%\_summary.txt" "%OUT%\_hrd.txt" >nul 2>&1
call :grd_report
set "HUNG=no"
findstr /c:"device removed detected by watchdog" "%LOG%" >nul && set "HUNG=yes"
findstr /c:"D3D12 device removed" "%LOG%" >nul && set "HUNG=yes"

>> "%OUT%\results.txt" echo %NAME%  build=%MON% %DAY% %YEAR% %BT% ok=%BUILDOK% path=!PATHLINE! armed=%ARMED% done=%DONE% event_lines=%LINES% summary=%SUMMARY% pattern=%PATTERN% same_queue=%SAMEQ% b_after_last_eval=%BLAST% b_per_eval=%BPEREVAL% host=%HOST% grd_summaries=%GRD_LINES% grd_done=%GRD_DONE% grd_sets=%GRD_SETS% grd_set_dropped=%GRD_DROP% grd_top_reason=!GRD_TOP! grd_reasons_seen=!GRD_SEEN: =,! tag_validity=!TAGV: =,! host_reads_eligible=%HRD_EL% host_reads_reason=%HRD_WHY% device_hung=%HUNG% optiscaler_log=%OPTI%
echo.
echo  Saved %NAME%
echo    build        : %MON% %DAY% %YEAR% %BT%  (578+: %BUILDOK%)
echo    Network path : !PATHLINE!
echo    probe        : armed=%ARMED%  done=%DONE%  event lines=%LINES%
echo    result       : pattern=%PATTERN%  same queue=%SAMEQ%  B after last eval=%BLAST%  B per eval=%BPEREVAL%  host=%HOST%
if /i "%RUN%"=="run1_dlssg" echo    inputs capt. : %GRD_DONE% of %GRD_SETS% frame sets   ^(dropped: %GRD_DROP%, top reason: !GRD_TOP!, seen:!GRD_SEEN!^)
if /i "%RUN%"=="run2_xefg_host" echo    tag validity :!TAGV!
if /i "%RUN%"=="run2_xefg_host" echo    host reads   : eligible=%HRD_EL%  reason=%HRD_WHY%
echo    device hung  : %HUNG%
if "%BUILDOK%"=="no" echo  WARNING: older than build 578. Update the mod and redo this run.
if "%INSTALLING%"=="yes" if "%ARMED%"=="no" echo  WARNING: the probe started installing but never armed. Send the logs, this is the hang being fixed.
if "%INSTALLSTALL%"=="yes" echo  WARNING: the probe install stalled for more than 1 s ^(see "queue_probe_install" in the log^).
if "%INSTALLING%"=="no" if "%ARMED%"=="no" echo  WARNING: the probe never started. XEFG_QUEUE_PROBE did not reach the game, or FG never ran. Restart Steam and redo.
if "%ARMED%"=="yes" if "%DONE%"=="no" echo  WARNING: the probe did not finish. Play at least 1 minute with frame generation ON and redo.
if /i "%RUN%"=="run2_xefg_host" if "%HOST%"=="no" echo  WARNING: this was not host mode. Set OptiScaler FG Output = XeFG, Save, restart the game and redo.
if /i "%RUN%"=="run1_dlssg" if "%HOST%"=="yes" echo  WARNING: this was host mode. Set OptiScaler FG Output = DLSSG, Save, restart the game and redo.
if /i "%RUN%"=="run1_dlssg" if "%BUILDOK%"=="yes" if "%GRD_LINES%"=="0" echo  NOTE: no game_reads_done summary lines. Play at least 15 seconds with frame generation ON.
if /i "%RUN%"=="run2_xefg_host" if "%HOST%"=="yes" if "%HRD_EL%"=="-" echo  NOTE: no host_reads_done line. Send the logs anyway.
if "%OPTI%"=="not_found" echo  NOTE: OptiScaler.log not found. Please attach it yourself.
if /i "%RUN%"=="run2_xefg_host" if not "%HOST%"=="yes" echo  WARNING: host mode did not attach. Check LoadAsiPlugins = true and that OptiScaler\plugins has dlssg_to_xefg_intel_is_better.asi, then redo Run 2.
echo.
echo  When you are done, press R, zip the "queue_probe_logs" folder and send it.
pause
goto menu

:grd_report
rem game_reads_done (InputsCaptured): sum the 10 s summaries, keep the last top_reason
set /a GRD_SETS=0, GRD_DONE=0, GRD_DROP=0, GRD_LINES=0
set "GRD_TOP=-"
findstr /c:"] game_reads_done_summary {" "%LOG%" > "%OUT%\_grd.txt" 2>nul
for /f "usebackq tokens=*" %%A in ("%OUT%\_grd.txt") do (
  set "L=%%A"
  set "L=!L:"=!"
  set /a GRD_LINES+=1
  set "S=!L:*{sets:=!"
  for /f "delims=," %%X in ("!S!") do set /a GRD_SETS+=%%X
  set "S=!L:*,done:=!"
  for /f "delims=," %%X in ("!S!") do set /a GRD_DONE+=%%X
  set "S=!L:*set_dropped:=!"
  for /f "delims=," %%X in ("!S!") do set /a GRD_DROP+=%%X
  set "S=!L:*top_reason:=!"
  set "GRD_TOP=!S:}=!"
)
set "GRD_SEEN="
findstr /c:"] game_reads_done {" "%LOG%" > "%OUT%\_grd.txt" 2>nul
for %%R in (ok no_context interp_off missing_input capture_failed fp16_no_context copy_mismatch subrect_mismatch verify_on mfg_direct intel_bridge vk_wmma_bridge vkd3d set_dropped) do (
  findstr /c:"\"reason\":\"%%R\"" "%OUT%\_grd.txt" >nul && set "GRD_SEEN=!GRD_SEEN! %%R"
)
if not defined GRD_SEEN set "GRD_SEEN= -"
del /q "%OUT%\_grd.txt" >nul 2>&1
exit /b 0

:xefg_pick_log
rem v17r124a: when the game folder is read-only the mod logs under %LOCALAPPDATA%\dlssg-to-xefg (one folder per game)
set "LOG=%HERE%dlssg_to_xefg_intel_is_better.log"
if exist "%LOG%" exit /b 0
for /f "delims=" %%F in ('dir /b /s /o:d "%LOCALAPPDATA%\dlssg-to-xefg\dlssg_to_xefg_intel_is_better.log" 2^>nul') do set "LOG=%%F"
exit /b 0
