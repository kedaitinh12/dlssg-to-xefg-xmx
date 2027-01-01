@echo off
setlocal EnableExtensions EnableDelayedExpansion
title XeMFG XMX - MFG direct output A/B (C1a + InputsCaptured, build 559+)

rem C1a: at 3x or more, XeFG writes the first generated frame straight into the game's output
rem (one copy less per real frame). Opt-in: XEFG_MFG_DIRECT_OUTPUT=1.
rem   1 = copy path (as today)          XEFG_GPU_PROFILER=1
rem   2 = direct first frame (C1a)      XEFG_GPU_PROFILER=1 + XEFG_MFG_DIRECT_OUTPUT=1
rem Both with XEFG_COMPOSE_INTO_OUTPUT=0: the mod's own composition writes no frame into the game's output then.
rem Run 1 also dumps 4004-byte shaders (XEFG_DUMP_PSO_BYTES=4004, model 18 splat on GTX 10xx) and both runs
rem report pso_role matching and which d3dcompiler loaded, so this test also covers the Test A / B re-runs.
rem Put this file next to dlssg_to_xefg_intel_is_better.dll
set "HERE=%~dp0"
set "LOG=%HERE%dlssg_to_xefg_intel_is_better.log"
call :xefg_pick_log
set "OUT=%HERE%mfg_direct_ab_logs"
if not exist "%OUT%" mkdir "%OUT%"

:menu
cls
echo ============================================================
echo  XeMFG XMX - MFG direct output A/B  (C1a, FG 3x or more)
echo ============================================================
echo  Current test variables:
reg query HKCU\Environment 2>nul | findstr /i "XEFG_GPU_PROFILER XEFG_MFG_DIRECT_OUTPUT XEFG_COMPOSE_INTO_OUTPUT XEFG_DUMP_PSO_BYTES" || echo    none set
echo.
echo   1  Run 1: copy path (as today), about 2 minutes
echo   2  Run 2: direct first frame (C1a), about 2 minutes
echo   S  Save the run you just played
echo   R  Reset (remove the test variables)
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
reg add HKCU\Environment /v XEFG_GPU_PROFILER /t REG_SZ /d 1 /f >nul
reg delete HKCU\Environment /v XEFG_MFG_DIRECT_OUTPUT /f >nul 2>&1
reg add HKCU\Environment /v XEFG_COMPOSE_INTO_OUTPUT /t REG_SZ /d 0 /f >nul
reg add HKCU\Environment /v XEFG_DUMP_PSO_BYTES /t REG_SZ /d 4004 /f >nul
> "%OUT%\_current.txt" echo run1_copy
goto armed

:run2
reg add HKCU\Environment /v XEFG_GPU_PROFILER /t REG_SZ /d 1 /f >nul
reg add HKCU\Environment /v XEFG_MFG_DIRECT_OUTPUT /t REG_SZ /d 1 /f >nul
reg add HKCU\Environment /v XEFG_COMPOSE_INTO_OUTPUT /t REG_SZ /d 0 /f >nul
reg delete HKCU\Environment /v XEFG_DUMP_PSO_BYTES /f >nul 2>&1
> "%OUT%\_current.txt" echo run2_direct
goto armed

:armed
call :refresh
echo.
echo  Set. NOW:
echo   1. Fully close the game AND Steam (tray icon -^> Exit), start them again.
echo   2. Start the game with FG 3x (or 4x), your usual Network path and settings.
echo   3. Same save and spot for both runs. Play about 2 minutes:
echo        30 s  stand still
echo        60 s  turn the camera left and right, slow then fast
echo        30 s  play normally
echo      Record a 60 fps clip of the camera turns if you can.
echo   4. Exit to desktop normally, wait 10 s, come back here and press S.
echo.
pause
goto menu

:reset
reg delete HKCU\Environment /v XEFG_GPU_PROFILER /f >nul 2>&1
reg delete HKCU\Environment /v XEFG_MFG_DIRECT_OUTPUT /f >nul 2>&1
reg delete HKCU\Environment /v XEFG_COMPOSE_INTO_OUTPUT /f >nul 2>&1
reg delete HKCU\Environment /v XEFG_DUMP_PSO_BYTES /f >nul 2>&1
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
set /p "ANS=Any flicker, tearing or an old frame showing during camera turns?  Y / N / U (unsure): "
set "ART=unsure"
if /i "!ANS!"=="Y" set "ART=yes"
if /i "!ANS!"=="N" set "ART=no"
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

rem Build check: #559 was built on Dec 19 2026 after 03:00 UTC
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
if "%YEAR%"=="2026" if /i "%MON%"=="Dec" if %DAY% EQU 19 if %HH% GEQ 3 set "BUILDOK=yes"

set "PATHLINE=-"
for /f "tokens=*" %%A in ('findstr /c:"] Network path: " "%LOG%"') do set "PATHLINE=%%A"
set "PATHLINE=!PATHLINE:*Network path: =!"

rem mfg_copies lines hold quotes: write them to a file and search the file
findstr /c:"] mfg_copies {" "%LOG%" > "%OUT%\_copies.txt" 2>nul
set "COPIES=0"
for /f %%C in ('type "%OUT%\_copies.txt" ^| find /c /v ""') do set "COPIES=%%C"
set "DIRECT=no"
findstr /c:"\"direct_first\":" "%OUT%\_copies.txt" | findstr /v /c:"\"direct_first\":0," >nul && set "DIRECT=yes"
set "REASON=-"
for %%R in (ok env_off off_in_menu model_disallowed vk_wmma custom_interp intel_bridge no_uav fmt_mismatch size_mismatch alias_output_real alias_resource strict_subrect not_mfg_first) do (
  findstr /c:"\"direct_first_reason\":\"%%R\"" "%OUT%\_copies.txt" >nul && set "REASON=%%R"
)
set "PTRSTABLE=-"
findstr /c:"\"out_ptr_stable\":true" "%OUT%\_copies.txt" >nul && set "PTRSTABLE=yes"
findstr /c:"\"out_ptr_stable\":false" "%OUT%\_copies.txt" >nul && set "PTRSTABLE=no"
rem generated copies per real frame over the whole run: sum copy_counts.generated / sum real_frames
set /a GSUM=0, RSUM=0
for /f "usebackq tokens=*" %%A in ("%OUT%\_copies.txt") do (
  set "L=%%A"
  set "L=!L:"=!"
  set "S=!L:*real_frames:=!"
  for /f "delims=," %%X in ("!S!") do set /a RSUM+=%%X
  set "S=!L:*copy_counts:=!"
  set "S=!S:*generated:=!"
  for /f "delims=,}" %%X in ("!S!") do set /a GSUM+=%%X
)
set "GEN=-"
if !RSUM! GTR 0 (
  set /a G100=GSUM*100/RSUM, GI=G100/100, GF=100+G100%%100
  set "GEN=!GI!.!GF:~1!"
)
del /q "%OUT%\_copies.txt" >nul 2>&1
call :grd_report
set "GPUT=0"
for /f %%C in ('findstr /c:"GPU time (60-frame avg)" "%LOG%" ^| find /c /v ""') do set "GPUT=%%C"
rem generated_copy ms averaged over every GPU time line (values parsed as microseconds)
set /a USUM=0, UCNT=0
for /f "tokens=*" %%A in ('findstr /c:"GPU time (60-frame avg)" "%LOG%"') do (
  set "L=%%A"
  set "V=!L:*generated_copy=!"
  if not "!V!"=="!L!" (
    set "V=!V:~1!"
    set "V=!V:]=!"
    for /f "tokens=1,2 delims=." %%I in ("!V!") do (
      set "F=%%J000"
      set "F=!F:~0,3!"
      set /a USUM+=%%I*1000+1!F!-1000, UCNT+=1
    )
  )
)
set "LASTGEN=-"
if !UCNT! GTR 0 (
  set /a UAVG=USUM/UCNT, UI=UAVG/1000, UF=1000+UAVG%%1000
  set "LASTGEN=!UI!.!UF:~1!"
)
set "ROLES=0"
for /f %%C in ('findstr /c:"] pso_role {" "%LOG%" ^| find /c /v ""') do set "ROLES=%%C"
set "MATCHED=0"
for /f %%C in ('findstr /c:"] pso_role {" "%LOG%" ^| findstr /c:"\"match\":\"fnv\"" ^| find /c /v ""') do set "MATCHED=%%C"
set "SPLAT4004=no"
findstr /c:"splat_shader" "%LOG%" | findstr /c:"\"bytes\":4004" >nul && set "SPLAT4004=yes"
set "D3DC=-"
findstr /c:"] d3dcompiler {" "%LOG%" | findstr /c:"\"system32\":true" >nul && set "D3DC=system32"
findstr /c:"] d3dcompiler {" "%LOG%" | findstr /c:"\"system32\":false" >nul && set "D3DC=not_system32"
set "X3506=no"
findstr /c:"X3506" "%LOG%" >nul && set "X3506=yes"
set "DXIL=0"
for %%F in ("%HERE%xefg_pso_*.dxil") do (
  copy /y "%%~fF" "%OUT%\%NAME%_%%~nxF" >nul
  set /a DXIL+=1
)
set "EXECERR=0"
for /f %%C in ('findstr /c:"XeFG Execute error" "%LOG%" ^| find /c /v ""') do set "EXECERR=%%C"
set "HUNG=no"
findstr /c:"device removed detected by watchdog" "%LOG%" >nul && set "HUNG=yes"
findstr /c:"D3D12 device removed" "%LOG%" >nul && set "HUNG=yes"

>> "%OUT%\results.txt" echo %NAME%  artifacts=%ART% build=%MON% %DAY% %YEAR% %BT% ok=%BUILDOK% path=!PATHLINE! mfg_copies_lines=%COPIES% direct_first=%DIRECT% reason=%REASON% out_ptr_stable=%PTRSTABLE% generated_per_real=%GEN% generated_copy_ms_avg=!LASTGEN! gpu_time_lines=%GPUT% pso_role=%ROLES% pso_role_matched=%MATCHED% splat4004_logged=%SPLAT4004% dxil_dumped=%DXIL% d3dcompiler=%D3DC% x3506=%X3506% grd_summaries=%GRD_LINES% grd_done=%GRD_DONE% grd_sets=%GRD_SETS% grd_set_dropped=%GRD_DROP% grd_top_reason=!GRD_TOP! grd_reasons_seen=!GRD_SEEN: =,! execute_errors=%EXECERR% device_hung=%HUNG% optiscaler_log=%OPTI%
echo.
echo  Saved %NAME%
echo    build             : %MON% %DAY% %YEAR% %BT%  (559+: %BUILDOK%)
echo    Network path      : !PATHLINE!
echo    direct first frame: %DIRECT%   (reason: %REASON%, output pointer stable: %PTRSTABLE%)
echo    generated copies  : %GEN% per real frame   (generated_copy avg: !LASTGEN! ms)
echo    execute errors    : %EXECERR%   device hung: %HUNG%
echo    pso_role          : %ROLES% lines, %MATCHED% matched to a ShaderPort key
echo    4004-byte shaders : splat logged=%SPLAT4004%  .dxil copied=%DXIL%
echo    d3dcompiler       : %D3DC%   (X3506 error: %X3506%)
echo    inputs captured   : %GRD_DONE% of %GRD_SETS% frame sets   (dropped: %GRD_DROP%, top reason: !GRD_TOP!)
echo    reasons seen      :!GRD_SEEN!
if "%BUILDOK%"=="no" echo  WARNING: older than build 559. Update the mod and redo this run.
if "%COPIES%"=="0" echo  WARNING: no mfg_copies lines. This test needs OptiScaler FG Output = DLSSG and FG 3x or more.
if "%GPUT%"=="0" echo  WARNING: no GPU time lines - XEFG_GPU_PROFILER did not reach the game. Restart Steam and redo.
if /i "%RUN%"=="run2_direct" if "%DIRECT%"=="no" if "%REASON%"=="off_in_menu" echo  WARNING: XEFG_MFG_DIRECT_OUTPUT did not reach the game. Restart Steam fully and redo.
if /i "%RUN%"=="run2_direct" if "%DIRECT%"=="no" if not "%REASON%"=="off_in_menu" echo  NOTE: direct output could not be used in this game ^(reason: %REASON%^). Send the logs anyway.
if /i "%RUN%"=="run1_copy" if "%DIRECT%"=="yes" echo  WARNING: direct output was on in the copy run. Press 1 again, restart Steam and redo.
if not "%EXECERR%"=="0" echo  NOTE: XeFG Execute errors in this run. Send the logs.
if "%BUILDOK%"=="yes" if "%GRD_LINES%"=="0" echo  NOTE: no game_reads_done summary lines. Play at least 15 seconds with frame generation on.
if /i "%RUN%"=="run1_copy" if not "%GRD_SETS%"=="0" if "%GRD_DONE%"=="0" echo  NOTE: inputs were never reported as captured ^(top reason: !GRD_TOP!^). Send the logs anyway.
if "%OPTI%"=="not_found" echo  NOTE: OptiScaler.log not found. Please attach it yourself.
echo.
echo  Next: do the other run. When done, press R, zip "mfg_direct_ab_logs" with your clips and send it.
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
