@echo off
setlocal EnableExtensions EnableDelayedExpansion
title XeMFG XMX - GPU profile capture (build 541+)

rem One file for the short profiling runs:
rem   1 = GPU profiler run (any GPU): pso_role, mfg_copies and GPU time stage spans
rem   2 = RTX per-pass A/B, CUDA vs stock (writes dlssg_to_xefg_ab.txt)
rem   V = also compare OutputReal between calls (XEFG_MFG_COPIES_VERIFY=1)
rem   D = also dump the 4004-byte shaders (XEFG_DUMP_PSO_BYTES=4004, build 551+, GTX 1080 / model 18)
rem Put this file next to dlssg_to_xefg_intel_is_better.dll
set "HERE=%~dp0"
set "LOG=%HERE%dlssg_to_xefg_intel_is_better.log"
call :xefg_pick_log
set "ABTXT=%HERE%dlssg_to_xefg_ab.txt"
set "OUT=%HERE%profile_capture_logs"
if not exist "%OUT%" mkdir "%OUT%"

:menu
cls
echo ============================================================
echo  XeMFG XMX - GPU profile capture  (build 541+)
echo ============================================================
echo  Current test variables:
reg query HKCU\Environment 2>nul | findstr /i "XEFG_GPU_PROFILER XEFG_MFG_COPIES_VERIFY XEFG_DUMP_PSO_BYTES" || echo    none set
if exist "%ABTXT%" (echo  A/B file      : dlssg_to_xefg_ab.txt present) else (echo  A/B file      : none)
echo.
echo   1  Run 1: GPU profiler (any GPU, about 2 minutes)
echo   2  Run 2: RTX only - CUDA vs stock per-pass A/B (about 3 minutes)
echo   V  Toggle OutputReal compare (XEFG_MFG_COPIES_VERIFY) on/off
echo   D  Toggle 4004-byte shader dump (XEFG_DUMP_PSO_BYTES) on/off
echo   S  Save the run you just played
echo   R  Reset (remove the variables and the A/B file)
echo   Q  Quit
echo.
set "choice="
set /p "choice=Choose: "
if /i "%choice%"=="1" goto run1
if /i "%choice%"=="2" goto run2
if /i "%choice%"=="V" goto toggleverify
if /i "%choice%"=="D" goto toggledump
if /i "%choice%"=="S" goto save
if /i "%choice%"=="R" goto reset
if /i "%choice%"=="Q" exit /b 0
goto menu

:run1
if exist "%ABTXT%" del /q "%ABTXT%"
reg add HKCU\Environment /v XEFG_GPU_PROFILER /t REG_SZ /d 1 /f >nul
call :refresh
> "%OUT%\_current.txt" echo run1_gpu_profiler
echo.
echo  Set. NOW:
echo   1. Fully close the game AND Steam (tray icon -^> Exit), start them again.
echo   2. Start the game, FG 3x, keep your usual Network path
echo      (GTX 10xx: DP4A Performance, RTX: default / CUDA).
echo   3. Play about 2 minutes, then exit to desktop normally.
echo   4. Wait 10 s, come back here and press S.
echo.
pause
goto menu

:run2
reg delete HKCU\Environment /v XEFG_GPU_PROFILER /f >nul 2>&1
call :refresh
> "%ABTXT%" echo frames=120 warmup=24 delay=60 passes=1
>> "%ABTXT%" echo cuda: route=cuda
>> "%ABTXT%" echo stock: route=stock
> "%OUT%\_current.txt" echo run2_rtx_cuda_vs_stock
echo.
echo  Set (dlssg_to_xefg_ab.txt written). NOW:
echo   1. Fully close the game AND Steam, start them again.
echo   2. Start the game, FG 3x, Network path default (CUDA).
echo   3. Stand or move slowly in ONE spot for about 3 minutes.
echo      The picture does not change: the mod switches between two ways of
echo      running the same network every few seconds.
echo   4. Exit to desktop normally, wait 10 s, come back here and press S.
echo.
pause
goto menu

:toggleverify
reg query HKCU\Environment /v XEFG_MFG_COPIES_VERIFY >nul 2>&1
if errorlevel 1 (
  reg add HKCU\Environment /v XEFG_MFG_COPIES_VERIFY /t REG_SZ /d 1 /f >nul
  echo  OutputReal compare: ON
) else (
  reg delete HKCU\Environment /v XEFG_MFG_COPIES_VERIFY /f >nul 2>&1
  echo  OutputReal compare: OFF
)
call :refresh
pause
goto menu

:toggledump
reg query HKCU\Environment /v XEFG_DUMP_PSO_BYTES >nul 2>&1
if errorlevel 1 (
  reg add HKCU\Environment /v XEFG_DUMP_PSO_BYTES /t REG_SZ /d 4004 /f >nul
  echo  4004-byte shader dump: ON  ^(files xefg_pso_4004_*.dxil appear next to the DLL^)
) else (
  reg delete HKCU\Environment /v XEFG_DUMP_PSO_BYTES /f >nul 2>&1
  echo  4004-byte shader dump: OFF
)
call :refresh
pause
goto menu

:reset
reg delete HKCU\Environment /v XEFG_GPU_PROFILER /f >nul 2>&1
reg delete HKCU\Environment /v XEFG_MFG_COPIES_VERIFY /f >nul 2>&1
reg delete HKCU\Environment /v XEFG_DUMP_PSO_BYTES /f >nul 2>&1
call :refresh
if exist "%ABTXT%" del /q "%ABTXT%"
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
set "ABCSV=no"
if exist "%HERE%dlssg_to_xefg_ab.csv" (
  copy /y "%HERE%dlssg_to_xefg_ab.csv" "%OUT%\%NAME%_ab.csv" >nul
  set "ABCSV=yes"
)
set "PASSCSV=no"
if exist "%HERE%dlssg_to_xefg_ab_passes.csv" (
  copy /y "%HERE%dlssg_to_xefg_ab_passes.csv" "%OUT%\%NAME%_ab_passes.csv" >nul
  set "PASSCSV=yes"
)
set "OPTI=not_found"
for %%P in ("%HERE%..\..\..\" "%HERE%..\..\..\..\" "%HERE%" "%HERE%..\") do (
  if "!OPTI!"=="not_found" if exist "%%~POptiScaler.log" (
    copy /y "%%~POptiScaler.log" "%OUT%\%NAME%_OptiScaler.log" >nul
    set "OPTI=copied"
  )
)

rem Build check: #541 was built on Dec 18 2026 after 12:00 UTC
set "MON=?" & set "DAY=0" & set "YEAR=0" & set "HH=0" & set "BT="
for /f "tokens=5-8" %%A in ('findstr /c:"Session: build" "%LOG%"') do (
  set "MON=%%A" & set "DAY=%%B" & set "YEAR=%%C" & set "BT=%%D"
)
set "YEAR=%YEAR:,=%"
if defined BT set "HH=%BT:~0,2%"
if "%HH:~0,1%"=="0" set "HH=%HH:~1,1%"
set "BUILDOK=no"
if %YEAR% GTR 2026 set "BUILDOK=yes"
if "%YEAR%"=="2026" if /i "%MON%"=="Dec" if %DAY% GTR 18 set "BUILDOK=yes"
if "%YEAR%"=="2026" if /i "%MON%"=="Dec" if %DAY% EQU 18 if %HH% GEQ 12 set "BUILDOK=yes"
rem Build #551 (pso_role by FNV, shader_miss bytes, 4004 splat log, shader dump) was built Dec 18 2026 after 22:00 UTC
set "NEWOK=no"
if %YEAR% GTR 2026 set "NEWOK=yes"
if "%YEAR%"=="2026" if /i "%MON%"=="Dec" if %DAY% GTR 18 set "NEWOK=yes"
if "%YEAR%"=="2026" if /i "%MON%"=="Dec" if %DAY% EQU 18 if %HH% GEQ 22 set "NEWOK=yes"

set "PATHLINE=-"
for /f "tokens=*" %%A in ('findstr /c:"] Network path: " "%LOG%"') do set "PATHLINE=%%A"
set "PATHLINE=!PATHLINE:*Network path: =!"
set "CUDA=no"
findstr /c:"cuda_route \"state\":\"active\"" "%LOG%" >nul && set "CUDA=yes"
set "ROLES=0"
for /f %%C in ('findstr /c:"] pso_role {" "%LOG%" ^| find /c /v ""') do set "ROLES=%%C"
set "SPLAT18=no"
findstr /c:"3544680502281068082690" "%LOG%" >nul && set "SPLAT18=yes"
set "MATCHED=0"
for /f %%C in ('findstr /c:"] pso_role {" "%LOG%" ^| findstr /c:"\"match\":\"fnv\"" ^| find /c /v ""') do set "MATCHED=%%C"
set "SPLAT4004=no"
findstr /c:"splat_shader" "%LOG%" | findstr /c:"\"bytes\":4004" >nul && set "SPLAT4004=yes"
set "D3DC=-"
findstr /c:"] d3dcompiler {" "%LOG%" | findstr /c:"\"system32\":true" >nul && set "D3DC=system32"
findstr /c:"] d3dcompiler {" "%LOG%" | findstr /c:"\"system32\":false" >nul && set "D3DC=not_system32"
set "DXIL=0"
for %%F in ("%HERE%xefg_pso_*.dxil") do (
  copy /y "%%~fF" "%OUT%\%NAME%_%%~nxF" >nul
  set /a DXIL+=1
)
set "COPIES=0"
for /f %%C in ('findstr /c:"] mfg_copies {" "%LOG%" ^| find /c /v ""') do set "COPIES=%%C"
set "GPUT=0"
for /f %%C in ('findstr /c:"GPU time (60-frame avg)" "%LOG%" ^| find /c /v ""') do set "GPUT=%%C"
set "SPANS=no"
findstr /c:"GPU time (60-frame avg)" "%LOG%" | findstr /c:"generated_copy=" >nul && set "SPANS=yes"
set "ABARMED=no"
findstr /c:"In-game A/B armed" "%LOG%" >nul && set "ABARMED=yes"
set "ABROUNDS=0"
for /f %%C in ('findstr /c:"In-game A/B round" "%LOG%" ^| find /c /v ""') do set "ABROUNDS=%%C"
set "HUNG=no"
findstr /c:"device removed detected by watchdog" "%LOG%" >nul && set "HUNG=yes"

>> "%OUT%\results.txt" echo %NAME%  build=%MON% %DAY% %YEAR% %BT% ok=%BUILDOK% path=!PATHLINE! cuda_active=%CUDA% pso_role_lines=%ROLES% model18_splat_key=%SPLAT18% pso_role_matched=%MATCHED% splat4004_logged=%SPLAT4004% d3dcompiler=%D3DC% dxil_dumped=%DXIL% mfg_copies_lines=%COPIES% gpu_time_lines=%GPUT% stage_spans=%SPANS% ab_armed=%ABARMED% ab_rounds=%ABROUNDS% ab_csv=%ABCSV% ab_passes_csv=%PASSCSV% device_hung=%HUNG% optiscaler_log=%OPTI%
echo.
echo  Saved %NAME%
echo    build            : %MON% %DAY% %YEAR% %BT%  (541+: %BUILDOK%)
echo    Network path     : !PATHLINE!   (CUDA active: %CUDA%)
echo    pso_role lines   : %ROLES%   (matched to a ShaderPort key: %MATCHED%)
echo    model 18 splat   : key seen=%SPLAT18%  4004-byte splat logged=%SPLAT4004%  .dxil copied=%DXIL%
echo    d3dcompiler      : %D3DC%
echo    mfg_copies lines : %COPIES%
echo    GPU time lines   : %GPUT%   (stage spans: %SPANS%)
echo    A/B              : armed=%ABARMED% rounds=%ABROUNDS% csv=%ABCSV% passes_csv=%PASSCSV%
echo    device hung      : %HUNG%
if "%BUILDOK%"=="no" echo  WARNING: older than build 541. Update the mod and redo this run.
if "%NEWOK%"=="no" echo  NOTE: older than build 551 - pso_role matching, the 4004 splat line and the shader dump need 551 or newer.
if "%NEWOK%"=="yes" if not "%ROLES%"=="0" if "%MATCHED%"=="0" echo  NOTE: no pso_role line matched a ShaderPort key. Send the logs anyway.
if "%ROLES%"=="0" echo  WARNING: no pso_role lines - not build 541 or newer, or frame generation never started.
if /i "%RUN%"=="run1_gpu_profiler" if "%GPUT%"=="0" echo  WARNING: no GPU time lines - XEFG_GPU_PROFILER did not reach the game. Restart Steam and redo.
if /i "%RUN%"=="run2_rtx_cuda_vs_stock" if "%CUDA%"=="no" echo  WARNING: the CUDA route was not active - run 2 is for RTX cards on the default Network path.
if /i "%RUN%"=="run2_rtx_cuda_vs_stock" if "%ABARMED%"=="no" echo  WARNING: the A/B test did not start. Check that dlssg_to_xefg_ab.txt is next to the DLL and redo.
if /i "%RUN%"=="run2_rtx_cuda_vs_stock" if "%ABARMED%"=="yes" if "%PASSCSV%"=="no" echo  WARNING: no per-pass CSV - play the full 3 minutes and exit the game normally.
if "%COPIES%"=="0" echo  NOTE: no mfg_copies lines - normal if OptiScaler FG Output is XeFG (host mode) instead of DLSSG.
if "%OPTI%"=="not_found" echo  NOTE: OptiScaler.log not found. Please attach it yourself.
echo.
echo  When you are done, press R, zip the "profile_capture_logs" folder and send it.
pause
goto menu

:xefg_pick_log
rem v17r124a: when the game folder is read-only the mod logs under %LOCALAPPDATA%\dlssg-to-xefg (one folder per game)
set "LOG=%HERE%dlssg_to_xefg_intel_is_better.log"
if exist "%LOG%" exit /b 0
for /f "delims=" %%F in ('dir /b /s /o:d "%LOCALAPPDATA%\dlssg-to-xefg\dlssg_to_xefg_intel_is_better.log" 2^>nul') do set "LOG=%%F"
exit /b 0
