@echo off
setlocal EnableExtensions EnableDelayedExpansion
title XeMFG XMX - ReShade freeze A/B (build 536+)

rem Freeze right after pressing Play with ReShade + CUDA model 16. Runs:
rem   0 = everything as usual (baseline on the new build)
rem   A = CUDA route off (XEFG_TENSOR_CORES=0), ReShade and RenoDX as usual
rem   B = CUDA route on, RenoDX add-on disabled, ReShade stays
rem   C = new PSO stream route off (XEFG_PSO_STREAM_ROUTE=0), everything else as usual
rem Put this file next to dlssg_to_xefg_intel_is_better.dll
set "HERE=%~dp0"
set "LOG=%HERE%dlssg_to_xefg_intel_is_better.log"
call :xefg_pick_log
set "OUT=%HERE%reshade_freeze_ab_logs"
if not exist "%OUT%" mkdir "%OUT%"

rem The game folder holds ReShade's dxgi.dll and the RenoDX add-on: search up from here
set "GAMEDIR="
for %%D in ("%HERE%." "%HERE%.." "%HERE%..\.." "%HERE%..\..\.." "%HERE%..\..\..\.." "%HERE%..\..\..\..\..") do (
  if not defined GAMEDIR if exist "%%~fD\renodx-dlss5.addon64" set "GAMEDIR=%%~fD"
  if not defined GAMEDIR if exist "%%~fD\renodx-dlss5.addon64.off" set "GAMEDIR=%%~fD"
)

:menu
cls
echo ============================================================
echo  XeMFG XMX - ReShade freeze A/B  (build 536+)
echo ============================================================
echo  Game folder : %GAMEDIR%
if not defined GAMEDIR echo  ^(renodx-dlss5.addon64 not found above this folder - run B cannot switch it^)
set "RENO=on"
if defined GAMEDIR if exist "%GAMEDIR%\renodx-dlss5.addon64.off" set "RENO=OFF (renamed)"
echo  RenoDX add-on : %RENO%
echo  Test variables:
reg query HKCU\Environment 2>nul | findstr /i "XEFG_TENSOR_CORES XEFG_PSO_STREAM_ROUTE" || echo    none set
echo.
echo   0  Run 0: everything as usual (baseline)            [required, do it first]
echo   A  Run A: CUDA off (XEFG_TENSOR_CORES=0), RenoDX on
echo   B  Run B: CUDA on, RenoDX add-on off (ReShade stays)
echo   C  Run C: new PSO stream route off (XEFG_PSO_STREAM_ROUTE=0)
echo   S  Save the run you just played
echo   R  Restore everything (remove the variables, RenoDX back on)
echo   Q  Quit
echo.
echo  Do 0 first. If 0 freezes: then A, B and C. If 0 does NOT freeze: then C only.
echo  Press S after EACH run, R at the end.
echo.
set "choice="
set /p "choice=Choose: "
if /i "%choice%"=="0" goto run0
if /i "%choice%"=="A" goto runA
if /i "%choice%"=="B" goto runB
if /i "%choice%"=="C" goto runC
if /i "%choice%"=="S" goto save
if /i "%choice%"=="R" goto restore
if /i "%choice%"=="Q" exit /b 0
goto menu

:run0
call :reno on
call :clearvars
call :refresh
> "%OUT%\_current.txt" echo run0_baseline
goto done

:runA
call :reno on
call :clearvars
reg add HKCU\Environment /v XEFG_TENSOR_CORES /t REG_SZ /d 0 /f >nul
call :refresh
> "%OUT%\_current.txt" echo runA_cuda_off
goto done

:runB
call :clearvars
call :refresh
call :reno off
> "%OUT%\_current.txt" echo runB_renodx_off
goto done

:runC
call :reno on
call :clearvars
reg add HKCU\Environment /v XEFG_PSO_STREAM_ROUTE /t REG_SZ /d 0 /f >nul
call :refresh
> "%OUT%\_current.txt" echo runC_stream_route_off
goto done

:restore
call :clearvars
call :refresh
call :reno on
echo.
echo  Restored. Restart Steam before normal play.
pause
goto menu

:reno
if not defined GAMEDIR exit /b 0
if /i "%~1"=="off" if exist "%GAMEDIR%\renodx-dlss5.addon64" ren "%GAMEDIR%\renodx-dlss5.addon64" "renodx-dlss5.addon64.off"
if /i "%~1"=="on" if exist "%GAMEDIR%\renodx-dlss5.addon64.off" ren "%GAMEDIR%\renodx-dlss5.addon64.off" "renodx-dlss5.addon64"
exit /b 0

:clearvars
reg delete HKCU\Environment /v XEFG_TENSOR_CORES /f >nul 2>&1
reg delete HKCU\Environment /v XEFG_PSO_STREAM_ROUTE /f >nul 2>&1
exit /b 0

:refresh
rem setx broadcasts the change so Explorer/Steam pick up the adds and deletes above
setx XEFG_TEST_REFRESH 1 >nul
reg delete HKCU\Environment /v XEFG_TEST_REFRESH /f >nul 2>&1
exit /b 0

:done
echo.
echo  Set. NOW:
echo   1. Fully close the game AND Steam (tray icon -^> Exit).
echo   2. Start Steam again, start the game. Network path stays at the default (CUDA).
echo   3. Press Play like before.
echo   4. If it freezes: wait 10 s, End Task the game in Task Manager.
echo      If it runs: play 30 s, then quit from the game menu.
echo   5. Come back here and press S BEFORE starting the game again.
echo.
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
set "RESULT="
set /p "RESULT=Did it freeze? (y/n): "
set /a N=0
if exist "%OUT%\results.txt" for /f %%L in ('type "%OUT%\results.txt" ^| find /c /v ""') do set /a N=%%L
set /a N+=1
set "NAME=%N%_%RUN%_freeze-%RESULT%"
copy /y "%LOG%" "%OUT%\%NAME%.log" >nul

rem Build check: #536 was built on Dec 18 2026 after 10:00 UTC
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
if "%YEAR%"=="2026" if /i "%MON%"=="Dec" if %DAY% EQU 18 if %HH% GEQ 10 set "BUILDOK=yes"

set "TENSOROFF=no"
findstr /c:"Tensor-core route disabled by XEFG_TENSOR_CORES" "%LOG%" >nul && set "TENSOROFF=yes"
set "CUDA=no"
findstr /c:"cuda_route \"state\":\"active\"" "%LOG%" >nul && set "CUDA=yes"
set "PATHLINE=-"
for /f "tokens=*" %%A in ('findstr /c:"] Network path: " "%LOG%"') do set "PATHLINE=%%A"
set "PATHLINE=!PATHLINE:*Network path: =!"
set "RESHADE=no"
findstr /c:"cuda_route_device \"owner\":\"dxgi.dll\"" "%LOG%" >nul && set "RESHADE=yes"
set "INTERP=no"
findstr /c:"-> interpolated" "%LOG%" >nul && set "INTERP=yes"
set "CADENCE=0"
for /f %%C in ('findstr /c:"] cadence " "%LOG%" ^| find /c /v ""') do set "CADENCE=%%C"
set "CLEAN=no"
findstr /c:"Session end (clean exit)" "%LOG%" >nul && set "CLEAN=yes"
set "EXITCRASH=no"
findstr /c:"Unhandled exception" "%LOG%" >nul && set "EXITCRASH=yes"
set "LOGFROZE=no"
if "%INTERP%"=="yes" if "%CADENCE%"=="0" set "LOGFROZE=yes"

set "PSOLINE=none"
set "HASPSO=no"
for /f "tokens=1,* delims={" %%A in ('findstr /c:"] pso_hook {" "%LOG%"') do set "PSOLINE={%%B"
findstr /c:"] pso_hook {" "%LOG%" >nul && set "HASPSO=yes"
set "HASSTREAM=no"
> "%OUT%\_pso_line.txt" echo(!PSOLINE!
findstr /c:"stream_calls" "%OUT%\_pso_line.txt" >nul && set "HASSTREAM=yes"
set "SPROV=?"
if "%HASSTREAM%"=="yes" set "SPROV=yes"
findstr /c:"\"stream_provider\":0," "%OUT%\_pso_line.txt" >nul && set "SPROV=0"
set "SREF=?"
if "%HASSTREAM%"=="yes" set "SREF=yes"
findstr /c:"\"stream_refused\":0," "%OUT%\_pso_line.txt" >nul && set "SREF=0"
findstr /c:"\"stream_refused\":0}" "%OUT%\_pso_line.txt" >nul && set "SREF=0"
rem With ReShade in front and the stream route off, provider PSOs skip the blob cache: hits=0, misses=0
set "CACHE00=no"
findstr /c:"pso_cache_hits=0, pso_cache_misses=0" "%LOG%" >nul && set "CACHE00=yes"
set "CUDALAYERS=0"
for /f %%C in ('findstr /c:"] cuda_layer " "%LOG%" ^| find /c /v ""') do set "CUDALAYERS=%%C"
set "STALL=none"
for /f "tokens=1,* delims={" %%A in ('findstr /c:"] stall {" "%LOG%"') do set "STALL={%%B"
set "HUNG=no"
findstr /c:"device removed detected by watchdog" "%LOG%" >nul && set "HUNG=yes"

>> "%OUT%\results.txt" echo %NAME%  build=%MON% %DAY% %YEAR% %BT% ok=%BUILDOK% tensor_off=%TENSOROFF% cuda_active=%CUDA% reshade_wrap=%RESHADE% renodx=%RENO% interpolated=%INTERP% cadence_lines=%CADENCE% log_froze=%LOGFROZE% clean_exit=%CLEAN% exit_crash=%EXITCRASH% device_hung=%HUNG% cuda_layers=%CUDALAYERS% stream_provider=%SPROV% stream_refused=%SREF% cache_0_0=%CACHE00% stall=!STALL! path=!PATHLINE! pso_hook=!PSOLINE!
echo.
echo  Saved %NAME%
echo    build             : %MON% %DAY% %YEAR% %BT%  (536+: %BUILDOK%)
echo    Network path      : !PATHLINE!
echo    CUDA route off    : %TENSOROFF%   (CUDA active: %CUDA%, CUDA layers: %CUDALAYERS%)
echo    ReShade in front  : %RESHADE%
echo    RenoDX add-on     : %RENO%
echo    first FG frame    : %INTERP%   (cadence lines after it: %CADENCE%)
echo    log looks frozen  : %LOGFROZE%
echo    PSO stream route  : provider streams=%SPROV%  refused=%SREF%  cache 0/0 seen=%CACHE00%
echo    stall             : !STALL!
echo    device hung       : %HUNG%
echo    clean exit        : %CLEAN%   (crash at exit: %EXITCRASH%)
if "%BUILDOK%"=="no" echo  WARNING: this build is older than #536. Update the mod and redo this run.
if "%HASSTREAM%"=="no" if "%HASPSO%"=="yes" echo  WARNING: pso_hook has no stream fields - not build 536 or newer.
if /i "%RUN%"=="runA_cuda_off" if "%TENSOROFF%"=="no" echo  WARNING: XEFG_TENSOR_CORES did not reach the game. Fully exit Steam and redo run A.
if /i "%RUN%"=="run0_baseline" if "%CUDA%"=="no" echo  WARNING: CUDA was not active in run 0. Restart Steam and redo.
if /i "%RUN%"=="runB_renodx_off" if "%CUDA%"=="no" echo  WARNING: CUDA was not active in run B. Press B again, restart Steam, redo.
if /i "%RUN%"=="runB_renodx_off" if not "%RENO%"=="OFF (renamed)" echo  WARNING: the RenoDX add-on was still on in run B.
if /i "%RUN%"=="runC_stream_route_off" if "%CUDA%"=="no" echo  WARNING: CUDA was not active in run C. Restart Steam and redo.
if /i "%RUN%"=="runC_stream_route_off" if "%RESHADE%"=="yes" if "%CACHE00%"=="no" echo  WARNING: the stream route still looked active - XEFG_PSO_STREAM_ROUTE=0 may not have reached the game. Restart Steam and redo run C.
if "%RESHADE%"=="no" echo  NOTE: ReShade was not in front of the device in this run - is its dxgi.dll still next to the game exe?
echo.
echo  After your runs: press R, then zip the "reshade_freeze_ab_logs" folder and send it.
pause
goto menu

:xefg_pick_log
rem v17r124a: when the game folder is read-only the mod logs under %LOCALAPPDATA%\dlssg-to-xefg (one folder per game)
set "LOG=%HERE%dlssg_to_xefg_intel_is_better.log"
if exist "%LOG%" exit /b 0
for /f "delims=" %%F in ('dir /b /s /o:d "%LOCALAPPDATA%\dlssg-to-xefg\dlssg_to_xefg_intel_is_better.log" 2^>nul') do set "LOG=%%F"
exit /b 0
