@echo off
setlocal EnableExtensions EnableDelayedExpansion
title XeMFG XMX - PSO stream route A/B (ReShade, build 528+)

rem Put this file next to dlssg_to_xefg_intel_is_better.dll
set "HERE=%~dp0"
set "LOG=%HERE%dlssg_to_xefg_intel_is_better.log"
call :xefg_pick_log
set "OUT=%HERE%pso_stream_logs"
if not exist "%OUT%" mkdir "%OUT%"

:menu
cls
echo ============================================================
echo  XeMFG XMX - PSO stream route A/B  (build 528+)
echo ============================================================
echo  Keep ReShade and your add-ons as you normally use them.
echo  Same save, same settings every run. Network path = DP4A Performance.
echo.
echo  Current test variables:
reg query HKCU\Environment 2>nul | findstr /i "XEFG_PSO_STREAM_ROUTE"
echo.
echo   1  Run 1: new stream route ON (default)              [required]
echo   2  Run 2: stream route OFF (XEFG_PSO_STREAM_ROUTE=0)  [required]
echo   3  Run 3: route ON, ReShade disabled (dxgi.dll.off)  [optional]
echo.
echo   S  Save the run you just played
echo   R  Reset (remove test variables)
echo   Q  Quit
echo.
echo  Press S after EVERY run.
echo.
set "choice="
set /p "choice=Choose: "
if /i "%choice%"=="1" call :set "" run1_route_on & goto done
if /i "%choice%"=="2" call :set "0" run2_route_off & goto done
if /i "%choice%"=="3" call :set "" run3_no_reshade & goto done3
if /i "%choice%"=="S" goto save
if /i "%choice%"=="R" call :set "" reset & goto resetdone
if /i "%choice%"=="Q" exit /b 0
goto menu

:set
rem %1 = XEFG_PSO_STREAM_ROUTE ("" = unset), %2 = run name ("reset" = remove everything)
reg delete HKCU\Environment /v XEFG_PSO_STREAM_ROUTE /f >nul 2>&1
if not "%~2"=="reset" if not "%~1"=="" reg add HKCU\Environment /v XEFG_PSO_STREAM_ROUTE /t REG_SZ /d "%~1" /f >nul
rem setx broadcasts the change so Explorer/Steam pick up every add and delete above
setx XEFG_TEST_REFRESH 1 >nul
reg delete HKCU\Environment /v XEFG_TEST_REFRESH /f >nul 2>&1
> "%OUT%\_current.txt" echo %~2
exit /b 0

:done
echo.
echo  Set. NOW:
echo   1. Make sure ReShade is ON (dxgi.dll in the game folder, not dxgi.dll.off).
echo   2. Fully close Steam / the launcher and start it again. Start the game.
echo   3. XeMFG XMX menu: Network path = DP4A Performance.
echo   4. Same save, play about 3 minutes. Note if anything looks wrong
echo      (flicker, black frames, broken generated frames, stutter).
echo   5. Exit to desktop, wait 10 s, come back here and press S.
echo.
pause
goto menu

:done3
echo.
echo  Set. NOW:
echo   1. In the game folder rename ReShade's dxgi.dll to dxgi.dll.off.
echo   2. Fully close Steam / the launcher and start it again. Start the game.
echo   3. Network path = DP4A Performance, same save, about 3 minutes.
echo   4. Exit, wait 10 s, press S here. Then rename dxgi.dll.off back to dxgi.dll.
echo.
pause
goto menu

:resetdone
echo.
echo  Reset done. Restart Steam before normal play. If you did run 3,
echo  rename dxgi.dll.off back to dxgi.dll.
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
set /p "LOOK=Did it look and play fine? (y/n): "

set /a N=0
if exist "%OUT%\results.txt" for /f %%L in ('type "%OUT%\results.txt" ^| find /c /v ""') do set /a N=%%L
set /a N+=1
set "NAME=%N%_%RUN%_ok-%LOOK%"
copy /y "%LOG%" "%OUT%\%NAME%.log" >nul

set "OPTI=not_found"
for %%P in ("%HERE%..\..\..\" "%HERE%..\..\..\..\") do (
  if "!OPTI!"=="not_found" if exist "%%~POptiScaler.log" (
    copy /y "%%~POptiScaler.log" "%OUT%\%NAME%_OptiScaler.log" >nul
    set "OPTI=copied"
  )
)

rem Build check: #528 was built on Dec 17 2026 after 13:00 UTC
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
if "%YEAR%"=="2026" if /i "%MON%"=="Dec" if %DAY% EQU 17 if %HH% GEQ 13 set "BUILDOK=yes"

set "RESHADE=no"
findstr /c:"cuda_route_device \"owner\":\"dxgi.dll\"" "%LOG%" >nul && set "RESHADE=yes"
set "PSOLINE=none"
for /f "tokens=1,* delims={" %%A in ('findstr /c:"] pso_hook {" "%LOG%"') do set "PSOLINE={%%B"
set "HASSTREAM=no"
> "%OUT%\_pso_line.txt" echo(!PSOLINE!
findstr /c:"stream_calls" "%OUT%\_pso_line.txt" >nul && set "HASSTREAM=yes"
set "PARTS=?"
for %%V in (0/3 1/3 2/3 3/3) do (
  findstr /c:"dp4a_performance " "%LOG%" | findstr /c:"\"parts\":\"%%V\"" >nul && set "PARTS=%%V"
)
set "PATHLINE=-"
for /f "tokens=*" %%A in ('findstr /c:"] Network path: " "%LOG%"') do set "PATHLINE=%%A"
set "PATHLINE=!PATHLINE:*Network path: =!"
set "FAILS=0"
set "EVLINE="
for /f "tokens=*" %%A in ('findstr /c:"eval_summary [D3D12/" "%LOG%"') do set "EVLINE=%%A"
if defined EVLINE (
  set "AFTER=!EVLINE:*fail=!"
  if not "!AFTER!"=="!EVLINE!" for /f "tokens=1 delims= =" %%F in ("!AFTER!") do set "FAILS=%%F"
)
set "HUNG=no"
findstr /c:"device removed detected by watchdog" "%LOG%" >nul && set "HUNG=yes"
set "CLEAN=no"
findstr /c:"Session end (clean exit)" "%LOG%" >nul && set "CLEAN=yes"

>> "%OUT%\results.txt" echo %NAME%  build=%MON% %DAY% %YEAR% %BT% ok=%BUILDOK% reshade=%RESHADE% path=!PATHLINE! parts=!PARTS! eval_fail=%FAILS% device_hung=%HUNG% clean_exit=%CLEAN% pso_hook=!PSOLINE! optiscaler_log=%OPTI%
echo.
echo  Saved %NAME%
echo    build        : %MON% %DAY% %YEAR% %BT%  (528 or newer: %BUILDOK%)
echo    ReShade seen : %RESHADE%
echo    network path : !PATHLINE!
echo    dp4a parts   : !PARTS!
echo    pso_hook     : !PSOLINE!
echo    eval fail=%FAILS%  device hung=%HUNG%  clean exit=%CLEAN%
if "%BUILDOK%"=="no" echo  WARNING: older than build 528. Update the mod and redo this run.
if "%HASSTREAM%"=="no" echo  WARNING: pso_hook has no stream fields. This is not build 528 or newer.
if /i not "%RUN%"=="run3_no_reshade" if "%RESHADE%"=="no" echo  WARNING: ReShade was not seen. Put dxgi.dll back and redo this run.
if /i "%RUN%"=="run3_no_reshade" if "%RESHADE%"=="yes" echo  WARNING: ReShade still loaded. Rename dxgi.dll to dxgi.dll.off and redo run 3.
if "%PARTS%"=="?" echo  WARNING: DP4A Performance never ran. Select it in the menu and redo.
if "%OPTI%"=="not_found" echo  NOTE: OptiScaler.log not found. Please attach it yourself.
echo.
echo  When you are done, press R, zip the "pso_stream_logs" folder and send it.
pause
goto menu

:xefg_pick_log
rem v17r124a: when the game folder is read-only the mod logs under %LOCALAPPDATA%\dlssg-to-xefg (one folder per game)
set "LOG=%HERE%dlssg_to_xefg_intel_is_better.log"
if exist "%LOG%" exit /b 0
for /f "delims=" %%F in ('dir /b /s /o:d "%LOCALAPPDATA%\dlssg-to-xefg\dlssg_to_xefg_intel_is_better.log" 2^>nul') do set "LOG=%%F"
exit /b 0
