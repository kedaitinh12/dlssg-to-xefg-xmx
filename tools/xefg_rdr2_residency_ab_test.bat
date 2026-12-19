@echo off
setlocal EnableExtensions EnableDelayedExpansion
title XeMFG XMX - RDR2 texture streaming / residency A/B (build 521+)

rem Put this file next to dlssg_to_xefg_intel_is_better.dll
set "HERE=%~dp0"
set "LOG=%HERE%dlssg_to_xefg_intel_is_better.log"
call :xefg_pick_log
set "OUT=%HERE%rdr2_residency_logs"
if not exist "%OUT%" mkdir "%OUT%"

:menu
cls
echo ============================================================
echo  XeMFG XMX - RDR2 slow texture loading A/B  (build 521+)
echo ============================================================
echo  Same save, same spot, same settings every run.
echo  OptiScaler: FG Output = XeFG (runs 1-4), FG 2x, DX12.
echo  REBOOT THE PC before every run (cold VRAM and file cache).
echo.
echo  Current test variables:
reg query HKCU\Environment 2>nul | findstr /i "XEFG_RESIDENCY_PRIORITY XEFG_HOST"
echo.
echo   1  Run 1: mod on XeFG output, default (keep)       [required]
echo   2  Run 2: XEFG_RESIDENCY_PRIORITY=normal            [required]
echo   3  Run 3: XEFG_RESIDENCY_PRIORITY=skip              [optional]
echo   4  Run 4: Intel XeFG only, mod host off (XEFG_HOST=0) [optional]
echo   5  Run 5: F5Low (FG Output = F5Low in OptiScaler)   [optional]
echo.
echo   S  Save the run you just played
echo   R  Reset (remove all test variables)
echo   Q  Quit
echo.
echo  Order: 1, 2, then 3/4/5 if you have time. Press S after EVERY run.
echo.
set "choice="
set /p "choice=Choose: "
if /i "%choice%"=="1" call :set "" "" run1_keep & goto done
if /i "%choice%"=="2" call :set "normal" "" run2_normal & goto done
if /i "%choice%"=="3" call :set "skip" "" run3_skip & goto done
if /i "%choice%"=="4" call :set "" "0" run4_intel_only & goto done
if /i "%choice%"=="5" call :set "" "" run5_f5low & goto donef5
if /i "%choice%"=="S" goto save
if /i "%choice%"=="R" call :set "" "" reset & goto resetdone
if /i "%choice%"=="Q" exit /b 0
goto menu

:set
rem %1 = XEFG_RESIDENCY_PRIORITY, %2 = XEFG_HOST ("" = unset), %3 = run name ("reset" = remove everything)
for %%V in (XEFG_RESIDENCY_PRIORITY XEFG_HOST) do (
  reg delete HKCU\Environment /v %%V /f >nul 2>&1
)
if not "%~3"=="reset" (
  if not "%~1"=="" reg add HKCU\Environment /v XEFG_RESIDENCY_PRIORITY /t REG_SZ /d "%~1" /f >nul
  if not "%~2"=="" reg add HKCU\Environment /v XEFG_HOST /t REG_SZ /d "%~2" /f >nul
)
rem setx broadcasts the change so Explorer/Steam pick up every add and delete above
setx XEFG_TEST_REFRESH 1 >nul
reg delete HKCU\Environment /v XEFG_TEST_REFRESH /f >nul 2>&1
> "%OUT%\_current.txt" echo %~3
exit /b 0

:done
echo.
echo  Set. NOW:
echo   1. Reboot the PC.
echo   2. Start the game. In the OptiScaler menu check FG Output = XeFG, FG 2x.
echo   3. Load the same save, go to the same test spot, play about 2 minutes
echo      the same way (same route). Count roughly how many seconds the
echo      textures stay blurry.
echo   4. Close the game normally (Exit to desktop), wait 10 s,
echo      come back here and press S.
echo.
pause
goto menu

:donef5
echo.
echo  Set. NOW:
echo   1. Reboot the PC.
echo   2. Start the game. In the OptiScaler menu set FG Output = F5Low, FG 2x,
echo      Save, restart the game once so F5Low is active.
echo   3. Same save, same spot, about 2 minutes, same route.
echo   4. Close the game normally, wait 10 s, come back here and press S.
echo   5. Afterwards set FG Output back to XeFG.
echo.
pause
goto menu

:resetdone
echo.
echo  Reset done. Reboot (or restart Steam) before normal play.
pause
goto menu

:save
call :xefg_pick_log
set "RUN=unnamed"
if exist "%OUT%\_current.txt" set /p RUN=<"%OUT%\_current.txt"
set "RESULT="
set /p "RESULT=Textures  O = OK   S = slow / blurry ? "
set "TAG=unknown"
if /i "%RESULT%"=="O" set "TAG=textures_ok"
if /i "%RESULT%"=="S" set "TAG=textures_slow"
set "SECS="
set /p "SECS=Seconds until textures were sharp (0 if instant): "
set "FPS="
set /p "FPS=FPS you saw (number): "

set /a N=0
if exist "%OUT%\results.txt" for /f %%L in ('type "%OUT%\results.txt" ^| find /c /v ""') do set /a N=%%L
set /a N+=1
set "NAME=%N%_%RUN%_%TAG%_%SECS%s_%FPS%fps"

set "MODLOG=not_found"
if exist "%LOG%" (
  copy /y "%LOG%" "%OUT%\%NAME%.log" >nul
  set "MODLOG=copied"
)
set "OPTI=not_found"
set "F5=not_found"
for %%P in ("%HERE%" "%HERE%..\" "%HERE%..\..\" "%HERE%..\..\..\" "%HERE%..\..\..\..\") do (
  if "!OPTI!"=="not_found" if exist "%%~POptiScaler.log" (
    copy /y "%%~POptiScaler.log" "%OUT%\%NAME%_OptiScaler.log" >nul
    set "OPTI=copied"
  )
  if "!F5!"=="not_found" if exist "%%~Pplugins\f5low.log" (
    copy /y "%%~Pplugins\f5low.log" "%OUT%\%NAME%_f5low.log" >nul
    set "F5=copied"
  )
  if "!F5!"=="not_found" if exist "%%~Pf5low.log" (
    copy /y "%%~Pf5low.log" "%OUT%\%NAME%_f5low.log" >nul
    set "F5=copied"
  )
)

set "BUILD=unknown"
set "NEWBUILD=no"
set "HOSTINIT=no"
set "RES=none"
set "STALL=none"
set "EXIT=no"
if exist "%LOG%" (
  for /f "tokens=5-8" %%A in ('findstr /c:"Session: build" "%LOG%"') do set "BUILD=%%A %%B %%C %%D"
  set "BUILD=!BUILD:,=!"
  findstr /c:"residency_priority {" "%LOG%" >nul && set "NEWBUILD=yes"
  findstr /c:"xefg_host_init" "%LOG%" >nul && set "HOSTINIT=yes"
  for /f "tokens=1,* delims={" %%A in ('findstr /c:"residency_priority {" "%LOG%"') do set "RES={%%B"
  for /f "tokens=1,* delims={" %%A in ('findstr /c:"] stall {" "%LOG%"') do set "STALL={%%B"
  findstr /c:"Session end (clean exit)" "%LOG%" >nul && set "EXIT=yes"
)
set "MODE=?"
echo %RES% | findstr /c:"\"mode\":\"keep\"" >nul && set "MODE=keep"
echo %RES% | findstr /c:"\"mode\":\"normal\"" >nul && set "MODE=normal"
echo %RES% | findstr /c:"\"mode\":\"skip\"" >nul && set "MODE=skip"

>> "%OUT%\results.txt" echo %NAME%  build=!BUILD! build521=%NEWBUILD% host_init=%HOSTINIT% mode=%MODE% residency=!RES! stall=!STALL! clean_exit=%EXIT% mod_log=%MODLOG% optiscaler_log=%OPTI% f5low_log=%F5%
echo.
echo  Saved %NAME%
echo    build              : !BUILD!  (521 or newer: %NEWBUILD%)
echo    XeFG through mod   : %HOSTINIT%
echo    residency mode     : %MODE%
echo    residency_priority : !RES!
echo    stall              : !STALL!
echo    clean exit         : %EXIT%
echo    OptiScaler.log     : %OPTI%    f5low.log: %F5%
if /i not "%RUN%"=="run5_f5low" if /i not "%RUN%"=="run4_intel_only" if "%NEWBUILD%"=="no" echo  WARNING: no residency_priority line. Install build 521 or newer and redo this run.
if /i "%RUN%"=="run1_keep" if not "%MODE%"=="keep" echo  WARNING: expected mode keep. Press R, reboot and redo run 1.
if /i "%RUN%"=="run2_normal" if not "%MODE%"=="normal" echo  WARNING: XEFG_RESIDENCY_PRIORITY=normal did not reach the game. Reboot and redo run 2.
if /i "%RUN%"=="run3_skip" if not "%MODE%"=="skip" echo  WARNING: XEFG_RESIDENCY_PRIORITY=skip did not reach the game. Reboot and redo run 3.
for %%R in (run1_keep run2_normal run3_skip) do if /i "%RUN%"=="%%R" if "%HOSTINIT%"=="no" echo  WARNING: XeFG output did not run through the mod. Check FG Output = XeFG and redo.
if /i "%RUN%"=="run4_intel_only" if "%HOSTINIT%"=="yes" echo  WARNING: the mod host still ran, XEFG_HOST=0 did not reach the game. Reboot and redo run 4.
if "%OPTI%"=="not_found" echo  NOTE: OptiScaler.log not found. Please attach it yourself.
if /i "%RUN%"=="run5_f5low" if "%F5%"=="not_found" echo  NOTE: f5low.log not found. Please attach it yourself.
echo.
echo  When you are done, press R, then zip the "rdr2_residency_logs" folder and send it.
pause
goto menu

:xefg_pick_log
rem v17r124a: when the game folder is read-only the mod logs under %LOCALAPPDATA%\dlssg-to-xefg (one folder per game)
set "LOG=%HERE%dlssg_to_xefg_intel_is_better.log"
if exist "%LOG%" exit /b 0
for /f "delims=" %%F in ('dir /b /s /o:d "%LOCALAPPDATA%\dlssg-to-xefg\dlssg_to_xefg_intel_is_better.log" 2^>nul') do set "LOG=%%F"
exit /b 0
