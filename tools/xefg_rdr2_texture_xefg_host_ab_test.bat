@echo off
setlocal EnableExtensions EnableDelayedExpansion
title XeMFG XMX - texture loading A/B on XeFG output (build 467+)

rem Put this file next to dlssg_to_xefg_intel_is_better.dll
set "HERE=%~dp0"
set "LOG=%HERE%dlssg_to_xefg_intel_is_better.log"
call :xefg_pick_log
set "OUT=%HERE%texture_ab_logs"
if not exist "%OUT%" mkdir "%OUT%"

:menu
cls
echo ============================================================
echo  XeMFG XMX - texture loading A/B (OptiScaler FG Output = XeFG)
echo ============================================================
echo  Same spot and settings every run: FG 2x, DLSS-NR off,
echo  OptiScaler menu FG Output = XeFG, XeFGPath = auto.
echo.
echo  Current test variables:
reg query HKCU\Environment 2>nul | findstr /i "XEFG_TENSOR_CORES XEFG_HOST"
echo.
echo   1  Run 1: mod on XeFG output (default)
echo   2  Run 2: same, tensor cores off (XEFG_TENSOR_CORES=0)
echo   3  Run 3: mod host off, Intel XeFG only (XEFG_HOST=0)
echo.
echo   S  Save the run you just played
echo   R  Reset (remove all test variables)
echo   Q  Quit
echo.
echo  Do 1 first. Do 2 only if textures were still slow in 1,
echo  and 3 only if they were still slow in 2. Press S after EVERY run.
echo.
set "choice="
set /p "choice=Choose: "
if /i "%choice%"=="1" call :set "" "" run1_xefg_host & goto done
if /i "%choice%"=="2" call :set "0" "" run2_tensor_off & goto done
if /i "%choice%"=="3" call :set "" "0" run3_host_off & goto done
if /i "%choice%"=="S" goto save
if /i "%choice%"=="R" call :set "" "" reset & goto resetdone
if /i "%choice%"=="Q" exit /b 0
goto menu

:set
rem %1 = XEFG_TENSOR_CORES, %2 = XEFG_HOST ("" = unset), %3 = run name ("reset" = remove everything)
for %%V in (XEFG_TENSOR_CORES XEFG_HOST) do (
  reg delete HKCU\Environment /v %%V /f >nul 2>&1
)
if not "%~3"=="reset" (
  if not "%~1"=="" reg add HKCU\Environment /v XEFG_TENSOR_CORES /t REG_SZ /d "%~1" /f >nul
  if not "%~2"=="" reg add HKCU\Environment /v XEFG_HOST /t REG_SZ /d "%~2" /f >nul
)
rem setx broadcasts the change so Explorer/Steam pick up every add and delete above
setx XEFG_TEST_REFRESH 1 >nul
reg delete HKCU\Environment /v XEFG_TEST_REFRESH /f >nul 2>&1
> "%OUT%_current.txt" echo %~3
exit /b 0

:done
echo.
echo  Set. NOW:
echo   1. Fully close the game AND Steam / the launcher (tray icon -^> Exit).
echo   2. Start Steam again, start the game. Check FG Output = XeFG, FG 2x, DLSS-NR off.
echo   3. Load your save, go to the same test spot and play about 60 s the same way
echo      as before (ride / walk the same route). Watch how fast textures sharpen.
echo   4. Close the game, come back here and press S.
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
if exist "%OUT%_current.txt" set /p RUN=<"%OUT%_current.txt"
set "FPS="
set /p "FPS=FPS you saw (number): "
set "RESULT="
set /p "RESULT=Textures  O = OK (loaded normally)  or  S = slow / blurry ? "
set "TAG=unknown"
if /i "%RESULT%"=="O" set "TAG=textures_ok"
if /i "%RESULT%"=="S" set "TAG=textures_slow"

set /a N=0
if exist "%OUT%\results.txt" for /f %%L in ('type "%OUT%\results.txt" ^| find /c /v ""') do set /a N=%%L
set /a N+=1
set "NAME=%N%_%RUN%_%FPS%fps_%TAG%"
copy /y "%LOG%" "%OUT%\%NAME%.log" >nul

set "OPTI=not_found"
for %%P in ("%HERE%..\..\..\OptiScaler.log" "%HERE%..\..\..\..\OptiScaler.log") do (
  if "!OPTI!"=="not_found" if exist "%%~P" (
    copy /y "%%~P" "%OUT%\%NAME%_OptiScaler.log" >nul
    set "OPTI=copied"
  )
)

set "BUILD=unknown"
for /f "tokens=5-8" %%A in ('findstr /c:"Session: build" "%LOG%"') do set "BUILD=%%A %%B %%C %%D"
set "BUILD=%BUILD:,=%"
set "NEWBUILD=no"
findstr /c:"xefg_host \"attach\"" "%LOG%" >nul && set "NEWBUILD=yes"
set "ATTACH=none"
findstr /c:"xefg_host \"attach\":\"auto_detour\"" "%LOG%" >nul && set "ATTACH=auto_detour"
findstr /c:"xefg_host \"attach\":\"skipped\",\"reason\":\"env_disabled\"" "%LOG%" >nul && set "ATTACH=off_by_env"
findstr /c:"xefg_host \"attach\":\"proxy\"" "%LOG%" >nul && set "ATTACH=proxy"
set "HOSTINIT=no"
findstr /c:"xefg_host_init" "%LOG%" >nul && set "HOSTINIT=yes"
set "TENSOR=?"
findstr /c:"Host CUDA tensor-core route ready" "%LOG%" >nul && set "TENSOR=on"
findstr /c:"Host tensor-core route disabled by XEFG_TENSOR_CORES" "%LOG%" >nul && set "TENSOR=off"
set "DLSSG=no"
findstr /c:"Creating XeFG context:" "%LOG%" >nul && set "DLSSG=YES"

>> "%OUT%\results.txt" echo %NAME%  build=%BUILD% build467=%NEWBUILD% attach=%ATTACH% host_init=%HOSTINIT% tensor=%TENSOR% dlssg_path=%DLSSG% optiscaler_log=%OPTI%
echo.
echo  Saved %NAME%
echo    build            : %BUILD%  (467 or newer: %NEWBUILD%)
echo    XeFG host attach : %ATTACH%
echo    host in use      : %HOSTINIT%
echo    tensor cores     : %TENSOR%
echo    OptiScaler.log   : %OPTI%
if "%NEWBUILD%"=="no" echo  WARNING: this build is older than 467 (v17r75). Install a newer one and redo this run.
if "%DLSSG%"=="YES" echo  WARNING: the game used FG Output = DLSSG. Set FG Output = XeFG in the OptiScaler menu and redo.
if "%OPTI%"=="not_found" echo  NOTE: OptiScaler.log was not found next to OptiScaler. Please attach it yourself.
if /i "%RUN%"=="run1_xefg_host" if not "%ATTACH%"=="auto_detour" echo  WARNING: the mod did not attach to XeFG output. Send the log anyway.
if /i "%RUN%"=="run1_xefg_host" if "%HOSTINIT%"=="no" echo  WARNING: XeFG output did not run through the mod. Check FG Output = XeFG and redo.
if /i "%RUN%"=="run2_tensor_off" if not "%TENSOR%"=="off" echo  WARNING: XEFG_TENSOR_CORES=0 did not reach the game. Restart Steam and redo run 2.
if /i "%RUN%"=="run3_host_off" if "%HOSTINIT%"=="yes" echo  WARNING: the mod host still ran, so XEFG_HOST=0 did not reach the game. Restart Steam and redo run 3.
echo.
echo  When you are done, press R, then zip the "texture_ab_logs" folder and send it.
pause
goto menu

:xefg_pick_log
rem v17r124a: when the game folder is read-only the mod logs under %LOCALAPPDATA%\dlssg-to-xefg (one folder per game)
set "LOG=%HERE%dlssg_to_xefg_intel_is_better.log"
if exist "%LOG%" exit /b 0
for /f "delims=" %%F in ('dir /b /s /o:d "%LOCALAPPDATA%\dlssg-to-xefg\dlssg_to_xefg_intel_is_better.log" 2^>nul') do set "LOG=%%F"
exit /b 0
