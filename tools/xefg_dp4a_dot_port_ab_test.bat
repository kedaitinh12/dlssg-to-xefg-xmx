@echo off
setlocal EnableExtensions EnableDelayedExpansion
title XeMFG XMX - DP4A Performance dot product port A/B (build 512+)

rem Any GPU, DX12 game. Works with DLSS FG (DLSSG) and with OptiScaler FG Output = XeFG (host mode).
rem Put this file next to dlssg_to_xefg_intel_is_better.dll
set "HERE=%~dp0"
set "LOG=%HERE%dlssg_to_xefg_intel_is_better.log"
call :xefg_pick_log
set "OUT=%HERE%dot_port_ab_logs"
if not exist "%OUT%" mkdir "%OUT%"

:menu
cls
echo ============================================================
echo  XeMFG XMX - DP4A Performance: stock model 18 vs dot product port
echo ============================================================
echo  DX12 game, same spot, settings and camera path every run, FG 3x.
echo  Record each run with PresentMon (30 s) if you can.
echo.
echo  Current test variables:
reg query HKCU\Environment 2>nul | findstr /i "XEFG_GPU_PROFILER XEFG_DOT_PORT DLSSG_TO_XEFG_DOT XEFG_NETWORK_PORT_BACKEND XEFG_NETWORK_PATH"
echo.
echo   1  Run 1: Network path = DP4A Performance, default (auto)
echo   2  Run 2: Network path = DP4A Performance, dot port forced (XEFG_DOT_PORT=1)
echo   3  Run 3: frame generation OFF in the game (GPU-bound check)
echo.
echo   S  Save the run you just played
echo   R  Reset (remove all test variables)
echo   Q  Quit
echo.
echo  Do 1, 2, 3. Press S after EVERY run.
echo.
set "choice="
set /p "choice=Choose: "
if /i "%choice%"=="1" call :set run1_dp4a_auto & set "WANT=DP4A Performance, FG 3x" & goto done
if /i "%choice%"=="2" call :set run2_dp4a_dot & set "WANT=DP4A Performance, FG 3x" & goto done
if /i "%choice%"=="3" call :set run3_fg_off & set "WANT=any (frame generation OFF in the game menu)" & goto done
if /i "%choice%"=="S" goto save
if /i "%choice%"=="R" call :set reset & goto resetdone
if /i "%choice%"=="Q" exit /b 0
goto menu

:set
rem %1 = run name ("reset" = remove everything)
for %%V in (XEFG_GPU_PROFILER XEFG_DOT_PORT DLSSG_TO_XEFG_DOT XEFG_NETWORK_PORT_BACKEND XEFG_NETWORK_PATH) do (
  reg delete HKCU\Environment /v %%V /f >nul 2>&1
)
if not "%~1"=="reset" reg add HKCU\Environment /v XEFG_GPU_PROFILER /t REG_SZ /d 1 /f >nul
if "%~1"=="run2_dp4a_dot" reg add HKCU\Environment /v XEFG_DOT_PORT /t REG_SZ /d 1 /f >nul
rem setx broadcasts the change so Explorer/Steam pick up every add and delete above
setx XEFG_TEST_REFRESH 1 >nul
reg delete HKCU\Environment /v XEFG_TEST_REFRESH /f >nul 2>&1
> "%OUT%_current.txt" echo %~1
exit /b 0

:done
echo.
echo  Set. NOW:
echo   1. Fully close the game AND Steam / the launcher (tray icon -^> Exit).
echo   2. Start Steam again, start the game.
echo   3. Network path / FG: %WANT%.
echo   4. Restart the game once so the log starts clean, go to the test spot.
echo   5. Play the same camera path for about 30-60 s (PresentMon running).
echo   6. Close the game, come back here and press S.
echo  When all runs are saved, press R.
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
set /p "FPS=Base (game) FPS you saw (number): "

set /a N=0
if exist "%OUT%\results.txt" for /f %%L in ('type "%OUT%\results.txt" ^| find /c /v ""') do set /a N=%%L
set /a N+=1
set "NAME=%N%_%RUN%_%FPS%fps"
copy /y "%LOG%" "%OUT%\%NAME%.log" >nul

set "BUILD=unknown"
for /f "tokens=5-8" %%A in ('findstr /c:"Session: build" "%LOG%"') do set "BUILD=%%A %%B %%C %%D"
set "BUILD=%BUILD:,=%"
set "PROGID=-"
for /f "tokens=*" %%A in ('findstr /c:"programs_build " "%LOG%"') do set "PROGID=%%A"
set "PROGID=!PROGID:*programs_build =!"
set "VKGAME=no"
findstr /c:"Vulkan XeFG context" "%LOG%" >nul && set "VKGAME=yes"
set "MODE=dlssg"
findstr /c:"xefg_host_init " "%LOG%" >nul && set "MODE=host"
set "NETPATH=other"
findstr /c:"Network path: DP4A Performance, model 18" "%LOG%" >nul && set "NETPATH=dp4a_performance"
findstr /c:"\"reason\":\"user_dp4a_performance\"" "%LOG%" >nul && set "NETPATH=dp4a_performance"
set "HAGS=-"
for /f "tokens=*" %%A in ('findstr /c:"] hags {" "%LOG%"') do set "HAGS=%%A"
set "HAGS=!HAGS:*hags =!"
set "DOTLVL=-"
set "HASDOT=no"
for /f "tokens=*" %%A in ('findstr /c:"] dot_port \"level\"" "%LOG%"') do set "DOTLVL=%%A"
findstr /c:"] dot_port \"level\"" "%LOG%" >nul && set "HASDOT=yes"
set "DOTLVL=!DOTLVL:*dot_port =!"
set "NETPORT=-"
for /f "tokens=*" %%A in ('findstr /c:"] network_port " "%LOG%"') do set "NETPORT=%%A"
set "NETPORT=!NETPORT:*network_port =!"
set "PARTS=0"
findstr /c:"dp4a_port_active" "%LOG%" | findstr /c:"\"part\":\"coarse\"" >nul && set /a PARTS+=1
findstr /c:"dp4a_port_active" "%LOG%" | findstr /c:"\"part\":\"refine\"" >nul && set /a PARTS+=1
findstr /c:"dp4a_port_active" "%LOG%" | findstr /c:"\"part\":\"unet\"" >nul && set /a PARTS+=1
set "PORTERR=0"
for /f %%C in ('findstr /c:"dp4a_port_error" "%LOG%" ^| find /c /v ""') do set "PORTERR=%%C"
set "DP4ASTATE=ok"
findstr /c:"dp4a_performance \"state\":\"fell_back\"" "%LOG%" >nul && set "DP4ASTATE=FELL_BACK"
findstr /c:"dp4a_performance \"state\":\"latched_off\"" "%LOG%" >nul && set "DP4ASTATE=LATCHED_OFF"
set "GPUT=0"
for /f %%C in ('findstr /c:"GPU time (60-frame avg)" "%LOG%" ^| find /c /v ""') do set "GPUT=%%C"
set "LASTGT=-"
for /f "tokens=7" %%T in ('findstr /c:"GPU time (60-frame avg)" "%LOG%"') do set "LASTGT=%%T"

>> "%OUT%\results.txt" echo %NAME%  build=%BUILD% mode=%MODE% path=%NETPATH% parts=%PARTS%/3 port_errors=%PORTERR% dp4a_state=%DP4ASTATE% gpu_time_lines=%GPUT% last_gpu_ms=%LASTGT%
>> "%OUT%\results.txt" echo     dot_port !DOTLVL!
>> "%OUT%\results.txt" echo     network_port !NETPORT!
>> "%OUT%\results.txt" echo     hags !HAGS!
echo.
echo  Saved %NAME%
echo    build            : %BUILD%  (programs_build !PROGID!)
echo    mode             : %MODE%   (dlssg = DLSS FG, host = OptiScaler FG Output XeFG)
echo    Network path     : %NETPATH%
echo    dot_port         : !DOTLVL!
echo    network_port     : !NETPORT!
echo    port parts active: %PARTS%/3   (errors: %PORTERR%)
echo    DP4A Perf state  : %DP4ASTATE%
echo    HAGS             : !HAGS!
echo    GPU time lines   : %GPUT%  (last: %LASTGT% ms per real frame)
if "%VKGAME%"=="yes" echo  WARNING: this is a Vulkan game. DP4A Performance and this test are DX12-only.
if "%VKGAME%"=="yes" goto saved_tail
if /i "%RUN%"=="run3_fg_off" goto saved_tail
if not "%NETPATH%"=="dp4a_performance" echo  WARNING: Network path was not DP4A Performance. Set it in the OptiScaler menu and redo this run.
if "%HASDOT%"=="no" echo  WARNING: no dot_port line. Use build 512 or newer.
findstr /c:"dot_port \"level\":\"none\"" "%LOG%" >nul && echo  NOTE: dot_port level is none - this GPU cannot run the port. Run 2 is not needed; send the folder.
if /i "%RUN%"=="run2_dp4a_dot" if not "%PARTS%"=="3" echo  WARNING: the dot port is not active on all 3 parts (%PARTS%/3). Send the log anyway.
if "%DP4ASTATE%"=="FELL_BACK" echo  WARNING: DP4A Performance fell back to Fallback during the run. Send the log.
if "%DP4ASTATE%"=="LATCHED_OFF" echo  WARNING: DP4A Performance was off because an earlier session crashed. Send the log, then press R.
if "%GPUT%"=="0" echo  WARNING: no GPU time lines - Steam was probably not restarted. Redo this run.
:saved_tail
echo.
echo  When all runs are saved, press R, then zip the "dot_port_ab_logs" folder
echo  together with the PresentMon CSVs and send it.
pause
goto menu

:xefg_pick_log
rem v17r124a: when the game folder is read-only the mod logs under %LOCALAPPDATA%\dlssg-to-xefg (one folder per game)
set "LOG=%HERE%dlssg_to_xefg_intel_is_better.log"
if exist "%LOG%" exit /b 0
for /f "delims=" %%F in ('dir /b /s /o:d "%LOCALAPPDATA%\dlssg-to-xefg\dlssg_to_xefg_intel_is_better.log" 2^>nul') do set "LOG=%%F"
exit /b 0
