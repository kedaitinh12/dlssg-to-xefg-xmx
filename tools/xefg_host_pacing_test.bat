@echo off
setlocal EnableExtensions EnableDelayedExpansion
title XeMFG XMX - XeFG host pacing test (build 467+, auto attach)

rem Put this file next to dlssg_to_xefg_intel_is_better.dll
set "HERE=%~dp0"
set "LOG=%HERE%dlssg_to_xefg_intel_is_better.log"
call :xefg_pick_log
set "OUT=%HERE%host_pacing_test_logs"
set "CFG=%OUT%_config.txt"
set "EXECFG=%OUT%_exe.txt"
set "PM="
for %%F in ("%HERE%PresentMon*.exe") do set "PM=%%~fF"

if not exist "%OUT%" mkdir "%OUT%"
set "GAMEDIR="
if exist "%CFG%" set /p GAMEDIR=<"%CFG%"
set "GAMEEXE="
if exist "%EXECFG%" set /p GAMEEXE=<"%EXECFG%"

:menu
cls
echo ============================================================
echo  XeMFG XMX - XeFG host pacing test
echo ============================================================
echo  OptiScaler: FGOutput=XeFG, [Libraries] XeFGPath=auto (the mod attaches by itself).
echo  Dynamic MFG OFF. Same spot, same settings for every run.
echo.
echo  Game folder (where the game .exe is):
if defined GAMEDIR (echo    %GAMEDIR%) else (echo    not set - press G first)
echo  Game exe for PresentMon:
if defined GAMEEXE (echo    %GAMEEXE%) else (echo    not set - press E)
if defined PM (echo  PresentMon: %PM%) else (echo  PresentMon: NOT FOUND - put PresentMon-2.x-x64.exe next to this file)
echo.
echo  Current test variables:
reg query HKCU\Environment /v XEFG_PACING_MODE 2>nul | findstr /i XEFG_PACING_MODE
reg query HKCU\Environment /v XEFG_FLIP_METERING 2>nul | findstr /i XEFG_FLIP_METERING
reg query HKCU\Environment /v XEFG_HOST 2>nul | findstr /i XEFG_HOST
echo.
echo   G  Set the game folder (once)
echo   E  Set the game exe name for PresentMon (once)
echo   1  A = XeFG native pacing      (XEFG_PACING_MODE=xefg)
echo   2  B = Host present wait       (XEFG_PACING_MODE=hostwait)
echo   3  C = Host wait, NV flip metering off  (NVIDIA only)
echo   4  D = Reference: your usual nvngx route (CUDA on RTX).
echo          Set FGOutput back to DLSSG (your usual) in OptiScaler.ini first.
echo.
echo   P  Capture 30 s with PresentMon (game running, Alt-Tab here)
echo   S  Save the run you just played
echo   R  Reset (remove all test variables)
echo   Q  Quit
echo.
echo  Order at 3x: 1, 2, 2, 1.  Then the same at 4x: 1, 2, 2, 1.
echo  NVIDIA: add 3 once at 3x and once at 4x at the end.
echo  Last: 4 once at 3x and once at 4x (ini back to your usual FGOutput).
echo  Press S after EVERY run.
echo.
set "choice="
set /p "choice=Choose: "
if /i "%choice%"=="G" goto setgame
if /i "%choice%"=="E" goto setexe
if /i "%choice%"=="P" goto capture
if /i "%choice%"=="1" call :set xefg "" A_native & goto done
if /i "%choice%"=="2" call :set hostwait "" B_hostwait & goto done
if /i "%choice%"=="3" call :set hostwait off C_hostwait_nometer & goto done
if /i "%choice%"=="4" call :set "" "" D_nvngx_reference & goto done
if /i "%choice%"=="S" goto save
if /i "%choice%"=="R" call :set "" "" reset & goto done
if /i "%choice%"=="Q" exit /b 0
goto menu

:setgame
set "GAMEDIR="
set /p "GAMEDIR=Paste the full game folder path (where the game .exe is): "
if not defined GAMEDIR goto menu
set "GAMEDIR=%GAMEDIR:"=%"
if not exist "%GAMEDIR%\" (
  echo  Folder not found: "%GAMEDIR%"
  set "GAMEDIR="
  pause
  goto menu
)
> "%CFG%" echo %GAMEDIR%
goto menu

:setexe
set "GAMEEXE="
echo  Example: open Task Manager - Details, find the game, copy its name.
set /p "GAMEEXE=Game exe name (for example Game-Win64-Shipping.exe): "
if not defined GAMEEXE goto menu
> "%EXECFG%" echo %GAMEEXE%
goto menu

:capture
if not defined PM (
  echo  PresentMon not found next to this file.
  pause
  goto menu
)
if not defined GAMEEXE (
  echo  Press E first and enter the game exe name.
  pause
  goto menu
)
del /q "%OUT%\_pm_current.csv" >nul 2>&1
echo  Capturing 30 s. Switch back to the game NOW and pan the camera slowly.
"%PM%" --process_name "%GAMEEXE%" --output_file "%OUT%\_pm_current.csv" --timed 30 --terminate_after_timed --stop_existing_session >nul 2>&1
if exist "%OUT%\_pm_current.csv" (echo  Capture done.) else (echo  Capture failed. Run this .bat as administrator, or check the exe name.)
pause
goto menu

:set
reg delete HKCU\Environment /v XEFG_PACING_MODE /f >nul 2>&1
reg delete HKCU\Environment /v XEFG_FLIP_METERING /f >nul 2>&1
reg delete HKCU\Environment /v XEFG_HOST_PACING_CSV /f >nul 2>&1
rem A leftover XEFG_HOST=0 from another test would switch the host off
reg delete HKCU\Environment /v XEFG_HOST /f >nul 2>&1
if not "%~1"=="" (
  setx XEFG_PACING_MODE %~1 >nul
  setx XEFG_HOST_PACING_CSV 1 >nul
)
if not "%~2"=="" setx XEFG_FLIP_METERING %~2 >nul
rem setx broadcasts the change so Explorer/Steam pick it up (also after a delete)
setx XEFG_TEST_REFRESH 1 >nul
reg delete HKCU\Environment /v XEFG_TEST_REFRESH /f >nul 2>&1
> "%OUT%_current.txt" echo %~3
exit /b 0

:done
echo.
echo  Set. NOW:
echo   1. Fully close the game AND Steam / the launcher (tray icon -^> Exit).
echo   2. Start Steam again, start the game, set FG in the OptiScaler
echo      overlay (3x or 4x), Dynamic MFG off.
echo   3. Go to the same spot. Alt-Tab here, press P, go back to the
echo      game within 2 s and pan the camera slowly left-right until the
echo      30 s capture ends. Note the average FPS.
echo   4. Close the game, come back here and press S.
echo  When all runs are done, press R.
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
if exist "%OUT%_current.txt" set /p RUN=<"%OUT%_current.txt"
set "FG="
set /p "FG=FG multiplier you used (3 or 4): "
set "FPS="
set /p "FPS=Average FPS you saw (number): "
set "FEEL="
set /p "FEEL=Motion  S = smooth  or  J = judder/stutter ? "
set "TAG=unknown"
if /i "%FEEL%"=="S" set "TAG=smooth"
if /i "%FEEL%"=="J" set "TAG=judder"

rem Number runs so repeated runs (2, 2 / 1, 1) never overwrite each other
set /a N=0
if exist "%OUT%\results.txt" for /f %%L in ('type "%OUT%\results.txt" ^| find /c /v ""') do set /a N=%%L
set /a N+=1
set "NUM=0%N%"
set "NUM=%NUM:~-2%"
set "NAME=%NUM%_%RUN%_%FG%x_%FPS%fps_%TAG%"

copy /y "%LOG%" "%OUT%\%NAME%.log" >nul
set "CSVFOUND=no"
for %%D in ("%GAMEDIR%" "%HERE%.") do (
  if exist "%%~D\dlssg-to-xefg_host_pacing.csv" if "!CSVFOUND!"=="no" (
    copy /y "%%~D\dlssg-to-xefg_host_pacing.csv" "%OUT%\%NAME%.csv" >nul
    del /q "%%~D\dlssg-to-xefg_host_pacing.csv" >nul 2>&1
    set "CSVFOUND=yes"
  )
)
set "OPTIFOUND=no"
for %%D in ("%GAMEDIR%" "%HERE%..\..\.." "%HERE%..\..\..\.." "%HERE%.") do (
  if exist "%%~D\OptiScaler.log" if "!OPTIFOUND!"=="no" (
    copy /y "%%~D\OptiScaler.log" "%OUT%\%NAME%_OptiScaler.log" >nul
    set "OPTIFOUND=yes"
  )
)
set "PMFOUND=no"
if exist "%OUT%\_pm_current.csv" (
  move /y "%OUT%\_pm_current.csv" "%OUT%\%NAME%_presentmon.csv" >nul
  set "PMFOUND=yes"
)
set "NEWBUILD=no"
findstr /c:"xefg_host \"attach\"" "%LOG%" >nul && set "NEWBUILD=yes"
set "MISMATCH=no"
findstr /c:"programs_build_mismatch" "%LOG%" >nul && set "MISMATCH=YES"
set "ATTACH=none"
findstr /c:"xefg_host \"attach\":\"auto_detour\"" "%LOG%" >nul && set "ATTACH=auto_detour"
findstr /c:"xefg_host \"attach\":\"proxy\"" "%LOG%" >nul && set "ATTACH=proxy"
findstr /c:"xefg_host \"attach\":\"skipped\"" "%LOG%" >nul && set "ATTACH=skipped"
set "HOSTINIT=no"
findstr /c:"xefg_host_init" "%LOG%" >nul && set "HOSTINIT=yes"
set "PACE=-"
findstr /c:"host_pacing \"state\"" "%LOG%" >nul && set "PACE=logged"
findstr /c:"host_pacing \"state\":\"unsupported_build\"" "%LOG%" >nul && set "PACE=UNSUPPORTED"
set "DLSSG=no"
findstr /c:"Creating XeFG context:" "%LOG%" >nul && set "DLSSG=yes"
>> "%OUT%\results.txt" echo %NAME%  csv=%CSVFOUND%  presentmon=%PMFOUND%  optiscaler_log=%OPTIFOUND%  build467=%NEWBUILD%  attach=%ATTACH%  host_init=%HOSTINIT%  host_pacing=%PACE%  dlssg_path=%DLSSG%
echo.
echo  Saved %NAME%  (pacing csv: %CSVFOUND%, PresentMon: %PMFOUND%, OptiScaler.log: %OPTIFOUND%)
echo    467 or newer: %NEWBUILD%   XeFG host: %ATTACH% (in use: %HOSTINIT%)   host pacing: %PACE%
if "%NEWBUILD%"=="no" echo  WARNING: this build is older than 467. Install the whole new package and redo this run.
if "%MISMATCH%"=="YES" echo  WARNING: DLL and xefg_mfg_programs are from different builds. Copy the WHOLE package and redo.
if /i not "%RUN%"=="D_nvngx_reference" if "%HOSTINIT%"=="no" echo  WARNING: XeFG output did not run through the mod. Check FGOutput=XeFG, XeFGPath=auto, and redo.
if /i not "%RUN%"=="D_nvngx_reference" if "%DLSSG%"=="yes" echo  WARNING: this run used FG Output DLSSG. Set FGOutput=XeFG and redo.
if /i "%RUN%"=="D_nvngx_reference" if "%DLSSG%"=="no" echo  WARNING: run 4 needs your usual FG Output (DLSSG) in OptiScaler.ini. Fix it and redo.
if "%PACE%"=="UNSUPPORTED" echo  NOTE: host pacing does not support this libxess_fg.dll build. Send the log anyway.
if "%CSVFOUND%"=="no" if /i not "%RUN%"=="A_native" if /i not "%RUN%"=="D_nvngx_reference" echo  No pacing csv found. Check the game folder (G) and the log for host_pacing.
if "%PMFOUND%"=="no" echo  No PresentMon capture for this run. Redo it with P before S if you can.
if "%OPTIFOUND%"=="no" echo  OptiScaler.log not found. Copy it into host_pacing_test_logs by hand.
echo  Send the whole "host_pacing_test_logs" folder (zip) when done.
pause
goto menu

:xefg_pick_log
rem v17r124a: when the game folder is read-only the mod logs under %LOCALAPPDATA%\dlssg-to-xefg (one folder per game)
set "LOG=%HERE%dlssg_to_xefg_intel_is_better.log"
if exist "%LOG%" exit /b 0
for /f "delims=" %%F in ('dir /b /s /o:d "%LOCALAPPDATA%\dlssg-to-xefg\dlssg_to_xefg_intel_is_better.log" 2^>nul') do set "LOG=%%F"
exit /b 0
