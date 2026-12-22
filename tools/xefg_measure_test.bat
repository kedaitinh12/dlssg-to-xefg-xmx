@echo off
setlocal EnableExtensions
title XeMFG XMX - In-game feature measurement (M1)

rem Put this file next to dlssg_to_xefg_intel_is_better.dll
set "HERE=%~dp0"
set "CFG=%HERE%dlssg_to_xefg_measure.txt"
set "RES=%HERE%dlssg_to_xefg_measure_result.txt"

if exist "%CFG%" goto show_result

if exist "%RES%" del /f /q "%RES%" >nul 2>&1
(echo features=all& echo delay=20)>"%CFG%"

echo ============================================================
echo  XeMFG XMX - Feature measurement armed (M1)
echo ============================================================
echo  Created: dlssg_to_xefg_measure.txt (features=all, delay=20)
echo.
echo  Next steps:
echo    1. Turn OFF V-Sync and any FPS cap (in-game, driver, RTSS).
echo    2. Launch the game and load into a scene.
echo    3. Stand still for about 1 minute (starts 20s after first real frame).
echo    4. Close the game, then run this script a second time to view results.
echo.
pause
exit /b 0

:show_result
echo ============================================================
echo  XeMFG XMX - Feature measurement results (M1)
echo ============================================================
if not exist "%RES%" (
    echo  [WARN] dlssg_to_xefg_measure_result.txt was not found.
    echo         Did Frame Generation run long enough after the 20s delay?
    echo         Removing dlssg_to_xefg_measure.txt so the next launch runs normally.
    del /f /q "%CFG%" >nul 2>&1
    pause
    exit /b 1
)

type "%RES%"
echo.
findstr /c:"fps_cap=1" "%RES%" >nul 2>&1
if not errorlevel 1 (
    echo  [WARN] Possible FPS cap detected (fps_cap=1). Results are not meaningful.
    echo         Turn OFF V-Sync and all frame limiters, then re-run.
    echo.
)
del /f /q "%CFG%" >nul 2>&1
echo  Removed dlssg_to_xefg_measure.txt. Send dlssg_to_xefg_measure_result.txt.
pause
exit /b 0
