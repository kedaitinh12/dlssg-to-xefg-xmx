@echo off
setlocal EnableDelayedExpansion
rem ============================================================================
rem  v17r64 RTX CUDA Flow Layer A/B Test (Item 5)
rem  Compares cadence base_ms between:
rem    Run 1: Default (all 17 CUDA layers active)
rem    Run 2: XEFG_CUDA_LAYER_OFF=fc1b8a04,3459485,3452733 (Flow L11/L13/L14 off)
rem  Usage:
rem    Place in game folder next to dlssg_to_xefg.log (or pass game exe path):
rem      ab_cuda_flow_rtx.bat "C:\Path\To\Game.exe"
rem ============================================================================

set "GAME_EXE=%~1"
set "OUT_DIR=%~dp0cuda_ab_logs"
if not exist "%OUT_DIR%" mkdir "%OUT_DIR%"

set "LOG_FILE="
if exist "%~dp0dlssg_to_xefg.log" set "LOG_FILE=%~dp0dlssg_to_xefg.log"
if not defined LOG_FILE (
    for /r "%~dp0" %%F in (dlssg_to_xefg*.log) do (
        if not defined LOG_FILE set "LOG_FILE=%%~fF"
    )
)

echo ============================================================================
echo  v17r64 RTX CUDA Flow Layer A/B Test
echo  Output folder: %OUT_DIR%
echo ============================================================================
if defined GAME_EXE (
    echo  Game exe: %GAME_EXE%
) else (
    echo  No game exe passed as argument. Launch the game manually for each run
    echo  from this window or pass "Game.exe" as argument 1.
)
echo.

rem ---- RUN 1: Default (all 17 CUDA layers) ----------------------------------
echo [RUN 1/2] Default (all 17 CUDA layers enabled)
set "XEFG_CUDA_LAYER_OFF="
if defined GAME_EXE (
    echo Launching %GAME_EXE% ... Play for ~30-60s in the same scene, then exit cleanly.
    start "" /wait "%GAME_EXE%"
) else (
    echo Launch the game NOW with XEFG_CUDA_LAYER_OFF unset. Play ~30-60s, exit cleanly.
    pause
)
if not defined LOG_FILE (
    for /r "%~dp0" %%F in (dlssg_to_xefg*.log) do (
        if not defined LOG_FILE set "LOG_FILE=%%~fF"
    )
)
if defined LOG_FILE if exist "%LOG_FILE%" (
    copy /y "%LOG_FILE%" "%OUT_DIR%\run1_all_cuda.log" >nul
    echo Saved: %OUT_DIR%\run1_all_cuda.log
) else (
    echo [WARN] Could not locate dlssg_to_xefg.log automatically. Copy it to %OUT_DIR%\run1_all_cuda.log
)
echo.

rem ---- RUN 2: Flow layers 11/13/14 disabled ---------------------------------
echo [RUN 2/2] XEFG_CUDA_LAYER_OFF=fc1b8a04,3459485,3452733
set "XEFG_CUDA_LAYER_OFF=fc1b8a04,3459485,3452733"
if defined GAME_EXE (
    echo Launching %GAME_EXE% ... Play for ~30-60s in the exact same scene, then exit cleanly.
    start "" /wait "%GAME_EXE%"
) else (
    echo Launch the game NOW from THIS shell (env XEFG_CUDA_LAYER_OFF=%XEFG_CUDA_LAYER_OFF%).
    echo Play ~30-60s in the same scene, then exit cleanly.
    pause
)
if defined LOG_FILE if exist "%LOG_FILE%" (
    copy /y "%LOG_FILE%" "%OUT_DIR%\run2_flow_off.log" >nul
    echo Saved: %OUT_DIR%\run2_flow_off.log
) else (
    echo [WARN] Could not locate dlssg_to_xefg.log automatically. Copy it to %OUT_DIR%\run2_flow_off.log
)
set "XEFG_CUDA_LAYER_OFF="
echo.

echo ============================================================================
echo  Quick Cadence Summary (base_ms)
echo ============================================================================
echo --- Run 1 (all CUDA) ---
if exist "%OUT_DIR%\run1_all_cuda.log" findstr /i "cadence cuda_route cuda_layer_mask" "%OUT_DIR%\run1_all_cuda.log" | more
echo --- Run 2 (Flow L11/13/14 off) ---
if exist "%OUT_DIR%\run2_flow_off.log" findstr /i "cadence cuda_route cuda_layer_mask" "%OUT_DIR%\run2_flow_off.log" | more
echo.
echo Please zip and send: %OUT_DIR%
pause
