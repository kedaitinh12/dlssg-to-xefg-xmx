@echo off
setlocal EnableDelayedExpansion
rem ============================================================================
rem  v17r64 AMD RDNA 2 Windows Vulkan CoopMat Opt-In Test (Item 9)
rem  Runs two ~30s sessions:
rem    Run 1: XEFG_RDNA2_COOPMAT=1 (opt-in coopmat + auto DP4a parity guard)
rem    Run 2: Default (coopmat blocked on RDNA 2, native packed4x8 DP4a SPIR-V)
rem  Usage:
rem    Place in game folder (or pass game exe path as argument 1):
rem      test_rdna2_vk_coopmat.bat "C:\Path\To\Game.exe"
rem ============================================================================

set "GAME_EXE=%~1"
set "OUT_DIR=%~dp0rdna2_coopmat_logs"
if not exist "%OUT_DIR%" mkdir "%OUT_DIR%"

set "LOG_FILE="
if exist "%~dp0dlssg_to_xefg.log" set "LOG_FILE=%~dp0dlssg_to_xefg.log"
if not defined LOG_FILE (
    for /r "%~dp0" %%F in (dlssg_to_xefg*.log) do (
        if not defined LOG_FILE set "LOG_FILE=%%~fF"
    )
)

echo ============================================================================
echo  v17r64 AMD RDNA 2 Vulkan CoopMat Opt-In Test
echo  Output folder: %OUT_DIR%
echo ============================================================================
echo  Note: Parity check only samples readback slots; please visually check for
echo  ghosting on BOTH runs and record FPS.
echo.

rem ---- RUN 1: Opt-in XEFG_RDNA2_COOPMAT=1 -----------------------------------
echo [RUN 1/2] XEFG_RDNA2_COOPMAT=1 (coopmat opt-in + parity guard, ~30s)
set "XEFG_RDNA2_COOPMAT=1"
if defined GAME_EXE (
    echo Launching %GAME_EXE% ... Play ~30s in a moving camera scene, note FPS and visual quality, then exit.
    start "" /wait "%GAME_EXE%"
) else (
    echo Launch the game NOW with XEFG_RDNA2_COOPMAT=1. Play ~30s, note FPS + clean/ghost, then exit.
    pause
)
if not defined LOG_FILE (
    for /r "%~dp0" %%F in (dlssg_to_xefg*.log) do (
        if not defined LOG_FILE set "LOG_FILE=%%~fF"
    )
)
if defined LOG_FILE if exist "%LOG_FILE%" (
    copy /y "%LOG_FILE%" "%OUT_DIR%\run1_rdna2_coopmat_optin.log" >nul
    echo Saved: %OUT_DIR%\run1_rdna2_coopmat_optin.log
) else (
    echo [WARN] Could not locate dlssg_to_xefg.log. Copy it to %OUT_DIR%\run1_rdna2_coopmat_optin.log
)
set /p "R1_FPS=Enter Run 1 FPS (opt-in): "
set /p "R1_VIS=Run 1 image quality (clean / ghost): "
echo.

rem ---- RUN 2: Default (DP4a SPIR-V) -----------------------------------------
echo [RUN 2/2] Default (coopmat blocked on RDNA 2, DP4a SPIR-V, ~30s)
set "XEFG_RDNA2_COOPMAT="
if defined GAME_EXE (
    echo Launching %GAME_EXE% ... Play ~30s in the exact same scene, note FPS and visual quality, then exit.
    start "" /wait "%GAME_EXE%"
) else (
    echo Launch the game NOW with XEFG_RDNA2_COOPMAT unset. Play ~30s, note FPS + clean/ghost, then exit.
    pause
)
if defined LOG_FILE if exist "%LOG_FILE%" (
    copy /y "%LOG_FILE%" "%OUT_DIR%\run2_rdna2_default_dp4a.log" >nul
    echo Saved: %OUT_DIR%\run2_rdna2_default_dp4a.log
) else (
    echo [WARN] Could not locate dlssg_to_xefg.log. Copy it to %OUT_DIR%\run2_rdna2_default_dp4a.log
)
set /p "R2_FPS=Enter Run 2 FPS (default DP4a): "
set /p "R2_VIS=Run 2 image quality (clean / ghost): "

(
    echo RDNA 2 Vulkan CoopMat Opt-In Test Summary
    echo Run 1 ^(XEFG_RDNA2_COOPMAT=1^): FPS=%R1_FPS%, Visual=%R1_VIS%
    echo Run 2 ^(Default DP4a SPIR-V^): FPS=%R2_FPS%, Visual=%R2_VIS%
) > "%OUT_DIR%\summary.txt"

echo.
echo ============================================================================
echo  Log Highlights (coopmat_device / coopmat_parity / coopmat_route)
echo ============================================================================
if exist "%OUT_DIR%\run1_rdna2_coopmat_optin.log" findstr /i "coopmat_device coopmat_parity coopmat_route" "%OUT_DIR%\run1_rdna2_coopmat_optin.log"
echo.
echo Saved summary to: %OUT_DIR%\summary.txt
echo Please zip and send: %OUT_DIR%
pause
