@echo off
setlocal
cd /d "%~dp0"

set "STEP=%~1"
if "%STEP%"=="" set "STEP=all"
set "RES=%~2"
if "%RES%"=="" set "RES=1080p"
set "OUT=unet_verify_steps.txt"

echo Running U-Net per-step dump (--res %RES% --dump-step %STEP%)...
echo Output will be saved to %OUT%
echo.
"%~dp0xefg_unet_chain_verify.exe" --verify-chain unet --res %RES% --dump-step %STEP% > "%OUT%" 2>&1
set "RC=%ERRORLEVEL%"

type "%OUT%"
echo.
echo ============================================================
echo  Saved per-step report to %OUT% (exit code %RC%^).
echo  Please send %OUT% along with unet_verify_result.txt.
echo ============================================================
echo.
pause
exit /b %RC%
