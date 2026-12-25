@echo off
setlocal
cd /d "%~dp0"

set "OUT=unet_verify_result.txt"
echo Running U-Net chain verification (1080p, 1440p, 4K + bench)...
echo Output will be saved to %OUT%
echo.
"%~dp0xefg_unet_chain_verify.exe" --verify-chain unet --res all --bench > "%OUT%" 2>&1
set "RC=%ERRORLEVEL%"

type "%OUT%"
echo.
if "%RC%"=="0" (
    echo ============================================================
    echo  DONE: ALL EXACT! Please send %OUT% back to dev.
    echo ============================================================
) else (
    echo ============================================================
    echo  MISMATCH OR ERROR DETECTED (exit code %RC%^).
    echo  Please run 2_run_unet_dump_steps.bat next and send both:
    echo    1^) %OUT%
    echo    2^) unet_verify_steps.txt
    echo ============================================================
)
echo.
pause
exit /b %RC%
