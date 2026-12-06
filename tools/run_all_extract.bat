@echo off
setlocal EnableDelayedExpansion
cd /d "%~dp0"

echo [1/2] Running Model 16 Graph Probe...
call "%~dp03_run_graph_probe.bat" --nopause
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" (
    echo Graph probe failed with exit code %RC%.
    pause
    exit /b %RC%
)

if exist "%~dp04_run_layer_bench.bat" (
    echo [2/2] Running Layer Bench...
    call "%~dp04_run_layer_bench.bat" --nopause
    set "RC=!ERRORLEVEL!"
) else (
    echo [2/2] 4_run_layer_bench.bat not present in this build ^(coming in v17r54^).
)

echo.
echo All done. Please zip and send the extract_out\ folder back to dev.
pause
exit /b %RC%
