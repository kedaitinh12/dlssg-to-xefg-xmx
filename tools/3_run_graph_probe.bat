@echo off
setlocal
cd /d "%~dp0"

if not exist "extract_out" mkdir "extract_out"
set "LOG=extract_out\graph_probe_console.txt"
echo Running XeFG Model 16 Graph Probe (1080p, 1440p, 4K x f1/f3)...
echo Output directory: extract_out\
echo.
"%~dp0xefg_graph_probe.exe" --out extract_out > "%LOG%" 2>&1
set "RC=%ERRORLEVEL%"

type "%LOG%"
echo.
if "%RC%"=="0" (
    echo ============================================================
    echo  DONE: Graph TSV files saved in extract_out\.
    echo  Please send the extract_out\ folder back to dev.
    echo ============================================================
) else (
    echo ============================================================
    echo  ERROR (exit code %RC%^). Check %LOG%.
    echo  Make sure libxess_fg.dll is next to xefg_graph_probe.exe
    echo  ^(copy it from your OptiScaler / game folder; it is not shipped here^).
    echo ============================================================
)
echo.
if /I not "%~1"=="--nopause" pause
exit /b %RC%
