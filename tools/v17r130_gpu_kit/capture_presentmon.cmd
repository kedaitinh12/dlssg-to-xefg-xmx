@echo off
setlocal enabledelayedexpansion
REM ============================================================================
REM capture_presentmon.cmd — Đo FPS, 1% low, PCL, GPU ms cho v17r130 Preview Sync
REM Cách dùng:
REM   capture_presentmon.cmd <TenExeGame.exe> <NhanLuotDo> [SoGiay=60] [DuongDanPresentMon]
REM Ví dụ:
REM   capture_presentmon.cmd CrimsonDesert.exe 130_flip_on_run1 60
REM   capture_presentmon.cmd CrimsonDesert.exe 580_flip_on_run1 60 "C:\Tools\PresentMon.exe"
REM ============================================================================

if "%~1"=="" goto usage
if "%~2"=="" goto usage

set "EXE=%~1"
set "LABEL=%~2"
set "DUR=%~3"
if "%DUR%"=="" set "DUR=60"
set "PM=%~4"
if "%PM%"=="" set "PM=PresentMon.exe"

where "%PM%" >nul 2>nul
if errorlevel 1 (
    if not exist "%PM%" (
        echo [LOI] Khong tim thay PresentMon: "%PM%"
        echo Tai Intel PresentMon CLI (v2.x) va dat cung thu muc hoac truyen duong dan o tham so thu 4.
        exit /b 2
    )
)

set "OUTDIR=%~dp0captures\%LABEL%"
if not exist "%OUTDIR%" mkdir "%OUTDIR%"

echo ============================================================================
echo  Chuan bi do: %LABEL%
echo  Process    : %EXE%
echo  Thoi luong : %DUR% giay (sau 5 giay dem nguoc de Alt+Tab vao game)
echo  Luu tai    : %OUTDIR%\presentmon.csv
echo ============================================================================
timeout /t 5 /nobreak >nul

echo [BAT DAU DO] Giu nguyen canh test trong %DUR% giay...
"%PM%" --process_name "%EXE%" --timed %DUR% --no_console_stats --output_file "%OUTDIR%\presentmon.csv"
set "RC=%errorlevel%"
if not "%RC%"=="0" (
    echo [LOI] PresentMon tra ve ma loi %RC%. Kiem tra quyen Administrator va ten process "%EXE%".
    exit /b %RC%
)

echo [HOAN TAT] Da luu %OUTDIR%\presentmon.csv
echo Hay copy them OptiScaler.log va dlssg_to_xefg_intel_is_better.log vao "%OUTDIR%" roi chay:
echo   python "%~dp0analyze_v17r130_run.py" "%OUTDIR%"
exit /b 0

:usage
echo Cach dung: capture_presentmon.cmd ^<Game.exe^> ^<NhanLuotDo^> [SoGiay=60] [PresentMon.exe]
echo Vi du    : capture_presentmon.cmd CrimsonDesert.exe 130_flip_on_run1 60
exit /b 1
