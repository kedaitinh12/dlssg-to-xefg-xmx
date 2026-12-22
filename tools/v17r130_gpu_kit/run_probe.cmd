@echo off
setlocal
REM ============================================================================
REM run_probe.cmd — Chay pre-Init capability probe (khong can Visual Studio)
REM Cach dung:
REM   run_probe.cmd "D:\DuongDanToi\libxess_fg.dll"
REM ============================================================================
set "KIT=%~dp0"
if "%~1"=="" goto usage
if not exist "%~1" goto usage
if not exist "%KIT%probe.exe" (
    echo [LOI] Khong tim thay probe.exe trong "%KIT%"
    exit /b 2
)
if not exist "%KIT%dlssg_to_xefg_intel_is_better.dll" (
    echo [LOI] Khong tim thay dlssg_to_xefg_intel_is_better.dll trong "%KIT%"
    exit /b 3
)

set "OUT=%TEMP%\xefg130-probe-%RANDOM%-%RANDOM%"
mkdir "%OUT%" || exit /b 4
copy /b "%KIT%probe.exe" "%OUT%\" >nul || exit /b 5
copy /b "%KIT%dlssg_to_xefg_intel_is_better.dll" "%OUT%\" >nul || exit /b 6
copy /b "%~f1" "%OUT%\libxess_fg.dll" >nul || exit /b 7

pushd "%OUT%" || exit /b 8
probe.exe >probe.out 2>probe.err
set "RC=%errorlevel%"
type probe.out
type probe.err 1>&2
copy /y probe.out "%KIT%probe.out" >nul
copy /y probe.err "%KIT%probe.err" >nul
popd
rmdir /s /q "%OUT%" >nul 2>nul

echo.
echo Da luu ket qua tai:
echo   %KIT%probe.out
echo   %KIT%probe.err
exit /b %RC%

:usage
echo Cach dung: run_probe.cmd "D:\DuongDanToi\libxess_fg.dll"
exit /b 1
