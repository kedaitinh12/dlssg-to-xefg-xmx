@echo off
rem Measures the generated frames on this machine's graphics card: see README.txt
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0Measure.ps1" %*
pause
