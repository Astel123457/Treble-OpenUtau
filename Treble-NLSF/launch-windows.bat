@echo off
rem Treble NLSF launcher (Windows): double-click this file.
cd /d "%~dp0"
py -3 launch.py %*
if errorlevel 1 python launch.py %*
if errorlevel 1 pause
