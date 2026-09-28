@echo off
rem Compare two processed recordings side by side.
cd /d "%~dp0"
".venv\Scripts\python.exe" -m organoca compare --results results
if errorlevel 1 pause
