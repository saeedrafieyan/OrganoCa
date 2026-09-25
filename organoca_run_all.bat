@echo off
rem Process every .nd2 file under Images\ and write tables, figures and group statistics to results\r
cd /d "%~dp0"
".venv\Scripts\python.exe" -m organoca run Images --out results
pause
