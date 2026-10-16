@echo off
rem OrganoCa - one window for analysis, viewing and comparisons.
rem Double-click, or drag a data folder onto this file.
cd /d "%~dp0"
start "" ".venv\Scripts\pythonw.exe" -m organoca gui %1
