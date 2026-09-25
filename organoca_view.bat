@echo off
rem Open the interactive viewer. Drag an .nd2 file onto this file, or double-click to choose one.
cd /d "%~dp0"
".venv\Scripts\python.exe" -m organoca view %1 --out results
if errorlevel 1 pause
