@echo off
rem Analyse every .nd2 file in a folder (drag the folder onto this file; default: Images)
rem and compare the groups (sub-folders). Results: ^<folder^>\OrganoCa_results
cd /d "%~dp0"
set DATA=%~1
if "%DATA%"=="" set DATA=Images
".venv\Scripts\python.exe" -m organoca run "%DATA%"
pause
