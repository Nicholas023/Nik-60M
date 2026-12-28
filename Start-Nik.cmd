@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "NIK_PY=python"
if exist ".venv\Scripts\python.exe" set "NIK_PY=.venv\Scripts\python.exe"
"%NIK_PY%" -X utf8 nik_studio.py %*
if not errorlevel 1 exit /b 0
echo Nik Studio failed. Check Python and dependencies in STUDIO.md.
if "%~1"=="" pause
exit /b 1
