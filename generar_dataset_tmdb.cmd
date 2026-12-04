@echo off
setlocal
cd /d "%~dp0"
set "MOVIES_PYTHON=python"
if exist ".venv\Scripts\python.exe" set "MOVIES_PYTHON=.venv\Scripts\python.exe"
"%MOVIES_PYTHON%" build_movies_dataset.py --interactive %*
exit /b %ERRORLEVEL%
