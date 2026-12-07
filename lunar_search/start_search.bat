@echo off
setlocal
cd /d "%~dp0"
set "artemis_python=python"
if exist "..\.venv\Scripts\python.exe" set "artemis_python=..\.venv\Scripts\python.exe"
if defined VIRTUAL_ENV if exist "%VIRTUAL_ENV%\Scripts\python.exe" set "artemis_python=%VIRTUAL_ENV%\Scripts\python.exe"
"%artemis_python%" -B serve.py --prepare --fetch-originals --open %*
set "artemis_status=%errorlevel%"
if not "%artemis_status%"=="0" pause
exit /b %artemis_status%
