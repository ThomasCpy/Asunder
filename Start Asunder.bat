@echo off
setlocal
cd /d "%~dp0"
title Asunder
set "VENV=%USERPROFILE%\.asunder\venv"

if exist "%VENV%\Scripts\python.exe" goto deps

echo.
echo  First start: setting up Asunder. This takes a minute or two.
echo.
where py >nul 2>nul
if %errorlevel%==0 (
  py -3 -m venv "%VENV%"
) else (
  python -m venv "%VENV%"
)
if not exist "%VENV%\Scripts\python.exe" goto nopython

:deps
fc /b "requirements.txt" "%VENV%\requirements.txt" >nul 2>nul
if %errorlevel%==0 goto run
echo  Installing components...
"%VENV%\Scripts\python.exe" -m pip install --disable-pip-version-check -q --upgrade pip
"%VENV%\Scripts\python.exe" -m pip install --disable-pip-version-check -r requirements.txt
if errorlevel 1 goto pipfail
copy /y "requirements.txt" "%VENV%\requirements.txt" >nul

:run
"%VENV%\Scripts\python.exe" -m app
if errorlevel 1 pause
exit /b 0

:nopython
echo.
echo  Python 3.10 or newer is needed.
echo  Install it from https://www.python.org/downloads/
echo  and tick "Add python.exe to PATH" in the installer, then start this file again.
echo.
pause
exit /b 1

:pipfail
echo.
echo  Installing the components failed. Check the internet connection and try again.
echo.
pause
exit /b 1
