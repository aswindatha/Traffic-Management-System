@echo off
chcp 65001 >nul
color 0B
title 🚀 Virtual Environment App Launcher

cls
echo.
echo ╔══════════════════════════════════════════════════════════════╗
echo ║           🌐  VIRTUAL ENVIRONMENT LAUNCHER v1.0  🌐           ║
echo ╚══════════════════════════════════════════════════════════════╝
echo.

:: Check if Python 3.9.13 is installed
echo [🔍] Checking for Python 3.9.13 installation...
for /f "delims=" %%i in ('python --version 2^>nul') do set PYTHON_VER=%%i

echo Installed Python: %PYTHON_VER%

echo %PYTHON_VER% | findstr "Python 3.9.13" >nul
if errorlevel 1 (
    echo [❌] Python 3.9.13 not found.
    echo [⚙️] Running installer: python-3.9.13-amd64.exe...
    if exist "python-3.9.13-amd64.exe" (
        start /wait python-3.9.13-amd64.exe /quiet InstallAllUsers=1 PrependPath=1
        echo [✔️] Installation finished. Please restart this script.
    ) else (
        echo [❌] Installer python-3.9.13-amd64.exe not found in current folder.
    )
    pause
    exit /b
)

echo [✅] Python 3.9.13 is installed.
echo.

:: Check for venv folder
if not exist "venv\Scripts\activate.bat" (
    echo [❌] Virtual environment not found.
    echo [💡] You can create it by running: python -m venv venv
    pause
    exit /b
)

echo [🔧] Activating virtual environment...
call venv\Scripts\activate.bat

if errorlevel 1 (
    echo [❌] Failed to activate virtual environment.
    pause
    exit /b
)

echo [✅] Virtual environment activated successfully.
echo.

set /p INSTALL_PKGS="[❓] Do you want to install required Python modules? (y/n): "
if /I "%INSTALL_PKGS%"=="Y" (
    color 0F
    echo ╔══════════════════════════════════════════════════════════════╗
    echo ║               🚀  INSTALLING PYTHON MODULES  🚀              ║
    echo ╚══════════════════════════════════════════════════════════════╝

    pip install numpy>=1.21.0
    pip install pandas>=1.3.0
    pip install matplotlib>=3.4.0
    pip install pygame>=2.0.0
    pip install pytest>=6.2.0
    pip install python-dotenv>=0.19.0
    pip install opencv-python
    pip install ultralytics
) else (
    echo [⏭️] Skipping module installation.
)

color 0B
echo.
echo ╔══════════════════════════════════════════════════════════════╗
echo ║               🚀  LAUNCHING PYTHON APPLICATION  🚀           ║
echo ╚══════════════════════════════════════════════════════════════╝
echo.

python main.py

echo.
echo ╔══════════════════════════════════════════════════════════════╗
echo ║                 ✅  APPLICATION FINISHED  ✅                  ║
echo ╚══════════════════════════════════════════════════════════════╝
echo.

pause
