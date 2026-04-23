@echo off
REM ============================================================
REM  Build SeizureDetector.exe with PyInstaller
REM  Run this from the project directory:
REM    cd /d "M:\Alex\Python\Seizure detection V2"
REM    build_exe.bat
REM ============================================================

echo ============================================================
echo  SeizureDetector - PyInstaller Build
echo ============================================================
echo.

REM ---- 1. Install PyInstaller if missing ----
pip show pyinstaller >nul 2>&1
if %ERRORLEVEL% neq 0 (
    echo [INFO] PyInstaller not found — installing...
    pip install pyinstaller
    if %ERRORLEVEL% neq 0 (
        echo [ERROR] Failed to install PyInstaller. Aborting.
        pause
        exit /b 1
    )
) else (
    echo [OK] PyInstaller is installed.
)

REM ---- 2. Clean previous builds ----
if exist "dist\SeizureDetector" (
    echo [INFO] Removing previous dist\SeizureDetector ...
    rmdir /s /q "dist\SeizureDetector"
)
if exist "build" (
    echo [INFO] Removing previous build directory ...
    rmdir /s /q "build"
)

echo.
echo [INFO] Starting PyInstaller build (this may take several minutes)...
echo.

REM ---- 3. Run PyInstaller ----
python -m PyInstaller SeizureDetector.spec --noconfirm

if %ERRORLEVEL% neq 0 (
    echo.
    echo [ERROR] PyInstaller build failed! Check the output above for details.
    pause
    exit /b 1
)

echo.
echo ============================================================
echo  Build succeeded!
echo  Output folder: dist\SeizureDetector\
echo.
echo  IMPORTANT: Copy these files into dist\SeizureDetector\ before
echo  distributing:
echo    - best_seizure_model_V2.pth
echo    - SeizureClassifier.py
echo    - Inference.py
echo.
echo  The .pth model file is loaded at runtime from the same
echo  folder as SeizureDetector.exe.
echo ============================================================
pause