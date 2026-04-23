@echo off
REM ============================================================
REM  Build Inference_GUI.exe with PyInstaller
REM  Run this from the project directory:
REM    cd /d "M:\Alex\Python\Seizure detection V2"
REM    build_inference_gui.bat
REM ============================================================

echo ============================================================
echo  Inference_GUI - PyInstaller Build (REST conda env)
echo ============================================================
echo.

REM ---- 1. Check if REST conda environment exists ----
conda env list | findstr /i "REST" >nul 2>&1
if %ERRORLEVEL% neq 0 (
    echo [ERROR] REST conda environment not found!
    echo Please create it first with:
    echo   conda create -n REST python=3.10
    echo   conda activate REST
    echo   pip install pyqt5 pyqtgraph mne torch numpy scipy
    pause
    exit /b 1
)

echo [OK] REST conda environment found.

REM ---- 2. Install PyInstaller if missing in REST env ----
conda run -n REST pip show pyinstaller >nul 2>&1
if %ERRORLEVEL% neq 0 (
    echo [INFO] PyInstaller not found in REST env — installing...
    conda run -n REST pip install pyinstaller
    if %ERRORLEVEL% neq 0 (
        echo [ERROR] Failed to install PyInstaller. Aborting.
        pause
        exit /b 1
    )
) else (
    echo [OK] PyInstaller is installed in REST env.
)

REM ---- 3. Clean previous builds ----
if exist "dist\Inference_GUI.exe" (
    echo [INFO] Removing previous dist\Inference_GUI.exe ...
    del /q "dist\Inference_GUI.exe"
)
if exist "build" (
    echo [INFO] Removing previous build directory ...
    rmdir /s /q "build"
)

echo.
echo [INFO] Starting PyInstaller build (this may take several minutes)...
echo.

REM ---- 4. Run PyInstaller with REST conda environment ----
conda run -n REST python -m PyInstaller Inference_GUI.spec --noconfirm

if %ERRORLEVEL% neq 0 (
    echo.
    echo [ERROR] PyInstaller build failed! Check the output above for details.
    pause
    exit /b 1
)

echo.
echo ============================================================
echo  Build succeeded!
echo  Output file: dist\Inference_GUI.exe
echo.
echo  IMPORTANT: Copy these files into the same folder as
echo  Inference_GUI.exe before distributing:
echo    - best_seizure_model_V2.pth
echo    - SeizureClassifier.py
echo    - Inference.py
echo.
echo  The .pth model file is loaded at runtime from the same
echo  folder as Inference_GUI.exe.
echo ============================================================
pause
