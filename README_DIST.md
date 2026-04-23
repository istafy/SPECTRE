# SeizureDetector - Standalone Windows Executable (CPU Only)

## Distribution Package

The built application is located in:
`dist\SeizureDetector`

To distribute the application to users without Python or CUDA installed, you must copy the **entire folder**.

### Files to Distribute:
You must ZIP and send the entire `SeizureDetector` folder. It contains:
1. `SeizureDetector.exe` - The main executable
2. `_internal/` - The dependencies and Python runtime
3. `best_seizure_model_V2.pth` - The PyTorch model file (ensure it is placed next to the `.exe`)
4. MSVC Runtime DLLs (`msvcp140.dll`, `vcruntime140.dll`, `vcruntime140_1.dll`) - Located next to the `.exe` to fix the `[WinError 1114] c10.dll` PyTorch load error.

## Usage

1. Extract the folder to the target PC.
2. Double-click `SeizureDetector.exe` to launch.
3. The GUI will open with default paths set. If `best_seizure_model_V2.pth` is in the same folder, it will be loaded automatically.

## System Requirements

- Windows 10 or Windows 11 (64-bit)
- No Python installation required
- No internet connection required
- ~750 MB disk space
- CPU-only execution (runs on any modern PC, CUDA not required)

## Building from Source

A lightweight conda environment was created to build a much smaller, CPU-only executable.

1. Activate the build environment:
   ```cmd
   conda activate BUILD_CPU
   ```

2. Run the build script:
   ```cmd
   python -m PyInstaller Inference_GUI.spec --noconfirm --clean
   ```

3. **Important Post-Build Step:**
   Due to PyInstaller bundling mechanics with PyTorch on Windows, you must copy the MSVC runtimes from the `_internal` folder to the root folder next to the `.exe`:
   ```cmd
   cd dist\SeizureDetector
   copy _internal\vcruntime140.dll .
   copy _internal\vcruntime140_1.dll .
   copy _internal\msvcp140.dll .
   ```
