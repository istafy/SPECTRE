"""
PyInstaller runtime hook: runs BEFORE the application's __init__.
Adds torch/lib to DLL search path so c10.dll and friends can find
their siblings at load time.
"""
import os, sys

if getattr(sys, 'frozen', False):
    base = sys._MEIPASS          # _internal folder
    torch_lib = os.path.join(base, 'torch', 'lib')
    if os.path.isdir(torch_lib):
        os.environ['PATH'] = torch_lib + os.pathsep + os.environ.get('PATH', '')
        if hasattr(os, 'add_dll_directory'):        # Python >= 3.8
            os.add_dll_directory(torch_lib)

    # Also add the top-level _internal itself (some DLLs land there)
    os.environ['PATH'] = base + os.pathsep + os.environ.get('PATH', '')
    if hasattr(os, 'add_dll_directory'):
        os.add_dll_directory(base)
