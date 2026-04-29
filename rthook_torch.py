"""
PyInstaller runtime hook: runs BEFORE the application's __init__.
Adds torch/lib to DLL search path so c10.dll and friends can find
their siblings at load time.

Updated for torch 2.11.0 compatibility - explicitly loads DLLs in order.
"""
import os
import sys
import ctypes

if getattr(sys, 'frozen', False):
    base = sys._MEIPASS          # _internal folder

    # Add all relevant dirs to PATH and DLL search dirs
    torch_lib = os.path.join(base, 'torch', 'lib')
    dirs_to_add = [base, torch_lib]

    for d in dirs_to_add:
        if os.path.isdir(d):
            os.environ['PATH'] = d + os.pathsep + os.environ.get('PATH', '')
            if hasattr(os, 'add_dll_directory'):
                os.add_dll_directory(d)

    # Explicitly pre-load torch DLLs in dependency order
    # This avoids WinError 1114 (DLL init failure) caused by load-order issues
    dll_load_order = [
        'libiomp5md.dll',
        'c10.dll',
        'torch_cpu.dll',
        'torch.dll',
        'torch_python.dll',
    ]

    for dll_name in dll_load_order:
        dll_path = os.path.join(torch_lib, dll_name)
        if os.path.exists(dll_path):
            try:
                ctypes.CDLL(dll_path)
            except OSError:
                pass  # Will be caught properly at import time
