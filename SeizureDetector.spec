# -*- mode: python ; coding: utf-8 -*-
"""
PyInstaller spec for SeizureDetector (Inference_GUI.py)

Build with:  python -m PyInstaller SeizureDetector.spec
Or use:      build_exe.bat
"""

import sys
import os
from PyInstaller.utils.hooks import collect_submodules, collect_data_files

block_cipher = None

# ── Collect hidden imports & data from heavy packages ──────────────────────

# MNE has many lazy-loaded submodules that PyInstaller can't detect statically
mne_hidden  = collect_submodules('mne')
mne_datas   = collect_data_files('mne', subdir='data')

# pyqtgraph ships .py and compiled .pyc that may be missed
pyqtgraph_hidden = collect_submodules('pyqtgraph')
pyqtgraph_datas  = collect_data_files('pyqtgraph')

# scipy.signal is often missed
scipy_hidden = collect_submodules('scipy.signal')

# PyQt5 needs its plugins for file dialogs, styles, etc.
pyqt5_datas = collect_data_files('PyQt5')

# ── Analysis ──────────────────────────────────────────────────────────────

a = Analysis(
    ['Inference_GUI.py'],
    pathex=[],
    binaries=[],
    datas=(
        mne_datas
        + pyqtgraph_datas
        + pyqt5_datas
    ),
    hiddenimports=(
        mne_hidden
        + pyqtgraph_hidden
        + scipy_hidden
        + [
            'SeizureClassifier',   # local module
            'Inference',            # local module
            'scipy.signal',
            'scipy.signal.filtfilt',
            'scipy.signal.resample',
            'scipy.io',
            'scipy.io.savemat',
            'PyQt5.QtWidgets',
            'PyQt5.QtCore',
            'PyQt5.QtGui',
        ]
    ),
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        # Conflicting Qt bindings — we use PyQt5 only
        'PyQt6',
        'PyQt6.sip',
        'PyQt6.QtCore',
        'PyQt6.QtGui',
        'PyQt6.QtWidgets',
        # Large / unnecessary packages to shrink the build
        'tkinter',
        'IPython',
        'jupyter',
        'notebook',
        'sphinx',
        'pytest',
        'setuptools',
        'pip',
        'wheel',
        'torch.distributions',
        'torch.testing',
        'torch.utils.tensorboard',
        'torch.ao',
        'torch.jit',
        'torch.onnx',
        'torch.dynamo',
        'torch._dynamo',
    ],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

# ── PYZ (compressed Python bytecode) ─────────────────────────────────────

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

# ── EXE ───────────────────────────────────────────────────────────────────

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.zipfiles,
    a.datas,
    name='SeizureDetector',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,          # Set to True to see debug output / errors
    icon=None,               # Add .ico path here if you have an icon
    onefile=True,           # Single executable, no _internal folder needed
)