# -*- mode: python ; coding: utf-8 -*-
"""
PyInstaller spec for Inference_GUI  (one-dir, CPU-only torch)

Build with the BUILD_CPU conda env:
    conda run -n BUILD_CPU python -m PyInstaller Inference_GUI.spec --noconfirm --clean

Output:
    dist/SeizureDetector/
        SeizureDetector.exe        <- double-click to launch
        _internal/                 <- runtime support

Users must place  best_seizure_model_V2.pth  next to SeizureDetector.exe.
"""

import sys, os
from PyInstaller.utils.hooks import (
    collect_submodules, collect_data_files, collect_all
)

block_cipher = None

# ── Collect packages ──────────────────────────────────────────────────────

torch_datas, torch_bins, torch_hidden = collect_all('torch')
mne_datas,   mne_bins,   mne_hidden   = collect_all('mne')
lazy_datas,  lazy_bins,  lazy_hidden   = collect_all('lazy_loader')

pyqtgraph_hidden = collect_submodules('pyqtgraph')
pyqtgraph_datas  = collect_data_files('pyqtgraph')
scipy_hidden     = collect_submodules('scipy')
pyqt5_datas      = collect_data_files('PyQt5')
pooch_hidden     = collect_submodules('pooch')
tqdm_hidden      = collect_submodules('tqdm')

# ── Analysis ──────────────────────────────────────────────────────────────

a = Analysis(
    ['Inference_GUI.py'],
    pathex=['.'],
    binaries=torch_bins + mne_bins + lazy_bins,
    datas=(
        torch_datas
        + mne_datas
        + pyqtgraph_datas
        + pyqt5_datas
        + lazy_datas
        + [('SeizureClassifier.py', '.')]
        + [('Inference.py', '.')]
    ),
    hiddenimports=(
        torch_hidden
        + mne_hidden
        + pyqtgraph_hidden
        + scipy_hidden
        + lazy_hidden
        + pooch_hidden
        + tqdm_hidden
        + [
            'SeizureClassifier',
            'Inference',
            'scipy.signal',
            'scipy.signal._signaltools',
            'scipy.io',
            'scipy.io.matlab',
            'scipy.io.matlab._mio',
            'scipy.io.matlab._mio5',
            'PyQt5.QtWidgets',
            'PyQt5.QtCore',
            'PyQt5.QtGui',
            'PyQt5.sip',
            'numpy',
            'numpy.core._methods',
            'numpy._core._methods',
        ]
    ),
    hookspath=[],
    hooksconfig={},
    runtime_hooks=['rthook_torch.py'],
    excludes=[
        'PyQt6', 'PySide2', 'PySide6',
        'tkinter', '_tkinter',
        'IPython', 'jupyter', 'notebook', 'sphinx',
        'pytest', 'pip', 'wheel',
        'torch.distributed',
        'torch.utils.tensorboard',
    ],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

# ── PYZ ───────────────────────────────────────────────────────────────────

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

# ── EXE ───────────────────────────────────────────────────────────────────

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='SeizureDetector',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,
    icon=None,
)

# ── COLLECT (one-dir layout) ──────────────────────────────────────────────

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name='SeizureDetector',
)
