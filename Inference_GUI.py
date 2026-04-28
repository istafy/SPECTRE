import sys
import os

# Set matplotlib backend BEFORE mne imports it — prevents Qt conflict in frozen exe
os.environ.setdefault('MPLBACKEND', 'Agg')

# PyInstaller DLL path resolution fix for PyTorch `c10.dll` WinError 1114
if getattr(sys, 'frozen', False) and hasattr(sys, '_MEIPASS'):
    torch_lib = os.path.join(sys._MEIPASS, 'torch', 'lib')
    if os.path.exists(torch_lib):
        os.environ['PATH'] = torch_lib + ';' + os.environ.get('PATH', '')
        if hasattr(os, 'add_dll_directory'):
            os.add_dll_directory(torch_lib)

import torch
import numpy as np
import scipy.io as sio
import mne
from datetime import timedelta
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QVBoxLayout, QWidget, QPushButton, QLabel, QHBoxLayout,
    QFileDialog, QDialog, QLineEdit, QSpinBox, QMessageBox, QDoubleSpinBox, QProgressDialog,
    QSlider
)
from PyQt5.QtCore import Qt, QThread, pyqtSignal
import pyqtgraph as pg

# Import model inference dependencies
from SeizureClassifier import SeizureClassifier
from Inference import sliding_window_inference, ensure_duration_filter, bandpass_filter


def app_dir():
    """Return the directory where the application (and its data files) lives.
    When running from PyInstaller, this is the folder next to the .exe.
    When running as a script, this is the script's directory.
    """
    if getattr(sys, 'frozen', False):
        return os.path.dirname(sys.executable)
    return os.path.dirname(os.path.abspath(__file__))


pg.setConfigOption('background', 'w')
pg.setConfigOption('foreground', 'k')
NAVY       = pg.mkColor('#1f77b4')
RED_ALPHA  = pg.mkColor(255,   0,   0, 50)
GREEN_ALPHA= pg.mkColor(  0, 255,   0, 50)
GRAY_ALPHA = pg.mkColor(128, 128, 128, 50)

def normalize(data):
    return (data - np.mean(data)) / (np.std(data) + 1e-8)

def finite_copy(arr):
    a = arr.astype(np.float32, copy=False)
    return np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)


# ============================================================ Preprocessing Worker
class PreprocessingWorker(QThread):
    """Background thread that preprocesses all EDF files in a folder."""
    progress = pyqtSignal(int, str)      # (percent, filename)
    finished_preprocessing = pyqtSignal(list)  # list of preprocessed data dicts
    error = pyqtSignal(str)

    def __init__(self, edf_list, model_path, keywords, threshold, merge_gap, min_len=5, is_1ch_mode=False):
        super().__init__()
        self.edf_list = edf_list
        self.model_path = model_path
        self.keywords = keywords
        self.threshold = threshold
        self.merge_gap = merge_gap
        self.min_len = min_len
        self.is_1ch_mode = is_1ch_mode
        self._is_cancelled = False

    def cancel(self):
        self._is_cancelled = True

    def run(self):
        results = []
        n_files = len(self.edf_list)
        target_fs = 128

        # Load model once
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        try:
            model = SeizureClassifier(in_channels=3, samples_per_epoch=target_fs,
                                      d_model=256, nhead=8, num_layers=4)
            if os.path.exists(self.model_path):
                model.load_state_dict(torch.load(self.model_path, map_location=device))
            model.to(device).eval()
        except Exception as e:
            self.error.emit(f"Failed to load model: {e}")
            return

        for i, edf_path in enumerate(self.edf_list):
            if self._is_cancelled:
                break

            fname = os.path.basename(edf_path)
            self.progress.emit(int(i / n_files * 100), f"Processing {fname}...")

            try:
                # Load EDF
                raw = mne.io.read_raw_edf(edf_path, preload=True, verbose=False)
                fs = int(raw.info['sfreq'])
                start_time = raw.info.get('meas_date', None)
                ch_names = raw.ch_names
                if self.is_1ch_mode:
                    eeg_kw = self.keywords[0]
                    eeg_ch = next((ch for ch in ch_names if eeg_kw in ch), None)
                    if not eeg_ch:
                        raise ValueError(f"Missing {eeg_kw}. Found: {ch_names}")
                    eeg_data = raw.get_data(picks=eeg_ch)[0]
                    emg_data = np.zeros_like(eeg_data)
                    data = np.vstack([eeg_data, eeg_data, emg_data])
                else:
                    lp_kw, rf_kw, emg_kw = self.keywords
                    lp_ch  = next((ch for ch in ch_names if lp_kw  in ch), None)
                    rf_ch  = next((ch for ch in ch_names if rf_kw  in ch), None)
                    emg_ch = next((ch for ch in ch_names if emg_kw in ch), None)
                    if not all([lp_ch, rf_ch, emg_ch]):
                        raise ValueError(f"Missing {lp_kw}/{rf_kw}/{emg_kw}. Found: {ch_names}")
                    data = raw.get_data(picks=[lp_ch, rf_ch, emg_ch])
                del raw

                # Filter signals
                from scipy.signal import resample_poly
                processed_full = []
                processed_downsampled = []
                for c in range(data.shape[0]):
                    ch_data = data[c]
                    ch_filt = bandpass_filter(ch_data, 0.5, 30, fs) if c < 2 \
                              else bandpass_filter(ch_data, 5, 50, fs)
                    processed_full.append(finite_copy(ch_filt))
                    ch_res = resample_poly(ch_filt, up=target_fs, down=fs) \
                             if fs != target_fs else ch_filt.copy()
                    processed_downsampled.append(normalize(ch_res))
                del data

                filtered_data = np.stack(processed_full, axis=0).astype(np.float32)
                del processed_full

                # Run inference
                model_input = np.stack(processed_downsampled, axis=0)
                n_epochs = model_input.shape[1] // target_fs
                model_input = model_input[:, :n_epochs * target_fs]
                model_input = model_input.reshape(3, n_epochs, target_fs).transpose(1, 0, 2)
                del processed_downsampled

                avg_probs = sliding_window_inference(model, model_input, device=device)
                seizure_prob = avg_probs[:, 1]
                del avg_probs, model_input

                # Threshold & extract events
                pred = (seizure_prob > self.threshold).astype(int)
                pred = ensure_duration_filter(pred, min_len=self.min_len)
                events = self._extract_events(pred)
                del pred

                # Compute base Y limits
                base_ylims = []
                for ch_idx in range(3):
                    p99 = float(np.nanpercentile(np.abs(filtered_data[ch_idx]), 99.0))
                    base_ylims.append(p99 * 1.5)

                results.append({
                    'edf_path': edf_path,
                    'filtered_data': filtered_data,
                    'seizure_prob': seizure_prob,
                    'events': events,
                    'fs': fs,
                    'start_time': start_time,
                    'base_ylims': base_ylims,
                    'filename': fname,
                })
                del seizure_prob

            except Exception as e:
                self.error.emit(f"Error processing {fname}: {e}")
                continue

        self.progress.emit(100, "Done!")
        self.finished_preprocessing.emit(results)

    def _extract_events(self, pred_labels):
        events, i = [], 0
        while i < len(pred_labels):
            if pred_labels[i] == 1:
                start = i
                while i < len(pred_labels) and pred_labels[i] == 1:
                    i += 1
                if events and (start - events[-1]['end']) <= self.merge_gap:
                    events[-1]['end'] = float(i)
                    events[-1]['status'] = 'unconfirmed'
                else:
                    events.append({'start': float(start), 'end': float(i), 'status': 'unconfirmed'})
            else:
                i += 1
        return events

# ============================================================ Config Dialog
class ConfigDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Inference Setup")
        layout = QVBoxLayout(self)

        from PyQt5.QtWidgets import QRadioButton, QButtonGroup, QGroupBox
        
        # Channel Mode toggle
        ch_mode_box = QGroupBox("Channel Mode")
        ch_mode_row = QHBoxLayout(ch_mode_box)
        self.radio_3ch = QRadioButton("3 Channels (EEG1, EEG2, EMG)")
        self.radio_1ch = QRadioButton("1 Channel (EEG only)")
        self.radio_3ch.setChecked(True)
        ch_mode_row.addWidget(self.radio_3ch)
        ch_mode_row.addWidget(self.radio_1ch)
        layout.addWidget(ch_mode_box)
        self.radio_1ch.toggled.connect(self._toggle_ch_mode)

        # Mode toggle
        mode_box = QGroupBox("Input Mode")
        mode_row = QHBoxLayout(mode_box)
        self.radio_file   = QRadioButton("Single File")
        self.radio_folder = QRadioButton("Folder (recursive)")
        self.radio_folder_preproc = QRadioButton("Folder (Preprocessed)")
        self.radio_file.setChecked(True)
        mode_row.addWidget(self.radio_file)
        mode_row.addWidget(self.radio_folder)
        mode_row.addWidget(self.radio_folder_preproc)
        layout.addWidget(mode_box)
        self.radio_file.toggled.connect(self._toggle_mode)
        self.radio_folder_preproc.toggled.connect(self._toggle_mode_preproc)

        # Single file row
        self.file_label = QLabel("EDF File Path:")
        layout.addWidget(self.file_label)
        path_row = QHBoxLayout()
        self.file_input = QLineEdit()
        browse = QPushButton("Browse")
        browse.clicked.connect(self.browse_edf)
        path_row.addWidget(self.file_input)
        path_row.addWidget(browse)
        self.file_row_widget = QWidget(); self.file_row_widget.setLayout(path_row)
        layout.addWidget(self.file_row_widget)

        # Folder row (hidden initially)
        self.folder_label = QLabel("Folder Path:")
        layout.addWidget(self.folder_label)
        folder_row = QHBoxLayout()
        self.folder_input = QLineEdit("")
        browse_folder = QPushButton("Browse")
        browse_folder.clicked.connect(self.browse_folder)
        folder_row.addWidget(self.folder_input)
        folder_row.addWidget(browse_folder)
        self.folder_row_widget = QWidget(); self.folder_row_widget.setLayout(folder_row)
        layout.addWidget(self.folder_row_widget)
        self.folder_label.hide(); self.folder_row_widget.hide()

        # Model path
        layout.addWidget(QLabel("Model Path:"))
        m_row = QHBoxLayout()
        self.model_input = QLineEdit(os.path.join(app_dir(), "best_seizure_model_V2.pth"))
        m_browse = QPushButton("Browse")
        m_browse.clicked.connect(self.browse_model)
        m_row.addWidget(self.model_input)
        m_row.addWidget(m_browse)
        layout.addLayout(m_row)

        # Channel keywords
        layout.addWidget(QLabel("Channel Keywords:"))
        ch_layout = QHBoxLayout()
        self.lp_input  = QLineEdit("LP")
        self.rf_input  = QLineEdit("RF")
        self.emg_input = QLineEdit("EMG")
        self.lbl_lp = QLabel("EEG1 (LP):")
        self.lbl_rf = QLabel("EEG2 (RF):")
        self.lbl_emg = QLabel("EMG:")
        ch_layout.addWidget(self.lbl_lp); ch_layout.addWidget(self.lp_input)
        ch_layout.addWidget(self.lbl_rf); ch_layout.addWidget(self.rf_input)
        ch_layout.addWidget(self.lbl_emg);  ch_layout.addWidget(self.emg_input)
        layout.addLayout(ch_layout)

        # Threshold
        layout.addWidget(QLabel("Detection Threshold (0.0 – 1.0):"))
        self.thr_spin = QDoubleSpinBox()
        self.thr_spin.setRange(0.01, 1.0)
        self.thr_spin.setValue(0.5)
        self.thr_spin.setSingleStep(0.05)
        layout.addWidget(self.thr_spin)

        # Min Duration
        layout.addWidget(QLabel("Minimum Duration (s):"))
        self.min_len_spin = QSpinBox()
        self.min_len_spin.setRange(1, 60)
        self.min_len_spin.setValue(5)
        self.min_len_spin.setSingleStep(1)
        layout.addWidget(self.min_len_spin)

        # OK / Cancel
        buttons = QHBoxLayout()
        ok = QPushButton("Run Inference"); ok.clicked.connect(self.accept)
        cancel = QPushButton("Cancel");    cancel.clicked.connect(self.reject)
        buttons.addWidget(ok); buttons.addWidget(cancel)
        layout.addLayout(buttons)

    def _toggle_ch_mode(self):
        is_1ch = self.radio_1ch.isChecked()
        self.lbl_rf.setVisible(not is_1ch)
        self.rf_input.setVisible(not is_1ch)
        self.lbl_emg.setVisible(not is_1ch)
        self.emg_input.setVisible(not is_1ch)
        if is_1ch:
            self.lbl_lp.setText("EEG:")
            # If default LP was left, maybe set to EEG
            if self.lp_input.text() == "LP":
                self.lp_input.setText("EEG")
        else:
            self.lbl_lp.setText("EEG1 (LP):")
            if self.lp_input.text() == "EEG":
                self.lp_input.setText("LP")

    def _toggle_mode(self, file_mode):
        # Show file row only in single file mode
        is_file_mode = file_mode
        self.file_label.setVisible(is_file_mode)
        self.file_row_widget.setVisible(is_file_mode)
        # Show folder row in both folder modes (not in single file mode)
        folder_visible = not is_file_mode
        self.folder_label.setVisible(folder_visible)
        self.folder_row_widget.setVisible(folder_visible)

    def _toggle_mode_preproc(self, preproc_mode):
        # Same visibility as regular folder mode
        self.file_label.setVisible(False)
        self.file_row_widget.setVisible(False)
        self.folder_label.setVisible(preproc_mode)
        self.folder_row_widget.setVisible(preproc_mode)

    def browse_edf(self):
        p, _ = QFileDialog.getOpenFileName(self, "Select EDF File",
                                           "", "EDF Files (*.edf)")
        if p: self.file_input.setText(p)

    def browse_folder(self):
        p = QFileDialog.getExistingDirectory(self, "Select Folder",
                                             "")
        if p: self.folder_input.setText(p)

    def browse_model(self):
        p, _ = QFileDialog.getOpenFileName(self, "Select Model", "", "Model Files (*.pth)")
        if p: self.model_input.setText(p)

    def get_values(self):
        folder_mode = self.radio_folder.isChecked()
        folder_preproc_mode = self.radio_folder_preproc.isChecked()
        return {
            "is_1ch_mode" : self.radio_1ch.isChecked(),
            "folder_mode" : folder_mode,
            "folder_preproc_mode": folder_preproc_mode,
            "edf_path"    : self.file_input.text().strip().strip('"').strip("'"),
            "folder_path" : self.folder_input.text().strip().strip('"').strip("'"),
            "model_path"  : self.model_input.text().strip().strip('"').strip("'"),
            "threshold"   : self.thr_spin.value(),
            "min_len"     : self.min_len_spin.value(),
            "keywords"    : [self.lp_input.text().strip(),
                             self.rf_input.text().strip(),
                             self.emg_input.text().strip()],
        }

# ============================================================ Main Viewer
class MainViewer(QMainWindow):
    def __init__(self, edf_list, model_path, threshold, keywords, folder_mode=False,
                 preprocessed_data=None, folder_preproc_mode=False, min_len=5, is_1ch_mode=False):
        super().__init__()
        self.setWindowTitle("Seizure Event Validation")
        self.setGeometry(100, 100, 1280, 820)

        # File list state
        self.edf_list   = edf_list
        self.edf_idx    = 0
        self.edf_path   = edf_list[0]
        self.model_path = model_path
        self.threshold  = threshold
        self.merge_gap  = 30
        self.min_len    = min_len
        self.keywords   = keywords
        self.folder_mode = folder_mode
        self.folder_preproc_mode = folder_preproc_mode
        self.is_1ch_mode = is_1ch_mode

        # Preprocessed data cache (for folder preproc mode)
        self.preprocessed_data = preprocessed_data

        # Data state
        self.fs            = 0
        self.filtered_data = None
        self.start_time    = None
        self.events        = []
        self.current_event_idx = 0
        self.region_items  = []

        # View state — mirrors Event_labeler exactly
        self.context_s     = 30       # seconds shown each side of centre
        self.view_center_s = 30.0     # current centre (seconds into recording)
        self.step_s        = 10.0     # arrow-key step
        self.y_gain        = 1.0      # Y-axis zoom multiplier

        # Fixed-size window (set after loading)
        self.n_window_samples = 0
        self.time_axis        = None
        self.base_ylims       = []

        self._slider_from_code  = False
        self._region_updating   = False   # guard against recursive region sync

        self.setup_gui()
        self._install_shortcuts()
        
        if self.folder_preproc_mode and self.preprocessed_data:
            # Use preprocessed data directly
            self._load_preprocessed_file(0)
        else:
            self.run_inference_pipeline()

    # ---------------------------------------------------------------- GUI
    def setup_gui(self):
        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        # Global stylesheet to increase font size for interactables
        main_widget.setStyleSheet("""
            QPushButton, QSpinBox, QDoubleSpinBox, QLabel {
                font-size: 14px;
            }
        """)
        layout = QVBoxLayout(main_widget)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(6)

        # Info bar
        self.info_label = QLabel("Initializing…")
        self.info_label.setAlignment(Qt.AlignCenter)
        self.info_label.setStyleSheet("font-size: 14px; font-weight: bold;")
        layout.addWidget(self.info_label)

        # TP / FP Counters
        self.counter_label = QLabel("Confirmed (TP): 0   |   Rejected (FP): 0")
        self.counter_label.setAlignment(Qt.AlignCenter)
        self.counter_label.setStyleSheet("font-size: 13px; color: #444;")
        layout.addWidget(self.counter_label)

        # Persistent filename label — always visible
        self.filename_label = QLabel("")
        self.filename_label.setAlignment(Qt.AlignCenter)
        self.filename_label.setStyleSheet(
            "font-size: 12px; color: #555; padding: 2px 0;"
        )
        layout.addWidget(self.filename_label)

        # Three plots (same structure as Event_labeler)
        self.plot_container = QWidget()
        plots_layout = QVBoxLayout(self.plot_container)
        plots_layout.setContentsMargins(0, 0, 0, 0)
        plots_layout.setSpacing(4)

        self.plots  = []
        self.curves = []
        if self.is_1ch_mode:
            titles = ["EEG 1"]
        else:
            titles = ["EEG 1 (LP)", "EEG 2 (RF)", "EMG"]

        for title in titles:
            p = pg.PlotWidget(background='w')
            p.showGrid(x=True, alpha=0.1)
            p.setTitle(title)
            p.setXRange(-self.context_s, self.context_s, padding=0)
            c = p.plot([], [], pen=pg.mkPen(NAVY, width=1))
            region = pg.LinearRegionItem(values=[1e9, 1e9], movable=True, brush=GRAY_ALPHA)
            region.sigRegionChangeFinished.connect(self.on_region_changed)
            p.addItem(region)
            self.plots.append(p)
            self.curves.append(c)
            self.region_items.append(region)
            plots_layout.addWidget(p)

        layout.addWidget(self.plot_container, stretch=1)

        # Controls
        ctrl = QHBoxLayout()

        # Settings Group
        ctrl.addWidget(QLabel("Confidence Threshold:"))
        self.thr_spin = QDoubleSpinBox()
        self.thr_spin.setRange(0.01, 1.0)
        self.thr_spin.setSingleStep(0.05)
        self.thr_spin.setValue(self.threshold)
        self.thr_spin.valueChanged.connect(self.on_threshold_changed)
        ctrl.addWidget(self.thr_spin)
        ctrl.addSpacing(15)

        ctrl.addWidget(QLabel("Merge Gap (s):"))
        self.merge_spin = QSpinBox()
        self.merge_spin.setRange(0, 300)
        self.merge_spin.setSingleStep(1)
        self.merge_spin.setValue(self.merge_gap)
        self.merge_spin.valueChanged.connect(self.on_merge_gap_changed)
        ctrl.addWidget(self.merge_spin)
        ctrl.addSpacing(15)

        ctrl.addWidget(QLabel("Min Duration (s):"))
        self.min_len_spin = QSpinBox()
        self.min_len_spin.setRange(1, 60)
        self.min_len_spin.setSingleStep(1)
        self.min_len_spin.setValue(self.min_len)
        self.min_len_spin.valueChanged.connect(self.on_min_len_changed)
        ctrl.addWidget(self.min_len_spin)
        ctrl.addSpacing(15)

        ctrl.addWidget(QLabel("Y Gain:"))
        self.y_gain_spin = QDoubleSpinBox()
        self.y_gain_spin.setRange(0.1, 100.0)
        self.y_gain_spin.setSingleStep(0.1)
        self.y_gain_spin.setValue(1.0)
        self.y_gain_spin.setDecimals(1)
        self.y_gain_spin.setFixedWidth(70)
        self.y_gain_spin.valueChanged.connect(self.on_y_gain_changed)
        ctrl.addWidget(self.y_gain_spin)

        btn_reset_all = QPushButton("Reset All")
        btn_reset_all.clicked.connect(self.reset_view)
        ctrl.addSpacing(5)
        ctrl.addWidget(btn_reset_all)

        ctrl.addStretch()

        # Buttons Group
        self.btn_prev    = QPushButton("◀ Prev Event")
        self.btn_next    = QPushButton("Next Event ▶")
        self.btn_add     = QPushButton("Add (+)")
        self.btn_add.setStyleSheet("background-color: lightblue;")
        self.btn_confirm = QPushButton("Confirm (Y)")
        self.btn_confirm.setStyleSheet("background-color: lightgreen;")
        self.btn_reject  = QPushButton("Reject (N)")
        self.btn_reject.setStyleSheet("background-color: lightcoral;")
        self.btn_save    = QPushButton("Save Results")

        self.btn_prev.clicked.connect(self.prev_event)
        self.btn_next.clicked.connect(self.next_event)
        self.btn_add.clicked.connect(self.add_manual_event)
        self.btn_confirm.clicked.connect(lambda: self.set_status('confirmed'))
        self.btn_reject.clicked.connect(lambda: self.set_status('rejected'))
        self.btn_save.clicked.connect(self.save_results)

        for btn in [self.btn_prev, self.btn_add, self.btn_confirm, self.btn_reject,
                    self.btn_next, self.btn_save]:
            ctrl.addWidget(btn)
            ctrl.addSpacing(5)

        layout.addLayout(ctrl)

        # File navigation row
        file_nav = QHBoxLayout()
        self.file_label = QLabel("File 1 / 1")
        self.file_label.setStyleSheet("font-weight: bold; color: #333;")
        
        self.view_centre_label = QLabel("View centre: 00:00:00")
        self.view_centre_label.setStyleSheet("font-weight: normal; color: #555;")
        
        self.btn_prev_file = QPushButton("◀ Prev File")
        self.btn_next_file = QPushButton("Next File ▶")
        self.btn_prev_file.clicked.connect(self.prev_file)
        self.btn_next_file.clicked.connect(self.next_file)
        
        file_nav.addWidget(self.btn_prev_file)
        file_nav.addWidget(self.file_label)
        file_nav.addSpacing(20)
        file_nav.addWidget(self.view_centre_label, stretch=1)
        file_nav.addWidget(self.btn_next_file)

        # New File / New Folder button — eliminates need to relaunch
        self.btn_new = QPushButton("📂  New Folder" if self.folder_mode else "📄  New File")
        self.btn_new.clicked.connect(self.open_new_folder if self.folder_mode else self.open_new_file)
        file_nav.addWidget(self.btn_new)

        self.file_nav_widget = QWidget()
        self.file_nav_widget.setLayout(file_nav)
        layout.addWidget(self.file_nav_widget)
        # Always show — New File/Folder button is useful even in single-file mode
        self.file_nav_widget.setVisible(True)

        # Slider — scrubs the ENTIRE recording, just like Event_labeler
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setMinimum(0)
        self.slider.setMaximum(1000)        # updated after loading
        self.slider.setValue(0)
        self.slider.setTickPosition(QSlider.TicksBelow)
        self.slider.valueChanged.connect(self.slider_moved)
        layout.addWidget(self.slider)


    # ---------------------------------------------------------------- Keys (window-level shortcuts — work regardless of focus)
    def _install_shortcuts(self):
        from PyQt5.QtWidgets import QShortcut
        from PyQt5.QtGui    import QKeySequence
        QShortcut(QKeySequence(Qt.Key_Y),     self).activated.connect(lambda: self.set_status('confirmed'))
        QShortcut(QKeySequence(Qt.Key_N),     self).activated.connect(lambda: self.set_status('rejected'))
        QShortcut(QKeySequence(Qt.Key_Right), self).activated.connect(lambda: self.scroll_view(+self.step_s))
        QShortcut(QKeySequence(Qt.Key_Left),  self).activated.connect(lambda: self.scroll_view(-self.step_s))

    # ---------------------------------------------------------------- Y axis zoom
    def apply_ylims(self):
        """Apply base_ylims divided by y_gain to all plots."""
        if not self.base_ylims:
            return
        for i in range(len(self.plots)):
            half = self.base_ylims[i] / self.y_gain
            self.plots[i].setYRange(-half, half, padding=0)

    def on_y_gain_changed(self, value):
        self.y_gain = value
        self.apply_ylims()

    def reset_ylims(self):
        self.y_gain = 1.0
        self.y_gain_spin.blockSignals(True)
        self.y_gain_spin.setValue(1.0)
        self.y_gain_spin.blockSignals(False)
        self.apply_ylims()

    def reset_view(self):
        self.reset_ylims()
        for p in self.plots:
            p.setXRange(-self.context_s, self.context_s, padding=0)

    # ---------------------------------------------------------------- Manual boundary editing
    def on_region_changed(self, region):
        """Called when user drags a region edge. Updates event bounds and syncs all channels."""
        if self._region_updating or not self.events:
            return
        if self.current_event_idx >= len(self.events):
            return

        # Convert relative region back to absolute seconds
        r0, r1 = region.getRegion()
        new_start = self.view_center_s + r0
        new_end   = self.view_center_s + r1

        # Clamp to recording bounds
        total_s = self.filtered_data.shape[1] / self.fs if self.filtered_data is not None else 1e9
        new_start = float(np.clip(new_start, 0, total_s))
        new_end   = float(np.clip(new_end,   0, total_s))
        if new_end <= new_start:
            return   # invalid drag, ignore

        # Store updated bounds
        ev = self.events[self.current_event_idx]
        ev['start'] = new_start
        ev['end']   = new_end

        # Sync the other two channel regions without retriggering this handler
        self._region_updating = True
        for r in self.region_items:
            if r is not region:
                r.setRegion([r0, r1])
        self._region_updating = False

        self.update_info_label()

    # ---------------------------------------------------------------- Settings
    def on_threshold_changed(self, value):
        self.threshold = value
        self.recompute_events()

    def on_merge_gap_changed(self, value):
        self.merge_gap = value
        self.recompute_events()

    def on_min_len_changed(self, value):
        self.min_len = value
        self.recompute_events()

    def recompute_events(self):
        if not hasattr(self, 'seizure_prob'):
            return
        pred = (self.seizure_prob > self.threshold).astype(int)
        pred = ensure_duration_filter(pred, min_len=self.min_len)
        self.events = self.extract_events(pred)
        self.current_event_idx = 0
        if not self.events:
            self.info_label.setText(f"No events found.")
            for r in self.region_items:
                r.setRegion([1e9, 1e9])
            self.update_info_label()
        else:
            self.jump_to_event(0)

    # ---------------------------------------------------------------- Inference
    def run_inference_pipeline(self):
        progress = QProgressDialog("Loading and filtering data…", "Cancel", 0, 100, self)
        progress.setWindowModality(Qt.WindowModal)
        progress.show()
        QApplication.processEvents()

        # 1. Load EDF
        try:
            raw = mne.io.read_raw_edf(self.edf_path, preload=True, verbose=False)
            self.fs         = int(raw.info['sfreq'])
            self.start_time = raw.info.get('meas_date', None)
            ch_names = raw.ch_names
            if self.is_1ch_mode:
                eeg_kw = self.keywords[0]
                eeg_ch = next((ch for ch in ch_names if eeg_kw in ch), None)
                if not eeg_ch:
                    raise ValueError(f"Missing {eeg_kw}. Found: {ch_names}")
                eeg_data = raw.get_data(picks=eeg_ch)[0]
                emg_data = np.zeros_like(eeg_data)
                data = np.vstack([eeg_data, eeg_data, emg_data])
            else:
                lp_kw, rf_kw, emg_kw = self.keywords
                lp_ch  = next((ch for ch in ch_names if lp_kw  in ch), None)
                rf_ch  = next((ch for ch in ch_names if rf_kw  in ch), None)
                emg_ch = next((ch for ch in ch_names if emg_kw in ch), None)
                if not all([lp_ch, rf_ch, emg_ch]):
                    raise ValueError(f"Missing {lp_kw}/{rf_kw}/{emg_kw}. Found: {ch_names}")
                # Extract channels individually to guarantee order: [LP, RF, EMG]
                # (mne.get_data with a list of picks can sometimes return them in the original file order)
                data = np.vstack([
                    raw.get_data(picks=lp_ch)[0],
                    raw.get_data(picks=rf_ch)[0],
                    raw.get_data(picks=emg_ch)[0]
                ])
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to load EDF:\n{e}")
            progress.close(); return

        progress.setValue(20)
        progress.setLabelText("Filtering signals…")
        QApplication.processEvents()

        # 2. Bandpass filter
        from scipy.signal import resample_poly
        processed_full        = []
        processed_downsampled = []
        target_fs = 128

        for c in range(data.shape[0]):
            ch_data = data[c] * 1e6  # Scale to microvolts for display
            
            if c < 2:
                # EEG: 0.5-30 Hz for both display and model
                ch_filt_disp  = bandpass_filter(ch_data, 0.5, 30, self.fs)
                ch_filt_model = ch_filt_disp
            else:
                # EMG: 10-250 Hz for visual clarity, 5-50 Hz for the model (as trained)
                ch_filt_disp  = bandpass_filter(ch_data, 10, min(250, self.fs/2 - 1), self.fs)
                ch_filt_model = bandpass_filter(ch_data, 5, 50, self.fs)

            processed_full.append(finite_copy(ch_filt_disp))
            ch_res = resample_poly(ch_filt_model, up=target_fs, down=self.fs) \
                     if self.fs != target_fs else ch_filt_model.copy()
            processed_downsampled.append(normalize(ch_res))

        self.filtered_data = np.stack(processed_full, axis=0).astype(np.float32)  # [3, N]

        progress.setValue(50)
        progress.setLabelText("Running inference…")
        QApplication.processEvents()

        # 3. Model inference
        model_input = np.stack(processed_downsampled, axis=0)
        n_epochs    = model_input.shape[1] // target_fs
        model_input = model_input[:, :n_epochs * target_fs]
        model_input = model_input.reshape(3, n_epochs, target_fs).transpose(1, 0, 2)

        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model  = SeizureClassifier(in_channels=3, samples_per_epoch=target_fs,
                                   d_model=256, nhead=8, num_layers=4)
        if os.path.exists(self.model_path):
            model.load_state_dict(torch.load(self.model_path, map_location=device))
        model.to(device).eval()

        avg_probs         = sliding_window_inference(model, model_input, device=device)
        self.seizure_prob = avg_probs[:, 1]

        progress.setValue(80)
        progress.setLabelText("Extracting events…")
        QApplication.processEvents()

        # 4. Threshold & events
        pred = (self.seizure_prob > self.threshold).astype(int)
        pred = ensure_duration_filter(pred, min_len=self.min_len)
        self.events = self.extract_events(pred)

        # 5. Fixed time axis  ← KEY: same length every plot_view() call
        n_win = int(2 * self.context_s * self.fs)
        self.n_window_samples = n_win
        self.time_axis = np.linspace(-self.context_s, self.context_s, n_win,
                                     endpoint=False, dtype=np.float32)

        # Pre-compute Y ranges from whole recording and store as base
        self.base_ylims = []
        for i in range(3):
            p99 = float(np.nanpercentile(np.abs(self.filtered_data[i]), 99.0))
            self.base_ylims.append(p99 * 1.5)
        self.apply_ylims()

        # Calibrate slider to full recording
        total_s = self.filtered_data.shape[1] / self.fs
        self.slider.setMaximum(int(total_s))
        self.view_center_s = self.context_s   # start near the beginning

        # Update file nav bar
        n_files = len(self.edf_list)
        self.file_label.setText(
            f"File {self.edf_idx + 1} / {n_files}:  {os.path.basename(self.edf_path)}"
        )
        self.btn_prev_file.setEnabled(self.edf_idx > 0)
        self.btn_next_file.setEnabled(self.edf_idx < n_files - 1)

        # Always-visible filename indicator
        fname = os.path.basename(self.edf_path)
        self.filename_label.setText(f"📄  {fname}")
        self.setWindowTitle(f"Seizure Validation — {fname}")

        progress.setValue(100)
        progress.close()

        if not self.events:
            QMessageBox.information(self, "No Seizures",
                                    f"No seizures detected above threshold {self.threshold}.")
            self.info_label.setText("No events detected.")
            self.plot_view()
        else:
            self.jump_to_event(0)

    # ---------------------------------------------------------------- Extract
    def extract_events(self, pred_labels):
        events, i = [], 0
        while i < len(pred_labels):
            if pred_labels[i] == 1:
                start = i
                while i < len(pred_labels) and pred_labels[i] == 1:
                    i += 1
                
                # Check for merging with previous event
                if events and (start - events[-1]['end']) <= self.merge_gap:
                    events[-1]['end'] = float(i)
                    events[-1]['status'] = 'unconfirmed' # reset status if merged
                else:
                    events.append({'start': float(start), 'end': float(i), 'status': 'unconfirmed'})
            else:
                i += 1
        return events

    # ---------------------------------------------------------------- HOT PATH — matches Event_labeler's plot_epoch()
    def plot_view(self):
        if self.filtered_data is None:
            return

        total_s = self.filtered_data.shape[1] / self.fs
        self.view_center_s = float(np.clip(self.view_center_s,
                                           self.context_s,
                                           total_s - self.context_s))

        center_idx = int(self.view_center_s * self.fs)
        half       = self.n_window_samples // 2
        s_idx      = center_idx - half
        e_idx      = center_idx + half

        pad_before = max(0, -s_idx)
        pad_after  = max(0, e_idx - self.filtered_data.shape[1])
        s_idx      = max(0, s_idx)
        e_idx      = min(self.filtered_data.shape[1], e_idx)

        for i in range(len(self.plots)):
            seg = self.filtered_data[i, s_idx:e_idx]
            if pad_before > 0 or pad_after > 0:
                seg = np.pad(seg, (pad_before, pad_after), mode='constant')
            self.curves[i].setData(x=self.time_axis[:len(seg)], y=seg)

        # Position highlight region relative to current view centre
        if self.events and self.current_event_idx < len(self.events):
            ev      = self.events[self.current_event_idx]
            r_start = ev['start'] - self.view_center_s
            r_end   = ev['end']   - self.view_center_s
            color_map = {'unconfirmed': GRAY_ALPHA,
                         'confirmed':   GREEN_ALPHA,
                         'rejected':    RED_ALPHA}
            brush = color_map[ev['status']]
            for region in self.region_items:
                region.setRegion([r_start, r_end])
                region.setBrush(brush)
        else:
            for region in self.region_items:
                region.setRegion([1e9, 1e9])    # off-screen ≡ invisible

        # Sync slider without triggering slider_moved
        self._slider_from_code = True
        self.slider.setValue(int(self.view_center_s))
        self._slider_from_code = False

        self.update_info_label()

    # ---------------------------------------------------------------- Scroll
    def scroll_view(self, delta_s):
        total_s = self.filtered_data.shape[1] / self.fs
        self.view_center_s = float(np.clip(self.view_center_s + delta_s,
                                           self.context_s,
                                           total_s - self.context_s))
        self.plot_view()

    def slider_moved(self, value):
        if self._slider_from_code:
            return
        self.view_center_s = float(value)
        self.plot_view()

    # ---------------------------------------------------------------- Event nav
    def add_manual_event(self):
        if self.filtered_data is None: return
        start = max(0, self.view_center_s - 5)
        end = start + 10
        total_s = self.filtered_data.shape[1] / self.fs
        end = min(end, total_s)
        
        new_ev = {'start': float(start), 'end': float(end), 'status': 'unconfirmed'}
        self.events.append(new_ev)
        self.events.sort(key=lambda e: e['start'])
        self.current_event_idx = self.events.index(new_ev)
        self.plot_view()

    def jump_to_event(self, idx):
        self.current_event_idx = idx
        ev = self.events[idx]
        self.view_center_s = (ev['start'] + ev['end']) / 2.0
        self.plot_view()

    def prev_event(self):
        if self.current_event_idx > 0:
            self.jump_to_event(self.current_event_idx - 1)

    def next_event(self):
        if self.current_event_idx < len(self.events) - 1:
            self.jump_to_event(self.current_event_idx + 1)

    # ---------------------------------------------------------------- File nav (preprocessed mode)
    def _load_preprocessed_file(self, idx):
        """Load a file from preprocessed data cache (for folder preproc mode)."""
        self.edf_idx  = idx
        data = self.preprocessed_data[idx]
        self.edf_path = data['edf_path']
        self.fs = data['fs']
        self.start_time = data['start_time']
        self.filtered_data = data['filtered_data']
        self.events = data['events']
        self.base_ylims = data['base_ylims']

        # Compute time axis
        n_win = int(2 * self.context_s * self.fs)
        self.n_window_samples = n_win
        self.time_axis = np.linspace(-self.context_s, self.context_s, n_win,
                                     endpoint=False, dtype=np.float32)
        
        self.current_event_idx = 0
        self.view_center_s = self.context_s
        
        # Update file nav label
        n_files = len(self.edf_list)
        self.file_label.setText(
            f"File {idx + 1} / {n_files}:  {os.path.basename(self.edf_path)}"
        )
        self.btn_prev_file.setEnabled(idx > 0)
        self.btn_next_file.setEnabled(idx < n_files - 1)
        
        # Update UI
        self.apply_ylims()
        total_s = self.filtered_data.shape[1] / self.fs
        self.slider.setMaximum(int(total_s))
        
        fname = os.path.basename(self.edf_path)
        self.filename_label.setText(f"📄  {fname}")
        self.setWindowTitle(f"Seizure Validation — {fname}")
        
        self.info_label.setText(f"Ready: {fname}")
        
        if not self.events:
            self.info_label.setText("No events detected.")
            self.plot_view()
        else:
            self.jump_to_event(0)

    # ---------------------------------------------------------------- File nav (regular mode)
    def load_file(self, idx):
        """Reset all state and run the pipeline on edf_list[idx]."""
        self.edf_idx  = idx
        self.edf_path = self.edf_list[idx]

        # Reset data state
        self.filtered_data    = None
        self.events           = []
        self.current_event_idx = 0
        self.base_ylims       = []
        self.view_center_s    = self.context_s
        if hasattr(self, 'seizure_prob'):
            del self.seizure_prob

        # Clear plots
        for c in self.curves:
            c.setData([], [])
        for r in self.region_items:
            r.setRegion([1e9, 1e9])

        # Update file nav label
        n_files = len(self.edf_list)
        self.file_label.setText(
            f"File {idx + 1} / {n_files}:  {os.path.basename(self.edf_path)}"
        )
        self.btn_prev_file.setEnabled(idx > 0)
        self.btn_next_file.setEnabled(idx < n_files - 1)

        # Reset Y gain spinbox
        self.y_gain = 1.0
        self.y_gain_spin.blockSignals(True)
        self.y_gain_spin.setValue(1.0)
        self.y_gain_spin.blockSignals(False)

        self.info_label.setText(f"Loading {os.path.basename(self.edf_path)}…")
        QApplication.processEvents()
        self.run_inference_pipeline()

    def prev_file(self):
        if self.edf_idx > 0:
            if self.folder_preproc_mode:
                self.save_results()
                self._load_preprocessed_file(self.edf_idx - 1)
            else:
                self.load_file(self.edf_idx - 1)

    def next_file(self):
        if self.edf_idx < len(self.edf_list) - 1:
            self.save_results()
            if self.folder_preproc_mode:
                self._load_preprocessed_file(self.edf_idx + 1)
            else:
                self.load_file(self.edf_idx + 1)

    def open_new_file(self):
        """Open a file picker and load the chosen EDF without relaunching."""
        self.save_results()
        p, _ = QFileDialog.getOpenFileName(self, "Select EDF File",
                                           os.path.dirname(self.edf_path),
                                           "EDF Files (*.edf)")
        if not p or not os.path.exists(p):
            return
        self.edf_list = [p]
        self.load_file(0)

    def open_new_folder(self):
        """Open a folder picker, rescan for EDFs, load first file."""
        self.save_results()
        import glob
        p = QFileDialog.getExistingDirectory(self, "Select Folder",
                                             os.path.dirname(self.edf_path))
        if not p or not os.path.isdir(p):
            return
        edf_list = sorted(glob.glob(os.path.join(p, '**', '*.edf'), recursive=True))
        if not edf_list:
            QMessageBox.warning(self, "No EDFs", f"No EDF files found in:\n{p}")
            return
        self.edf_list = edf_list
        # Update Prev/Next File visibility
        self.file_nav_widget.setVisible(True)
        self.load_file(0)

    # ---------------------------------------------------------------- Status
    def set_status(self, status):
        if not self.events: return
        self.events[self.current_event_idx]['status'] = status
        self.plot_view()
        self.next_event()   # always advance after confirm or reject

    def update_info_label(self):
        n = len(self.events)
        
        tp = sum(1 for e in self.events if e['status'] == 'confirmed')
        fp = sum(1 for e in self.events if e['status'] == 'rejected')
        self.counter_label.setText(f"Confirmed (TP): {tp}   |   Rejected (FP): {fp}")

        # Always update view centre timestamp
        if self.start_time is not None:
            try:
                vc = self.start_time + timedelta(seconds=int(self.view_center_s))
                self.view_centre_label.setText(f"View centre: {vc.strftime('%H:%M:%S')}")
            except Exception:
                self.view_centre_label.setText(f"View centre: {self.view_center_s:.1f}s")
        else:
            self.view_centre_label.setText(f"View centre: {self.view_center_s:.1f}s")

        if n == 0:
            self.info_label.setText("No events detected.")
            return

        if self.current_event_idx >= n:
            return
        ev = self.events[self.current_event_idx]

        if self.start_time is not None:
            try:
                rs = self.start_time + timedelta(seconds=int(ev['start']))
                re = self.start_time + timedelta(seconds=int(ev['end']))
                t_str = f"{rs.strftime('%H:%M:%S')} → {re.strftime('%H:%M:%S')}"
            except Exception:
                t_str = f"{ev['start']}s → {ev['end']}s"
        else:
            t_str = f"{ev['start']}s → {ev['end']}s"

        fname = os.path.basename(self.edf_path)
        n_files = len(self.edf_list)
        file_str = f"[{self.edf_idx + 1}/{n_files}] {fname}  |  " if n_files > 1 else ""

        self.info_label.setText(
            f"{file_str}Event {self.current_event_idx + 1}/{n}  |  "
            f"{t_str}  |  {ev['status'].upper()}"
        )

    # ---------------------------------------------------------------- Save
    def save_results(self):
        confirmed = [e for e in self.events if e['status'] == 'confirmed']

        n_sz = len(confirmed)

        # Build one cell-like entry per seizure.
        # scipy.io stores object arrays as MATLAB cell arrays.
        eeg1_cells      = np.empty(n_sz, dtype=object)
        eeg2_cells      = np.empty(n_sz, dtype=object)
        emg_cells       = np.empty(n_sz, dtype=object)
        start_s_arr     = np.zeros(n_sz)
        end_s_arr       = np.zeros(n_sz)
        duration_s_arr  = np.zeros(n_sz)
        clock_time_arr  = np.empty(n_sz, dtype=object)

        for i, ev in enumerate(confirmed):
            s_idx = int(ev['start'] * self.fs)
            e_idx = int(ev['end']   * self.fs)
            # Clamp to valid range
            s_idx = max(0, min(s_idx, self.filtered_data.shape[1]))
            e_idx = max(0, min(e_idx, self.filtered_data.shape[1]))

            eeg1_cells[i] = self.filtered_data[0, s_idx:e_idx].copy()
            eeg2_cells[i] = self.filtered_data[1, s_idx:e_idx].copy()
            emg_cells[i]  = self.filtered_data[2, s_idx:e_idx].copy()

            start_s_arr[i]    = ev['start']
            end_s_arr[i]      = ev['end']
            duration_s_arr[i] = ev['end'] - ev['start']

            if self.start_time is not None:
                try:
                    rs = self.start_time + timedelta(seconds=int(ev['start']))
                    clock_time_arr[i] = rs.strftime('%Y-%m-%d %H:%M:%S')
                except Exception:
                    clock_time_arr[i] = "Unknown"
            else:
                clock_time_arr[i] = f"{ev['start']:.1f}s"

        out_dict = {
            'eeg1'        : eeg1_cells,
            'eeg2'        : eeg2_cells,
            'emg'         : emg_cells,
            'start_s'     : start_s_arr,
            'end_s'       : end_s_arr,
            'duration_s'  : duration_s_arr,
            'clock_time'  : clock_time_arr,
            'num_seizures': n_sz,
            'sampling_rate': self.fs,
            'source_file' : os.path.abspath(self.edf_path),
        }

        base     = os.path.splitext(os.path.basename(self.edf_path))[0]
        out_path = os.path.join(os.path.dirname(self.edf_path),
                                f"{base}_Confirmed_Seizures.mat")
        sio.savemat(out_path, out_dict)
        QMessageBox.information(self, "Saved",
                                f"Saved {n_sz} seizure(s) to:\n{out_path}")


# ============================================================ Entry point
if __name__ == "__main__":
    import glob
    if hasattr(Qt, 'AA_EnableHighDpiScaling'):
        QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    if hasattr(Qt, 'AA_UseHighDpiPixmaps'):
        QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)
    app = QApplication(sys.argv)

    dialog = ConfigDialog()
    if dialog.exec_() != QDialog.Accepted:
        sys.exit(0)

    vals = dialog.get_values()

    # Handle folder preproc mode separately
    if vals.get('folder_preproc_mode'):
        folder = vals['folder_path']
        if not os.path.isdir(folder):
            QMessageBox.critical(None, "Error", f"Invalid folder: {folder}")
            sys.exit(1)
        edf_list = sorted(glob.glob(os.path.join(folder, '**', '*.edf'), recursive=True))
        if not edf_list:
            QMessageBox.critical(None, "Error", f"No EDF files found in:\n{folder}")
            sys.exit(1)
        
        # Show preprocessing dialog
        progress = QProgressDialog("Preprocessing files...", "Cancel", 0, 100, None)
        progress.setWindowModality(Qt.WindowModal)
        progress.setWindowTitle("Preprocessing")
        progress.show()
        
        def on_progress(percent, status):
            progress.setValue(percent)
            progress.setLabelText(status)
            QApplication.processEvents()
        
        def on_error(err_msg):
            QMessageBox.critical(None, "Preprocessing Error", err_msg)
            app.quit()
        
        def on_finished(preprocessed_data):
            progress.close()
            if not preprocessed_data:
                QMessageBox.critical(None, "Error", "No files were successfully preprocessed.")
                app.quit()
                return
            viewer = MainViewer(edf_list, vals['model_path'], vals['threshold'],
                                vals['keywords'], folder_mode=False,
                                preprocessed_data=preprocessed_data,
                                folder_preproc_mode=True, min_len=vals['min_len'], is_1ch_mode=vals['is_1ch_mode'])
            viewer.show()
        
        worker = PreprocessingWorker(edf_list, vals['model_path'], vals['keywords'],
                                      vals['threshold'], merge_gap=30, min_len=vals['min_len'], is_1ch_mode=vals['is_1ch_mode'])
        worker.progress.connect(on_progress)
        worker.error.connect(on_error)
        worker.finished_preprocessing.connect(on_finished)
        progress.canceled.connect(worker.cancel)
        worker.start()
        sys.exit(app.exec_())
    
    elif vals['folder_mode']:
        folder = vals['folder_path']
        if not os.path.isdir(folder):
            QMessageBox.critical(None, "Error", f"Invalid folder: {folder}")
            sys.exit(1)
        edf_list = sorted(glob.glob(os.path.join(folder, '**', '*.edf'), recursive=True))
        if not edf_list:
            QMessageBox.critical(None, "Error", f"No EDF files found in:\n{folder}")
            sys.exit(1)
        viewer = MainViewer(edf_list, vals['model_path'], vals['threshold'],
                            vals['keywords'], folder_mode=True, min_len=vals['min_len'], is_1ch_mode=vals['is_1ch_mode'])
        viewer.show()
        sys.exit(app.exec_())
    else:
        edf_path = vals['edf_path']
        if not os.path.exists(edf_path):
            QMessageBox.critical(None, "Error", "Invalid EDF path.")
            sys.exit(1)
        edf_list = [edf_path]
        viewer = MainViewer(edf_list, vals['model_path'], vals['threshold'],
                            vals['keywords'], folder_mode=False, min_len=vals['min_len'], is_1ch_mode=vals['is_1ch_mode'])
        viewer.show()
        sys.exit(app.exec_())
