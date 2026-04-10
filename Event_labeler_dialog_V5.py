import sys
import numpy as np
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QVBoxLayout, QWidget, QPushButton, QLabel, QHBoxLayout,
    QFileDialog, QDialog, QLineEdit, QSpinBox, QMessageBox, QSlider
)
from PyQt5.QtCore import Qt, QTimer
import pyqtgraph as pg

import mne
from scipy.io import savemat, loadmat
from scipy.signal import butter, sosfiltfilt
import os
from datetime import timedelta

pg.setConfigOption('background', 'w')   # white canvas
pg.setConfigOption('foreground', 'k')   # black axes/ticks/labels (no gray)
NAVY = pg.mkColor('#1f77b4')                      # navy blue

# ---------------- IO & DSP ----------------

def load_edf(file_path):
    try:
        # Keep compatible with older MNE (no dtype kwarg here)
        raw = mne.io.read_raw_edf(file_path, preload=True, verbose=False)
        return raw
    except Exception as e:
        print(f"Error loading EDF file: {e}")
        return None

def apply_filter(data, sampling_rate, lowcut=0.5, highcut=30):
    """Bandpass filter with safety clamps and finite cleanup, returns float32."""
    fs = float(sampling_rate)

    # Safety rails for extremes and Nyquist proximity
    lowcut = max(float(lowcut), 0.01)
    highcut = float(highcut)
    # keep highcut comfortably below Nyquist for stability across devices
    highcut = min(highcut, 0.45 * fs)

    # Normalize
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq

    # Ensure valid band
    eps = 1e-6
    if not (eps < low < high < 1 - eps):
        # If invalid, return a finite-cleaned copy to avoid exploding ranges
        out = np.nan_to_num(data.astype(np.float32, copy=True), nan=0.0, posinf=0.0, neginf=0.0)
        return out

    sos = butter(N=4, Wn=[low, high], btype='band', output='sos')
    filt = sosfiltfilt(sos, data)

    # Clean non-finite and cast
    filt = np.nan_to_num(filt, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False)
    return filt

def finite_copy(arr):
    """Return a float32 array with NaN/Inf replaced by 0."""
    a = arr.astype(np.float32, copy=False)
    return np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)

# ---------------- Main App ----------------

class EEGViewerApp(QMainWindow):
    def __init__(self, config):
        super().__init__()

        self.key_timer = QTimer()
        self.key_timer.setInterval(20)  # your original repeat rate
        self.key_timer.timeout.connect(self.repeat_action)
        self.current_action = None

        self.setWindowTitle("EEG Epoch Viewer (PyQtGraph)")
        self.setGeometry(100, 100, 1000, 700)

        # Config
        self.edf_file_path    = config['file_path']
        self.num_eeg_channels = config['num_eeg_channels']
        self.channel_keywords = config['keywords']
        self.epoch_length_sec = config['epoch_length']

        self.raw = None
        self.labels = None
        self.current_epoch = 0
        self.channel_names = None
        self.auto_scroll_active = False

        # Plotting handles
        self.lp_plot = None
        self.rf_plot = None
        self.emg_plot = None
        self.lp_curve = None
        self.rf_curve = None
        self.emg_curve = None

        self.setup_gui()
        self.load_edf_file()

    # ---------- GUI ----------
    def setup_gui(self):
        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        layout = QVBoxLayout(main_widget)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(6)

        self.filename_label = QLabel("No EDF file loaded")
        self.filename_label.setAlignment(Qt.AlignCenter)
        self.filename_label.setStyleSheet("font-size: 16px; font-weight: bold;")
        layout.addWidget(self.filename_label)

        # Three waveform plots (LP, optional RF, EMG)
        self.plot_container = QWidget()
        plots_layout = QVBoxLayout(self.plot_container)
        plots_layout.setContentsMargins(0, 0, 0, 0)
        plots_layout.setSpacing(4)

        self.lp_plot = pg.PlotWidget(background='w')
        # self.lp_plot.showGrid(x=True, y=True, alpha=0.2)
        self.lp_plot.showGrid(x=True, alpha=0.1)
        self.lp_plot.setTitle("EEG Channel 1")
        self.lp_curve = self.lp_plot.plot([], [], pen=pg.mkPen(NAVY,width=1))
        plots_layout.addWidget(self.lp_plot)

        if self.num_eeg_channels == 2:
            self.rf_plot = pg.PlotWidget(background='w')
            # self.rf_plot.showGrid(x=True, y=True, alpha=0.2)
            self.rf_plot.showGrid(x=True, alpha=0.1)
            self.rf_plot.setTitle("EEG Channel 2")
            self.rf_curve = self.rf_plot.plot([], [], pen=pg.mkPen(NAVY,width=1))
            plots_layout.addWidget(self.rf_plot)

        self.emg_plot = pg.PlotWidget(background='w')
        # self.emg_plot.showGrid(x=True, y=True, alpha=0.2)
        self.emg_plot.showGrid(x=True, alpha=0.1)
        self.emg_plot.setTitle("EMG Channel")
        self.emg_curve = self.emg_plot.plot([], [], pen=pg.mkPen(NAVY,width=1))
        plots_layout.addWidget(self.emg_plot)

        layout.addWidget(self.plot_container, stretch=1)

        # Label display with colored box
        self.label_display = QLabel("Label: Unlabeled")
        self.label_box = QLabel()
        self.label_box.setFixedSize(150, 40)
        self.label_box.setAlignment(Qt.AlignCenter)
        self.label_box.setStyleSheet(
            "background-color: white; border: 2px solid black; font-size: 16px; font-weight: bold;"
        )
        label_layout = QHBoxLayout()
        label_layout.addWidget(self.label_display)
        label_layout.addWidget(self.label_box)
        layout.addLayout(label_layout)

        # Buttons
        btns = QHBoxLayout()

        self.not_seizure_button = QPushButton("Not Seizure (0)")
        self.not_seizure_button.clicked.connect(lambda: self.label_epoch(0))
        self.not_seizure_button.setEnabled(False)
        btns.addWidget(self.not_seizure_button)

        self.seizure_button = QPushButton("Seizure (1)")
        self.seizure_button.clicked.connect(lambda: self.label_epoch(1))
        self.seizure_button.setEnabled(False)
        btns.addWidget(self.seizure_button)

        self.prev_button = QPushButton("Previous (←)")
        self.prev_button.clicked.connect(self.previous_epoch)
        self.prev_button.setEnabled(False)
        btns.addWidget(self.prev_button)

        self.next_button = QPushButton("Next (→)")
        self.next_button.clicked.connect(self.next_epoch)
        self.next_button.setEnabled(False)
        btns.addWidget(self.next_button)

        self.save_button = QPushButton("Save Labels")
        self.save_button.clicked.connect(self.save_labels)
        self.save_button.setEnabled(False)
        btns.addWidget(self.save_button)

        layout.addLayout(btns)

        # Epoch slider
        self.epoch_slider = QSlider(Qt.Horizontal)
        self.epoch_slider.setMinimum(0)
        self.epoch_slider.setMaximum(0)
        self.epoch_slider.setTickPosition(QSlider.TicksBelow)
        self.epoch_slider.setTickInterval(1)
        self.epoch_slider.valueChanged.connect(self.slider_moved)
        layout.addWidget(self.epoch_slider)

    # ---------- Data prep ----------
    def compute_ylim(self, signal):
        """Robust ±p99 with finite-only data and sane clamps."""
        sig = np.asarray(signal, dtype=np.float32)
        sig = sig[np.isfinite(sig)]
        if sig.size == 0:
            return (-1.0, 1.0)

        p99 = float(np.nanpercentile(np.abs(sig), 99.0))
        # soft-clip to avoid pathological axes
        p99 = np.clip(p99, 1e-6, 1e6)  # µV
        low, high = (-1.3 * p99, 1.3 * p99)
        if not np.isfinite(low) or not np.isfinite(high) or high <= low:
            return (-1.0, 1.0)
        return (low, high)

    def add_epoch_markers(self, plot_widget):
        # vertical lines at 0s and 1s (epoch window)
        # line0 = pg.InfiniteLine(pos=0, angle=90, pen=pg.mkPen('r', width=1))
        # line1 = pg.InfiniteLine(pos=1, angle=90, pen=pg.mkPen('r', width=1))
        # plot_widget.addItem(line0)
        # plot_widget.addItem(line1)
        dotted_red = pg.mkPen('r', width=2, style=Qt.DotLine)
        plot_widget.addItem(pg.InfiniteLine(pos=0, angle=90, pen=dotted_red))
        plot_widget.addItem(pg.InfiniteLine(pos=self.epoch_length_sec, angle=90, pen=dotted_red))

    def load_edf_file(self):
        file_path = self.edf_file_path
        self.edf_file_path = file_path
        self.filename_label.setText(os.path.basename(file_path))

        self.raw = load_edf(file_path)
        if self.raw is None:
            return

        # Channels and meta
        self.channel_names = self.raw.info['ch_names']
        self.start_time = self.raw.info.get('meas_date', None)
        self.sampling_rate = float(self.raw.info['sfreq'])

        # Find EEG channels by keywords
        self.eeg_channels = []
        for i in range(self.num_eeg_channels):
            keyword = self.channel_keywords[i]
            match = next((name for name in self.channel_names if keyword in name), None)
            if match:
                self.eeg_channels.append(match)
            else:
                QMessageBox.critical(self, "Channel Error", f"Could not find EEG channel with keyword: {keyword}")
                return

        emg_keyword = self.channel_keywords[-1]
        self.emg_channel = next((name for name in self.channel_names if emg_keyword in name), None)
        if not self.emg_channel:
            QMessageBox.critical(self, "Channel Error", f"Could not find EMG channel with keyword: {emg_keyword}")
            return

        # Pull data and cast to float32, scale to µV and sanitize
        eeg_data_list = []
        for ch in self.eeg_channels:
            sig = self.raw.get_data(picks=ch)[0].astype(np.float32, copy=False)
            sig *= np.float32(1e6)  # microvolts
            eeg_data_list.append(finite_copy(sig))

        emg_data = self.raw.get_data(picks=self.emg_channel)[0].astype(np.float32, copy=False)
        emg_data *= np.float32(1e6)
        emg_data = finite_copy(emg_data)

        # Filter full signals (with safety clamps), keep float32 & finite
        eeg_filtered = [apply_filter(sig, self.sampling_rate, lowcut=0.5, highcut=30) for sig in eeg_data_list]
        emg_filtered = apply_filter(emg_data, self.sampling_rate, lowcut=10, highcut=250)

        # Stack as float32 (EEG1, [EEG2], EMG)
        self.filtered_data = np.vstack(eeg_filtered + [emg_filtered]).astype(np.float32, copy=False)

        # Build time axis (12s context + epoch)
        context_sec = 12.0
        epoch_sec = float(self.epoch_length_sec)
        total_sec = context_sec * 2.0 + epoch_sec
        n_samples = int(total_sec * self.sampling_rate)
        self.time_axis = np.linspace(-context_sec, context_sec + epoch_sec, n_samples, endpoint=False, dtype=np.float32)
        self.time_axis = finite_copy(self.time_axis)

        # Axis ranges (robust)
        self.ylim_lp = self.compute_ylim(eeg_filtered[0])
        self.lp_plot.setXRange(float(self.time_axis[0]), float(self.time_axis[-1]), padding=0)
        self.lp_plot.setYRange(self.ylim_lp[0] * 1.5, self.ylim_lp[1] * 1.5, padding=0)
        self.add_epoch_markers(self.lp_plot)

        if self.num_eeg_channels == 2:
            self.ylim_rf = self.compute_ylim(eeg_filtered[1])
            self.rf_plot.setXRange(float(self.time_axis[0]), float(self.time_axis[-1]), padding=0)
            self.rf_plot.setYRange(self.ylim_rf[0] * 1.5, self.ylim_rf[1] * 1.5, padding=0)
            self.add_epoch_markers(self.rf_plot)

        self.ylim_emg = self.compute_ylim(emg_filtered)
        self.emg_plot.setXRange(float(self.time_axis[0]), float(self.time_axis[-1]), padding=0)
        self.emg_plot.setYRange(self.ylim_emg[0] * 8, self.ylim_emg[1] * 8, padding=0)
        self.add_epoch_markers(self.emg_plot)

        # Epoching parameters
        self.context_samples = int(12 * self.sampling_rate)
        self.epoch_samples = int(epoch_sec * self.sampling_rate)

        # number of 1s epochs across full data (non-overlapping)
        self.num_epochs = self.filtered_data.shape[1] // self.epoch_samples
        if self.num_epochs <= 0:
            QMessageBox.critical(self, "Data Error", "Recording is shorter than one epoch.")
            return

        # Slider
        self.epoch_slider.setMaximum(self.num_epochs - 1)
        self.epoch_slider.setValue(self.current_epoch)

        # ------- NEW: Prefer loading <base>_Full_Labels.mat (labels + optional marker) -------
        base = os.path.splitext(os.path.basename(file_path))[0]
        folder = os.path.dirname(file_path)
        full_labels_path = os.path.join(folder, f"{base}_Full_Labels.mat")
        loaded_full = False

        if os.path.exists(full_labels_path):
            try:
                data = loadmat(full_labels_path)
                lbl = data.get('label', None)
                if lbl is not None:
                    lbl = np.squeeze(lbl).astype(np.float32)
                    if len(lbl) >= self.num_epochs:
                        self.labels = lbl[:self.num_epochs]
                    else:
                        pad = np.full(self.num_epochs - len(lbl), 0.0, dtype=np.float32)
                        self.labels = np.concatenate((lbl, pad)).astype(np.float32)
                else:
                    self.labels = np.full(self.num_epochs, 0.0, dtype=np.float32)

                mkr = data.get('marker', None)
                if mkr is not None:
                    try:
                        self.current_epoch = int(np.squeeze(mkr))
                        self.current_epoch = int(np.clip(self.current_epoch, 0, self.num_epochs - 1))
                    except Exception:
                        self.current_epoch = 0
                else:
                    # older full_label files without marker → start from first epoch
                    self.current_epoch = 0

                print(f"Loaded Full_Labels from {os.path.basename(full_labels_path)}; marker={self.current_epoch}")
                loaded_full = True
            except Exception as e:
                print(f"Error loading Full_Labels: {e}")

        # ------- Original legacy loading (only if no Full_Labels loaded) -------
        if not loaded_full:
            # Load existing .mat labels if present (expand 4s to 1s if needed)
            edf_root = os.path.splitext(file_path)[0]
            edf_base = os.path.basename(edf_root)
            # Strict lookup for _REST.mat
            rest_filename = f"{edf_base}_REST.mat"
            score_file = os.path.join(os.path.dirname(file_path), rest_filename)

            if os.path.exists(score_file):
                try:
                    score_data = loadmat(score_file)
                    score_array = score_data.get('score', None)
                    if score_array is not None:
                        score_array = np.squeeze(score_array)
                        
                        # Determine score resolution
                        total_duration_sec = self.raw.times[-1]
                        num_scores = len(score_array)
                        if num_scores > 0:
                            score_res_sec = total_duration_sec / num_scores
                        else:
                            score_res_sec = 4.0 # safe fallback

                        # Calculate repeat factor
                        # e.g. score_res=4.0, viewer_epoch=1.0 -> repeat=4
                        # e.g. score_res=4.0, viewer_epoch=4.0 -> repeat=1
                        ratio = score_res_sec / self.epoch_length_sec
                        repeat_factor = int(round(ratio))
                        if repeat_factor < 1: repeat_factor = 1
                        
                        print(f"Loaded scores from {os.path.basename(score_file)}")
                        print(f"  Score resolution: ~{score_res_sec:.2f}s")
                        print(f"  Viewer epoch: {self.epoch_length_sec}s")
                        print(f"  Repeat factor: {repeat_factor}")

                        expanded = np.repeat(score_array, repeat_factor)
                        
                        if len(expanded) >= self.num_epochs:
                            self.labels = expanded[:self.num_epochs].astype(np.float32)
                        else:
                            pad = np.full(self.num_epochs - len(expanded), 0.0, dtype=np.float32)
                            self.labels = np.concatenate((expanded, pad)).astype(np.float32)
                    else:
                        self.labels = np.full(self.num_epochs, 0.0, dtype=np.float32)
                except Exception as e:
                    print(f"Error loading score .mat file: {e}")
                    self.labels = np.full(self.num_epochs, 0.0, dtype=np.float32)
            else:
                self.labels = np.full(self.num_epochs, 0.0, dtype=np.float32)
            # start at first epoch when using legacy path
            self.current_epoch = 0

        # Enable controls
        for b in [
            self.not_seizure_button, self.seizure_button,
            self.prev_button, self.next_button, self.save_button
        ]:
            b.setEnabled(True)

        self.plot_epoch()

    # ---------- Plotting ----------
    def plot_epoch(self):
        start = self.current_epoch * self.epoch_samples - self.context_samples
        end = start + 2 * self.context_samples + self.epoch_samples

        # bounds + pad
        pad_before = max(0, -start)
        pad_after = max(0, end - self.filtered_data.shape[1])
        start = max(start, 0)
        end = min(end, self.filtered_data.shape[1])

        epoch = self.filtered_data[:, start:end]
        if pad_before > 0 or pad_after > 0:
            epoch = np.pad(epoch, ((0, 0), (pad_before, pad_after)), mode='constant')

        # Ensure finite before plotting
        y_lp = finite_copy(epoch[0])
        if self.num_eeg_channels == 2:
            y_rf = finite_copy(epoch[1])
            emg_idx = 2
        else:
            y_rf = None
            emg_idx = 1
        y_emg = finite_copy(epoch[emg_idx])

        self.lp_curve.setData(self.time_axis, y_lp)
        if y_rf is not None and self.rf_curve is not None:
            self.rf_curve.setData(self.time_axis, y_rf)
        self.emg_curve.setData(self.time_axis, y_emg)

        # Titles with timestamp
        if hasattr(self, 'start_time') and self.start_time is not None:
            try:
                epoch_time = self.start_time + timedelta(seconds=int(self.current_epoch * self.epoch_length_sec))
                timestamp_str = epoch_time.strftime("%H:%M:%S")
            except Exception:
                timestamp_str = "Unknown"
        else:
            timestamp_str = "Unknown"

        self.lp_plot.setTitle(f"EEG Channel 1 — Epoch {self.current_epoch + 1}/{self.num_epochs} — Time: {timestamp_str}")
        if self.num_eeg_channels == 2 and self.rf_plot is not None:
            self.rf_plot.setTitle(f"EEG Channel 2 — Epoch {self.current_epoch + 1}/{self.num_epochs} — Time: {timestamp_str}")
        self.emg_plot.setTitle(f"EMG — Epoch {self.current_epoch + 1}/{self.num_epochs} — Time: {timestamp_str}")

        # Label UI
        label_val = self.labels[self.current_epoch]
        label_map = {
            np.nan: "Unlabeled",
            0.0: "Not Seizure", 1.0: "Seizure"
        }
        text = label_map.get(label_val, "Unknown")
        self.label_display.setText(f"Label: {text}")
        self.label_box.setText(text)

        # Sync slider
        self.epoch_slider.blockSignals(True)
        self.epoch_slider.setValue(self.current_epoch)
        self.epoch_slider.blockSignals(False)

    # ---------- Labeling & Nav ----------
    def label_epoch(self, label):
        self.labels[self.current_epoch] = float(label)
        self.plot_epoch()
        self.next_epoch()

    def next_epoch(self):
        if self.current_epoch < self.num_epochs - 1:
            self.current_epoch += 1
            self.plot_epoch()
        else:
            print("End of data reached.")

    def previous_epoch(self):
        if self.current_epoch > 0:
            self.current_epoch -= 1
            self.plot_epoch()

    def save_labels(self):
        # ------- NEW: Save labels AS-IS + marker (no NaN->10 conversion) -------
        if self.edf_file_path:
            try:
                folder = os.path.dirname(self.edf_file_path)
                base = os.path.splitext(os.path.basename(self.edf_file_path))[0]
                mat_path = os.path.join(folder, f"{base}_Full_Labels.mat")
                out = {
                    'label': self.labels.astype(np.float32),
                    'marker': np.array([self.current_epoch], dtype=np.int32),
                    'epoch_len_s': np.array([float(self.epoch_length_sec)], dtype=np.float32)
                }
                savemat(mat_path, out)
                QMessageBox.information(self, "Saved", f"Labels + marker saved to:\n{mat_path}\n"
                                                       f"Resume will jump to epoch {self.current_epoch + 1}.")
            except Exception as e:
                QMessageBox.warning(self, "Save Error", f"Could not save labels:\n{e}")
        else:
            QMessageBox.warning(self, "Save Error", "No EDF file loaded.")

    def slider_moved(self, value):
        self.current_epoch = int(value)
        self.plot_epoch()

    # ---------- Key handling ----------
    def repeat_action(self):
        if self.current_action == 'next':
            if self.current_epoch < self.num_epochs - 1:
                self.current_epoch += 1
                self.plot_epoch()
            else:
                self.key_timer.stop()
                self.auto_scroll_active = False
                self.current_action = None
        elif self.current_action == 'prev':
            self.previous_epoch()
        elif isinstance(self.current_action, int):
            self.label_epoch(self.current_action)

    def keyPressEvent(self, event):
        key = event.key()

        if key == Qt.Key_5:  # Toggle autoscroll
            self.auto_scroll_active = not self.auto_scroll_active
            if self.auto_scroll_active:
                self.current_action = 'next'
                self.key_timer.start()
            else:
                self.key_timer.stop()
                self.current_action = None
            return

        key_map = {
            Qt.Key_6: 'next',
            Qt.Key_4: 'prev',
            Qt.Key_0: 0,
            Qt.Key_1: 1,
        }
        if key in key_map:
            self.current_action = key_map[key]
            self.repeat_action()

    def keyReleaseEvent(self, event):
        if self.auto_scroll_active:
            return
        self.key_timer.stop()
        self.current_action = None

# ---------------- Config Dialog ----------------

class EDFLoadDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Load EDF Configuration")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(6)

        # EDF path
        layout.addWidget(QLabel("EDF File Path:"))
        path_row = QHBoxLayout()
        self.file_input = QLineEdit()
        browse = QPushButton("Browse")
        browse.clicked.connect(self.browse_edf)
        path_row.addWidget(self.file_input)
        path_row.addWidget(browse)
        layout.addLayout(path_row)

        # EEG channels
        layout.addWidget(QLabel("Number of EEG Channels:"))
        self.num_channels_spin = QSpinBox()
        self.num_channels_spin.setRange(1, 10)
        self.num_channels_spin.setValue(2)
        self.num_channels_spin.valueChanged.connect(self.update_channel_inputs)
        layout.addWidget(self.num_channels_spin)

        # Channel keyword inputs
        self.channels_layout = QVBoxLayout()
        layout.addLayout(self.channels_layout)
        self.channel_inputs = []

        # Epoch length
        layout.addWidget(QLabel("Epoch Length (seconds):"))
        self.epoch_input = QLineEdit("1")
        layout.addWidget(self.epoch_input)

        # OK/Cancel
        buttons = QHBoxLayout()
        ok = QPushButton("OK")
        ok.clicked.connect(self.accept)
        cancel = QPushButton("Cancel")
        cancel.clicked.connect(self.reject)
        buttons.addWidget(ok)
        buttons.addWidget(cancel)
        layout.addLayout(buttons)

        self.update_channel_inputs()

    def browse_edf(self):
        default_dir = r"M:\Alex\Seizure data"
        file_path, _ = QFileDialog.getOpenFileName(self, "Select EDF File", default_dir, "EDF Files (*.edf)")
        if file_path:
            self.file_input.setText(file_path)

    def update_channel_inputs(self):
        # clear
        while self.channels_layout.count():
            item = self.channels_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        self.channel_inputs = []

        # EEG keywords
        for i in range(self.num_channels_spin.value()):
            self.channels_layout.addWidget(QLabel(f"EEG Channel {i + 1} Keyword:"))
            le = QLineEdit("LP" if i == 0 else "RF")
            self.channels_layout.addWidget(le)
            self.channel_inputs.append(le)

        # EMG keyword
        self.channels_layout.addWidget(QLabel("EMG Channel Keyword:"))
        emg_le = QLineEdit("EMG")
        self.channels_layout.addWidget(emg_le)
        self.channel_inputs.append(emg_le)

    def get_values(self):
        return {
            "file_path": self.file_input.text(),
            "num_eeg_channels": self.num_channels_spin.value(),
            "keywords": [w.text().strip() for w in self.channel_inputs],
            "epoch_length": float(self.epoch_input.text())
        }

# ---------------- Main ----------------

if __name__ == "__main__":
    app = QApplication(sys.argv)

    dialog = EDFLoadDialog()
    if dialog.exec_() == QDialog.Accepted:
        config = dialog.get_values()
        viewer = EEGViewerApp(config)
        viewer.show()
        sys.exit(app.exec_())
