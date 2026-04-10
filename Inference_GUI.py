import sys
import os
import numpy as np
import scipy.io as sio
import mne
import torch
from datetime import timedelta
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QVBoxLayout, QWidget, QPushButton, QLabel, QHBoxLayout,
    QFileDialog, QDialog, QLineEdit, QSpinBox, QMessageBox, QDoubleSpinBox, QProgressDialog,
    QSlider
)
from PyQt5.QtCore import Qt
import pyqtgraph as pg

# Import model inference dependencies
from SeizureClassifier import SeizureClassifier
from Inference import sliding_window_inference, ensure_duration_filter, bandpass_filter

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

# ============================================================ Config Dialog
class ConfigDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Inference Setup")
        layout = QVBoxLayout(self)

        # EDF path
        layout.addWidget(QLabel("EDF File Path:"))
        path_row = QHBoxLayout()
        self.file_input = QLineEdit()
        browse = QPushButton("Browse")
        browse.clicked.connect(self.browse_edf)
        path_row.addWidget(self.file_input)
        path_row.addWidget(browse)
        layout.addLayout(path_row)

        # Model path
        layout.addWidget(QLabel("Model Path:"))
        m_row = QHBoxLayout()
        self.model_input = QLineEdit("best_seizure_model_V2.pth")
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
        ch_layout.addWidget(QLabel("EEG1:")); ch_layout.addWidget(self.lp_input)
        ch_layout.addWidget(QLabel("EEG2:")); ch_layout.addWidget(self.rf_input)
        ch_layout.addWidget(QLabel("EMG:"));  ch_layout.addWidget(self.emg_input)
        layout.addLayout(ch_layout)

        # Threshold
        layout.addWidget(QLabel("Detection Threshold (0.0 – 1.0):"))
        self.thr_spin = QDoubleSpinBox()
        self.thr_spin.setRange(0.01, 1.0)
        self.thr_spin.setValue(0.5)
        self.thr_spin.setSingleStep(0.05)
        layout.addWidget(self.thr_spin)

        # OK / Cancel
        buttons = QHBoxLayout()
        ok = QPushButton("Run Inference"); ok.clicked.connect(self.accept)
        cancel = QPushButton("Cancel");    cancel.clicked.connect(self.reject)
        buttons.addWidget(ok); buttons.addWidget(cancel)
        layout.addLayout(buttons)

    def browse_edf(self):
        p, _ = QFileDialog.getOpenFileName(self, "Select EDF File",
                                           r"M:\Alex\Seizure data", "EDF Files (*.edf)")
        if p: self.file_input.setText(p)

    def browse_model(self):
        p, _ = QFileDialog.getOpenFileName(self, "Select Model", "", "Model Files (*.pth)")
        if p: self.model_input.setText(p)

    def get_values(self):
        return {
            "edf_path"  : self.file_input.text(),
            "model_path": self.model_input.text(),
            "threshold" : self.thr_spin.value(),
            "keywords"  : [self.lp_input.text().strip(),
                           self.rf_input.text().strip(),
                           self.emg_input.text().strip()],
        }

# ============================================================ Main Viewer
class MainViewer(QMainWindow):
    def __init__(self, edf_path, model_path, threshold, keywords):
        super().__init__()
        self.setWindowTitle("Seizure Event Validation")
        self.setGeometry(100, 100, 1280, 820)

        self.edf_path   = edf_path
        self.model_path = model_path
        self.threshold  = threshold
        self.keywords   = keywords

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

        self._slider_from_code = False

        self.setup_gui()
        self.run_inference_pipeline()

    # ---------------------------------------------------------------- GUI
    def setup_gui(self):
        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        layout = QVBoxLayout(main_widget)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(6)

        # Info bar
        self.info_label = QLabel("Initializing…")
        self.info_label.setAlignment(Qt.AlignCenter)
        self.info_label.setStyleSheet("font-size: 14px; font-weight: bold;")
        layout.addWidget(self.info_label)

        # Three plots (same structure as Event_labeler)
        self.plot_container = QWidget()
        plots_layout = QVBoxLayout(self.plot_container)
        plots_layout.setContentsMargins(0, 0, 0, 0)
        plots_layout.setSpacing(4)

        self.plots  = []
        self.curves = []
        titles = ["EEG 1 (LP)", "EEG 2 (RF)", "EMG"]

        for title in titles:
            p = pg.PlotWidget(background='w')
            p.showGrid(x=True, alpha=0.1)
            p.setTitle(title)
            p.setXRange(-self.context_s, self.context_s, padding=0)
            c = p.plot([], [], pen=pg.mkPen(NAVY, width=1))
            region = pg.LinearRegionItem(values=[1e9, 1e9], movable=False, brush=GRAY_ALPHA)
            p.addItem(region)
            self.plots.append(p)
            self.curves.append(c)
            self.region_items.append(region)
            plots_layout.addWidget(p)

        layout.addWidget(self.plot_container, stretch=1)

        # Controls
        ctrl = QHBoxLayout()

        ctrl.addWidget(QLabel("Threshold:"))
        self.thr_spin = QDoubleSpinBox()
        self.thr_spin.setRange(0.01, 1.0)
        self.thr_spin.setSingleStep(0.05)
        self.thr_spin.setValue(self.threshold)
        self.thr_spin.valueChanged.connect(self.on_threshold_changed)
        ctrl.addWidget(self.thr_spin)

        self.btn_prev    = QPushButton("◀ Prev Event")
        self.btn_next    = QPushButton("Next Event ▶")
        self.btn_confirm = QPushButton("Confirm (Y)")
        self.btn_confirm.setStyleSheet("background-color: lightgreen;")
        self.btn_reject  = QPushButton("Reject (N)")
        self.btn_reject.setStyleSheet("background-color: lightcoral;")
        self.btn_save    = QPushButton("Save Results")

        self.btn_prev.clicked.connect(self.prev_event)
        self.btn_next.clicked.connect(self.next_event)
        self.btn_confirm.clicked.connect(lambda: self.set_status('confirmed'))
        self.btn_reject.clicked.connect(lambda: self.set_status('rejected'))
        self.btn_save.clicked.connect(self.save_results)

        for btn in [self.btn_prev, self.btn_confirm, self.btn_reject,
                    self.btn_next, self.btn_save]:
            ctrl.addWidget(btn)

        # Y axis gain
        ctrl.addWidget(QLabel("  Y Gain:"))
        self.y_gain_spin = QDoubleSpinBox()
        self.y_gain_spin.setRange(0.1, 100.0)
        self.y_gain_spin.setSingleStep(0.5)
        self.y_gain_spin.setValue(1.0)
        self.y_gain_spin.setDecimals(1)
        self.y_gain_spin.setFixedWidth(70)
        self.y_gain_spin.valueChanged.connect(self.on_y_gain_changed)
        ctrl.addWidget(self.y_gain_spin)
        btn_reset_y = QPushButton("Reset Y")
        btn_reset_y.clicked.connect(self.reset_ylims)
        ctrl.addWidget(btn_reset_y)

        layout.addLayout(ctrl)

        # Slider — scrubs the ENTIRE recording, just like Event_labeler
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setMinimum(0)
        self.slider.setMaximum(1000)        # updated after loading
        self.slider.setValue(0)
        self.slider.setTickPosition(QSlider.TicksBelow)
        self.slider.valueChanged.connect(self.slider_moved)
        layout.addWidget(self.slider)

    # ---------------------------------------------------------------- Keys
    def keyPressEvent(self, event):
        if   event.key() == Qt.Key_Y:     self.set_status('confirmed')
        elif event.key() == Qt.Key_N:     self.set_status('rejected')
        elif event.key() == Qt.Key_Right: self.scroll_view(+self.step_s)
        elif event.key() == Qt.Key_Left:  self.scroll_view(-self.step_s)

    # ---------------------------------------------------------------- Y axis zoom
    def apply_ylims(self):
        """Apply base_ylims divided by y_gain to all plots."""
        if not self.base_ylims:
            return
        for i in range(3):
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

    # ---------------------------------------------------------------- Threshold
    def on_threshold_changed(self, value):
        self.threshold = value
        if not hasattr(self, 'seizure_prob'):
            return
        pred = (self.seizure_prob > self.threshold).astype(int)
        pred = ensure_duration_filter(pred, min_len=5)
        self.events = self.extract_events(pred)
        self.current_event_idx = 0
        if not self.events:
            self.info_label.setText(f"No events at threshold {self.threshold:.2f}")
            for r in self.region_items:
                r.setRegion([1e9, 1e9])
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
            lp_kw, rf_kw, emg_kw = self.keywords
            lp_ch  = next((ch for ch in ch_names if lp_kw  in ch), None)
            rf_ch  = next((ch for ch in ch_names if rf_kw  in ch), None)
            emg_ch = next((ch for ch in ch_names if emg_kw in ch), None)
            if not all([lp_ch, rf_ch, emg_ch]):
                raise ValueError(f"Missing {lp_kw}/{rf_kw}/{emg_kw}. Found: {ch_names}")
            data = raw.get_data(picks=[lp_ch, rf_ch, emg_ch])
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
            ch_data = data[c]
            ch_filt = bandpass_filter(ch_data, 0.5, 30, self.fs) if c < 2 \
                      else bandpass_filter(ch_data, 5, 50, self.fs)
            processed_full.append(finite_copy(ch_filt))
            ch_res = resample_poly(ch_filt, up=target_fs, down=self.fs) \
                     if self.fs != target_fs else ch_filt.copy()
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
        pred = ensure_duration_filter(pred, min_len=5)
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
                events.append({'start': start, 'end': i, 'status': 'unconfirmed'})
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

        for i in range(3):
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

    # ---------------------------------------------------------------- Status
    def set_status(self, status):
        if not self.events: return
        self.events[self.current_event_idx]['status'] = status
        self.plot_view()
        if status == 'confirmed':
            self.next_event()

    def update_info_label(self):
        n = len(self.events)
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

        view_str = ""
        if self.start_time is not None:
            try:
                vc = self.start_time + timedelta(seconds=int(self.view_center_s))
                view_str = f"  |  View centre: {vc.strftime('%H:%M:%S')}"
            except Exception:
                pass

        self.info_label.setText(
            f"Event {self.current_event_idx + 1}/{n}  |  "
            f"{t_str}  |  {ev['status'].upper()}{view_str}"
        )

    # ---------------------------------------------------------------- Save
    def save_results(self):
        confirmed = [e for e in self.events if e['status'] == 'confirmed']
        if not confirmed:
            QMessageBox.warning(self, "No Events", "No confirmed events to save.")
            return

        context_duration = 300          # 5 minutes
        half_ctx         = context_duration / 2.0
        n_sz             = len(confirmed)
        samp_5min        = int(context_duration * self.fs)

        context_data      = np.zeros((n_sz, 3, samp_5min), dtype=np.float32)
        real_clock_format = np.empty(n_sz, dtype=object)

        meta_info = {
            'num_seizures'          : n_sz,
            'real_time_index_start' : np.zeros(n_sz),
            'real_time_index_end'   : np.zeros(n_sz),
            'center_time'           : np.zeros(n_sz),
            'sampling_rate'         : self.fs,
        }

        for i, ev in enumerate(confirmed):
            center = (ev['start'] + ev['end']) / 2.0
            meta_info['real_time_index_start'][i] = ev['start']
            meta_info['real_time_index_end'][i]   = ev['end']
            meta_info['center_time'][i]            = center

            if self.start_time is not None:
                try:
                    ct = self.start_time + timedelta(seconds=int(center))
                    real_clock_format[i] = ct.strftime('%Y-%m-%d %H:%M:%S')
                except Exception:
                    real_clock_format[i] = "Unknown"
            else:
                real_clock_format[i] = "Unknown"

            s_idx      = int((center - half_ctx) * self.fs)
            e_idx      = s_idx + samp_5min
            pad_before = max(0, -s_idx)
            pad_after  = max(0, e_idx - self.filtered_data.shape[1])
            s_idx      = max(0, s_idx)
            e_idx      = min(self.filtered_data.shape[1], e_idx)
            chunk      = self.filtered_data[:, s_idx:e_idx]
            if pad_before > 0 or pad_after > 0:
                chunk = np.pad(chunk, ((0, 0), (pad_before, pad_after)), mode='constant')
            context_data[i] = chunk

        meta_info['real_clock_time'] = real_clock_format

        base     = os.path.splitext(os.path.basename(self.edf_path))[0]
        out_path = os.path.join(os.path.dirname(self.edf_path),
                                f"{base}_Confirmed_Seizures.mat")
        sio.savemat(out_path, {'context_data': context_data, 'meta_info': meta_info})
        QMessageBox.information(self, "Saved",
                                f"Saved {n_sz} confirmed event(s) to:\n{out_path}")


# ============================================================ Entry point
if __name__ == "__main__":
    app = QApplication(sys.argv)

    dialog = ConfigDialog()
    if dialog.exec_() == QDialog.Accepted:
        vals = dialog.get_values()
        if not os.path.exists(vals['edf_path']):
            QMessageBox.critical(None, "Error", "Invalid EDF path.")
            sys.exit(1)
        viewer = MainViewer(vals['edf_path'], vals['model_path'],
                            vals['threshold'], vals['keywords'])
        viewer.show()
        sys.exit(app.exec_())
