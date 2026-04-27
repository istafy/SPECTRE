import mne
import numpy as np

edf_path = r"M:\Alex\Seizure data\10B1_CD1M_Cohort11_04-20-25_reduced.edf"
raw = mne.io.read_raw_edf(edf_path, preload=True, verbose=False)
print("Original channel names:", raw.ch_names)

lp_kw, rf_kw, emg_kw = "LP", "RF", "EMG"
ch_names = raw.ch_names
lp_ch  = next((ch for ch in ch_names if lp_kw  in ch), None)
rf_ch  = next((ch for ch in ch_names if rf_kw  in ch), None)
emg_ch = next((ch for ch in ch_names if emg_kw in ch), None)

print(f"Matched channels: LP='{lp_ch}', RF='{rf_ch}', EMG='{emg_ch}'")

data_list = raw.get_data(picks=[lp_ch, rf_ch, emg_ch])
print("List extraction shape:", data_list.shape)
print("List extraction first sample:", data_list[:, 0])

data_stacked = np.vstack([
    raw.get_data(picks=lp_ch)[0],
    raw.get_data(picks=rf_ch)[0],
    raw.get_data(picks=emg_ch)[0]
])
print("Stacked extraction shape:", data_stacked.shape)
print("Stacked extraction first sample:", data_stacked[:, 0])
