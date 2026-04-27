import mne
import numpy as np

edf_path = r"M:\Alex\Seizure data\10B1_CD1M_Cohort11_04-20-25_reduced.edf"
raw = mne.io.read_raw_edf(edf_path, preload=True, verbose=False)
print("Original channel names:", raw.ch_names)

# Force picks to be in a DIFFERENT order from the file
picks_reversed = [raw.ch_names[2], raw.ch_names[1], raw.ch_names[0]]
print("Picks requested in order:", picks_reversed)

data_list = raw.get_data(picks=picks_reversed)
print("Returned first sample by mne:", data_list[:, 0])

data_stacked = np.vstack([
    raw.get_data(picks=picks_reversed[0])[0],
    raw.get_data(picks=picks_reversed[1])[0],
    raw.get_data(picks=picks_reversed[2])[0]
])
print("Stacked first sample:", data_stacked[:, 0])
