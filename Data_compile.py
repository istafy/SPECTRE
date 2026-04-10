import os
import glob
import numpy as np
import scipy.io
import mne
from tqdm import tqdm
from scipy.signal import resample_poly, butter, filtfilt

def bandpass_filter(data, lowcut, highcut, fs, order=4):
    nyquist = 0.5 * fs
    low = lowcut / nyquist
    high = highcut / nyquist
    b, a = butter(order, [low, high], btype='band')
    return filtfilt(b, a, data)

def normalize(data):
    return (data - np.mean(data)) / (np.std(data) + 1e-8)

def process_file(edf_path, mat_path, output_dir, target_fs=128):
    """
    Load EDF and Mat, extract 3 channels, filter, normalize, downsample, and save as npy.
    """
    basename = os.path.basename(edf_path).replace('.edf', '')
    out_feat_path = os.path.join(output_dir, f"{basename}_features.npy")
    out_label_path = os.path.join(output_dir, f"{basename}_labels.npy")
    
    if os.path.exists(out_feat_path) and os.path.exists(out_label_path):
        print(f"Skipping {basename}, already processed.")
        return

    print(f"Processing {basename}...")
    
    # 1. Load MAT file
    try:
        mat_in = scipy.io.loadmat(mat_path)
        labels = mat_in['label'][0] # shape [N]
    except Exception as e:
        print(f"Error loading MAT file {mat_path}: {e}")
        return

    # 2. Load EDF file
    try:
        raw = mne.io.read_raw_edf(edf_path, preload=True, verbose=False)
        fs = int(raw.info['sfreq'])
        # Extract channels: typically 2 EEG, 1 EMG 
        # Channels might have varying names, e.g. ['LP5-10B1', 'RF5-CD1M', 'EMGR5']
        # We assume 3 channels in the file
        ch_names = raw.ch_names
        lp_ch = next((ch for ch in ch_names if 'LP' in ch), None)
        rf_ch = next((ch for ch in ch_names if 'RF' in ch), None)
        emg_ch = next((ch for ch in ch_names if 'EMG' in ch), None)
        
        if not all([lp_ch, rf_ch, emg_ch]):
            print(f"Error: Missing LP, RF, or EMG channel in {basename}. Found: {ch_names}")
            return
            
        data = raw.get_data(picks=[lp_ch, rf_ch, emg_ch]) # shape [3, total_samples]
    except Exception as e:
        print(f"Error loading EDF file {edf_path}: {e}")
        return

    # Check boundaries
    epoch_len = int(fs) # 1 second = fs samples
    n_epochs_edf = data.shape[1] // epoch_len
    n_epochs_label = len(labels)
    n_epochs = min(n_epochs_edf, n_epochs_label)
    
    # Truncate
    data = data[:, :n_epochs * epoch_len]
    labels = labels[:n_epochs]

    # Process channels
    # EEG1, EEG2: 0.5-30Hz bandpass
    # EMG: 5-50Hz bandpass
    processed_channels = []
    
    for c in range(data.shape[0]):
        ch_data = data[c, :]
        if c < 2:
            # EEG
            ch_filtered = bandpass_filter(ch_data, 0.5, 30, fs)
        else:
            # EMG
            ch_filtered = bandpass_filter(ch_data, 5, 50, fs)
        
        # Resample from fs to target_fs (e.g. 512 -> 128)
        if fs != target_fs:
             ch_resampled = resample_poly(ch_filtered, up=target_fs, down=fs)
        else:
             ch_resampled = ch_filtered
             
        ch_normalized = normalize(ch_resampled)
        processed_channels.append(ch_normalized)
        
    compiled_data = np.stack(processed_channels, axis=0) # [3, N_samples]
    
    # Reshape into epochs: [n_epochs, 3, target_fs]
    # Each second has target_fs samples
    compiled_epochs = compiled_data.reshape(3, n_epochs, target_fs)
    compiled_epochs = np.transpose(compiled_epochs, (1, 0, 2)) # [n_epochs, 3, target_fs]

    # Save to disk
    np.save(out_feat_path, compiled_epochs)
    np.save(out_label_path, labels)

def compile_all(data_dir, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    edf_files = glob.glob(os.path.join(data_dir, "*_reduced.edf"))
    
    for edf in tqdm(edf_files):
        # Find matching mat file
        mat = edf.replace('.edf', '_Full_Labels.mat')
        if not os.path.exists(mat):
            print(f"No MAT file found for {edf}")
            continue
        process_file(edf, mat, output_dir)

if __name__ == "__main__":
    DATA_DIR = r"D:\Seizure data-raw"
    OUTPUT_DIR = r"D:\Seizure data-processed"
    compile_all(DATA_DIR, OUTPUT_DIR)
