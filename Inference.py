import os
import torch
import torch.nn.functional as F
import numpy as np
import mne
from tqdm import tqdm
from scipy.signal import resample_poly, butter, filtfilt
import scipy.io as sio

from SeizureClassifier import SeizureClassifier

def bandpass_filter(data, lowcut, highcut, fs, order=4):
    nyquist = 0.5 * fs
    low = lowcut / nyquist
    high = highcut / nyquist
    b, a = butter(order, [low, high], btype='band')
    return filtfilt(b, a, data)

def normalize(data):
    return (data - np.mean(data)) / (np.std(data) + 1e-8)

def load_and_preprocess(edf_path, target_fs=128, single_channel=False, eeg_keyword='EEG'):
    raw = mne.io.read_raw_edf(edf_path, preload=True, verbose=False)
    fs = int(raw.info['sfreq'])
    ch_names = raw.ch_names
    
    if single_channel:
        eeg_ch = next((ch for ch in ch_names if eeg_keyword in ch), None)
        if not eeg_ch:
            raise ValueError(f"Missing {eeg_keyword} channel in {edf_path}. Found: {ch_names}")
        eeg_data = raw.get_data(picks=eeg_ch)[0]
        emg_data = np.zeros_like(eeg_data)
        data = np.vstack([eeg_data, eeg_data, emg_data])
    else:
        lp_ch = next((ch for ch in ch_names if 'LP' in ch), None)
        rf_ch = next((ch for ch in ch_names if 'RF' in ch), None)
        emg_ch = next((ch for ch in ch_names if 'EMG' in ch), None)
        
        if not all([lp_ch, rf_ch, emg_ch]):
            raise ValueError(f"Missing LP, RF, or EMG channel in {edf_path}. Found: {ch_names}")
            
        # Ensure strict [LP, RF, EMG] order
        data = np.vstack([
            raw.get_data(picks=lp_ch)[0],
            raw.get_data(picks=rf_ch)[0],
            raw.get_data(picks=emg_ch)[0]
        ])
    epoch_len = int(fs)
    n_epochs = data.shape[1] // epoch_len
    data = data[:, :n_epochs * epoch_len]
    
    processed_channels = []
    
    for c in range(data.shape[0]):
        ch_data = data[c, :]
        if c < 2:
            ch_filtered = bandpass_filter(ch_data, 0.5, 30, fs)
        else:
            ch_filtered = bandpass_filter(ch_data, 5, 50, fs)
            
        if fs != target_fs:
             ch_resampled = resample_poly(ch_filtered, up=target_fs, down=fs)
        else:
             ch_resampled = ch_filtered
             
        ch_normalized = normalize(ch_resampled)
        processed_channels.append(ch_normalized)
        
    compiled_data = np.stack(processed_channels, axis=0) # [3, N_samples]
    compiled_epochs = compiled_data.reshape(3, n_epochs, target_fs)
    compiled_epochs = np.transpose(compiled_epochs, (1, 0, 2)) # [n_epochs, 3, target_fs]
    
    return compiled_epochs

def ensure_duration_filter(pred, min_len=5):
    """
    Remove any seizure sequences shorter than min_len seconds
    pred: 1D array of 0s and 1s
    """
    smoothed = pred.copy()
    i = 0
    while i < len(smoothed):
        if smoothed[i] == 1:
            j = i
            while j < len(smoothed) and smoothed[j] == 1:
                j += 1
            if (j - i) < min_len:
                smoothed[i:j] = 0
            i = j
        else:
            i += 1
    return smoothed

def sliding_window_inference(model, epochs_data, win_len=300, step=150, batch_size=4, device=None):
    """
    epochs_data: [total_epochs, 3, target_fs]
    Returns smoothed probabilties
    """
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model.eval()
    total_epochs = epochs_data.shape[0]
    
    # Pad to ensure we cover the end properly if total_epochs < win_len
    if total_epochs < win_len:
        pad_size = win_len - total_epochs
        pad_data = np.zeros((pad_size, epochs_data.shape[1], epochs_data.shape[2]))
        epochs_data = np.concatenate((epochs_data, pad_data), axis=0)
        total_epochs = win_len
        
    starts = list(range(0, total_epochs - win_len + 1, step))
    # Make sure we hit the very end
    if starts[-1] + win_len < total_epochs:
        starts.append(total_epochs - win_len)
        
    prob_sum = np.zeros((total_epochs, 2))
    counts = np.zeros(total_epochs)
    
    with torch.no_grad():
        for i in tqdm(range(0, len(starts), batch_size), desc="Inference"):
            batch_starts = starts[i:i+batch_size]
            batch_windows = []
            
            for s in batch_starts:
                batch_windows.append(epochs_data[s:s+win_len])
                
            x_batch = torch.tensor(np.stack(batch_windows), dtype=torch.float32).to(device)
            logits = model(x_batch) # [B, win_len, 2]
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
            
            for b_idx, s in enumerate(batch_starts):
                prob_sum[s:s+win_len] += probs[b_idx]
                counts[s:s+win_len] += 1
                
    counts[counts == 0] = 1
    avg_probs = prob_sum / counts[:, None]
    
    # Return original unpadded size if it was padded
    # But usually seizures recordings are hours long, so this is just in case
    if epochs_data.shape[0] > prob_sum.shape[0]:
         # shouldn't happen based on padded logic above
         pass 
         
    return avg_probs[:total_epochs]

def run_inference(edf_path, model_path, output_mat_path, threshold=0.40, min_len=5, single_channel=False, eeg_keyword='EEG'):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Loading model on {device}...")
    model = SeizureClassifier()
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device))
    else:
        print(f"Model path {model_path} doesn't exist. Please train first.")
        # Proceeding with untrained model just to test the pipeline
        
    model.to(device)
    
    print(f"Loading data from {edf_path}...")
    epochs_data = load_and_preprocess(edf_path, single_channel=single_channel, eeg_keyword=eeg_keyword)
    
    print("Running sliding window inference...")
    avg_probs = sliding_window_inference(model, epochs_data, device=device)
    
    print(f"Applying threshold {threshold} and duration filter (>5s)...")
    seizure_prob = avg_probs[:, 1]
    
    pred_labels = (seizure_prob > threshold).astype(int)
    pred_labels = ensure_duration_filter(pred_labels, min_len=min_len)
    
    sio.savemat(output_mat_path, {
        'label': pred_labels.reshape(1, -1),
        'probability': seizure_prob.reshape(1, -1),
        'epoch_len_s': 1
    })
    print(f"Saved results to {output_mat_path}")

if __name__ == "__main__":
    # Example usage
    val_edf = r"M:\Alex\Seizure data\11B1_CD1F_Cohort9_01-24-25_reduced.edf"
    model_weight = r"M:\Alex\Python\Seizure detection V2\best_seizure_model.pth"
    out_mat = r"M:\Alex\Python\Seizure detection V2\11B1_CD1F_Cohort9_01-24-25_reduced_pred.mat"
    
    run_inference(val_edf, model_weight, out_mat, threshold=0.40, min_len=5)
