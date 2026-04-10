import os
import glob
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import random

class SeizureDataset(Dataset):
    def __init__(self, data_dir, win_len=300, step=150, target_seizure_ratio=0.3, is_train=True):
        """
        data_dir: directory containing *features.npy and *labels.npy
        win_len: number of epochs (1-second per epoch) in a sequence
        step: step size between sequences
        target_seizure_ratio: target ratio of seizure-containing sequences in the dataset
        is_train: if True, applies the downsampling of non-seizure. If False, keeps all windows.
        """
        self.data_dir = data_dir
        self.win_len = win_len
        self.step = step
        self.is_train = is_train
        
        feature_files = glob.glob(os.path.join(data_dir, "*_features.npy"))
        feature_files.sort()
        
        if len(feature_files) == 0:
            print(f"Warning: No dataset files found in {data_dir}")
            
        seizure_windows = []
        non_seizure_windows = []
        
        for f in feature_files:
            label_file = f.replace('_features.npy', '_labels.npy')
            if not os.path.exists(label_file):
                continue
                
            labels = np.load(label_file, mmap_mode='r')
            num_epochs = len(labels)
            
            # calculate windows
            if num_epochs < win_len:
                continue
                
            num_windows = (num_epochs - win_len) // step + 1
            
            for i in range(num_windows):
                start = i * step
                end = start + win_len
                # Check for seizure in this window
                # labels > 0.5 accounts for binary 1
                has_seizure = np.any(labels[start:end] > 0.5)
                
                info = (f, label_file, start, end)
                if has_seizure:
                    seizure_windows.append(info)
                else:
                    non_seizure_windows.append(info)
                    
        print(f"Found {len(seizure_windows)} seizure windows and {len(non_seizure_windows)} non-seizure windows.")
        
        if is_train and len(seizure_windows) > 0:
            # We want N_seizure / (N_seizure + N_non_seizure_sampled) = target_seizure_ratio
            # => N_seizure = target_seizure_ratio * N_seizure + target_seizure_ratio * N_non_seizure_sampled
            # => N_seizure * (1 - target_seizure_ratio) = target_seizure_ratio * N_non_seizure_sampled
            # => N_non_seizure_sampled = N_seizure * (1 - target_seizure_ratio) / target_seizure_ratio
            n_target_non_seizure = int(len(seizure_windows) * (1.0 - target_seizure_ratio) / target_seizure_ratio)
            
            if n_target_non_seizure < len(non_seizure_windows):
                random.seed(42)
                sampled_non_seizure = random.sample(non_seizure_windows, n_target_non_seizure)
            else:
                sampled_non_seizure = non_seizure_windows
            
            self.windows = seizure_windows + sampled_non_seizure
            random.shuffle(self.windows)
            print(f"After sampling, dataset has {len(self.windows)} windows ({len(seizure_windows)} seizure, {len(sampled_non_seizure)} non-seizure).")
        else:
            self.windows = seizure_windows + non_seizure_windows
            
    def __len__(self):
        return len(self.windows)
        
    def __getitem__(self, idx):
        feat_file, label_file, start, end = self.windows[idx]
        
        # Load the specific window using mmap to save memory
        features = np.load(feat_file, mmap_mode='r')
        labels = np.load(label_file, mmap_mode='r')
        
        X = features[start:end].copy() # [win_len, 3, target_fs]
        Y = labels[start:end].copy() # [win_len]
        
        X = torch.tensor(X, dtype=torch.float32)
        Y = torch.tensor(Y, dtype=torch.long)
        
        return X, Y

def get_dataloaders(data_dir, batch_size=16, win_len=300, step=150, train_ratio=0.8, num_workers=4):
    """
    Splits the dataset and returns train and val dataloaders.
    Note: A better split would be by patient/session to avoid data leakage, 
    but for simplicity we randomly split the windows here. 
    Alternatively we can hold out specific files. To hold out files, we should modify this to accept a list of files or split files before passing.
    """
    dataset = SeizureDataset(data_dir, win_len=win_len, step=step, is_train=True)
    
    val_size = int(len(dataset) * (1 - train_ratio))
    train_size = len(dataset) - val_size
    
    train_dataset, val_dataset = torch.utils.data.random_split(
        dataset, [train_size, val_size], generator=torch.Generator().manual_seed(42)
    )
    
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    
    return train_loader, val_loader
