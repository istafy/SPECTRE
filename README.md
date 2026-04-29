# SPECTRE

SPECTRE-Seizure Pattern Extraction and Classification Tool for Rodent EEG is a deep learning-based system for automated seizure detection from EEG/EMG recordings. The project provides both a graphical user interface (GUI) for manual validation and a Python pipeline for batch processing and model retraining.

## Table of Contents

- [Quick Start (Executable)](#quick-start-executable)
- [How to Use the GUI](#how-to-use-the-gui)
  - [Launching the Application](#launching-the-application)
  - [Configuration Dialog](#configuration-dialog)
  - [Viewing and Navigating Detections](#viewing-and-navigating-detections)
  - [Confirming or Rejecting Events](#confirming-or-rejecting-events)
  - [Adjusting Detection Parameters](#adjusting-detection-parameters)
  - [Saving Results](#saving-results)
  - [Keyboard Shortcuts](#keyboard-shortcuts)
- [Python Pipeline](#python-pipeline)
  - [Installation](#installation)
  - [Data Compilation (Data_compile.py)](#data-compilation-data_compilepy)
  - [Training (Training.py)](#training-trainingpy)
  - [Inference (Inference.py)](#inference-inferencepy)
  - [Batch Processing with Custom Thresholds](#batch-processing-with-custom-thresholds)
- [Project Structure](#project-structure)
- [Model Architecture](#model-architecture)

---

## Quick Start (Executable)

If you don't have Python installed and just want to use the GUI, a pre-built executable is available in the releases. Simply download and run `SPECTRE.exe` from the zip file— no installation required.

---

## How to Use the GUI

### Launching the Application

**From Python:**
```bash
python Inference_GUI.py
```

**From Executable:**
Just double-click `Inference_GUI.exe` (if available in the releases).

On launch, a **Configuration Dialog** will appear where you set up your inference session.

### Configuration Dialog

The dialog offers several modes:

| Mode | Description |
|------|-------------|
| **Single File** | Analyze one EDF file |
| **Folder (recursive)** | Analyze all EDF files in a folder (and subfolders) |
| **Folder (Preprocessed)** | Pre-filter all EDF files in a folder first, then validate them sequentially |

**Channel Configuration:**
- **3-Channel Mode (default)**: Requires EEG1 (LP), EEG2 (RF), and EMG channels
- **1-Channel Mode**: Requires only an EEG channel — useful for recordings with limited channels

**Parameters:**
| Parameter | Description | Default |
|-----------|-------------|---------|
| **EDF File Path** | Path to the EDF file (for single file mode) | — |
| **Folder Path** | Path to folder (for folder modes) | — |
| **Model Path** | Path to the `.pth` model file | `best_seizure_model_V2.pth` |
| **Channel Keywords** | Keywords to identify channel names (LP, RF, EMG) | LP, RF, EMG |
| **Detection Threshold** | Probability threshold for seizure detection (0.0–1.0) | 0.5 |
| **Minimum Duration** | Minimum duration (in seconds) for a detected event to be kept | 5s |

### Viewing and Navigating Detections

Once inference completes, the main viewer displays:

- **Three signal plots** (EEG1, EEG2, EMG or just EEG depending on mode)
- **Highlighted regions** indicating detected seizure events:
  - **Gray** = Unconfirmed
  - **Green** = Confirmed (TP)
  - **Red** = Rejected (FP)
- **Navigation controls**:
  - `◀ Prev Event` / `Next Event ▶` buttons to jump between events
  - **File navigation**: `◀ Prev File` / `Next File ▶` to switch between files in batch mode
  - **Slider** at the bottom to scrub through the entire recording
  - **Arrow keys** (← →) to scroll the view

### Confirming or Rejecting Events

For each detected event, you can:

| Action | Button | Keyboard | Effect |
|--------|--------|----------|--------|
| **Confirm** | `Confirm (Y)` | `Y` | Marks event as a true positive (seizure) |
| **Reject** | `Reject (N)` | `N` | Marks event as a false positive |
| **Add Manual** | `Add (+)` | — | Manually add an event at the current view position |

After confirming or rejecting, the viewer automatically advances to the next event.

### Adjusting Detection Parameters

You can modify parameters in real-time from the control bar:

| Control | Function |
|---------|----------|
| **Confidence Threshold** | Adjusts the probability cutoff for detection |
| **Merge Gap** | Merges nearby events within this gap (seconds) |
| **Min Duration** | Filters out events shorter than this duration |
| **Y Gain** | Zooms the Y-axis for better signal visualization |
| **Reset All** | Resets Y gain and view to defaults |

### Saving Results

Click **Save Results** to export confirmed seizures as a `.mat` file (MATLAB format) containing:
- `eeg1`, `eeg2`, `emg` — raw signal segments for each confirmed seizure
- `start_s`, `end_s`, `duration_s` — timing information
- `clock_time` — timestamps (if available in the EDF header)
- `sampling_rate` — original sampling rate
- `num_seizures` — count of confirmed events

The output file is saved in the same directory as the source EDF with suffix `_Confirmed_Seizures.mat`.

### Keyboard Shortcuts

| Key | Action |
|-----|--------|
| `Y` | Confirm current event |
| `N` | Reject current event |
| `→` | Scroll view right |
| `←` | Scroll view left |

---

## Python Pipeline

For users who want to retrain the model or run batch inference with custom thresholds/scripts.

### Installation

**Option 1: Using environment file**
```bash
conda env create -f environment.yml
conda activate seizure-detection
```

**Option 2: Manual installation**
```bash
pip install torch numpy mne scipy pyqtgraph pyqt5 tqdm
```

### Data Compilation (Data_compile.py)

Prepares raw EDF + MAT label files into training-ready numpy arrays.

**Input:**
- EDF files (EEG recordings)
- Corresponding MAT files with label arrays (0 = no seizure, 1 = seizure per second)

**Output:**
- `{basename}_features.npy` — shape `[n_epochs, 3, 128]` — preprocessed, filtered, normalized
- `{basename}_labels.npy` — shape `[n_epochs]` — binary labels per second

**Processing steps:**
1. Load EDF and extract 3 channels (LP, RF, EMG)
2. Bandpass filter: EEG (0.5–30 Hz), EMG (5–50 Hz)
3. Resample to 128 Hz
4. Normalize per channel
5. Save as epoched numpy arrays

**Usage:**
```python
from Data_compile import compile_all

DATA_DIR = r"D:\Seizure data-raw"
OUTPUT_DIR = r"D:\Seizure data-processed"
compile_all(DATA_DIR, OUTPUT_DIR)
```

### Training (Training.py)

Trains the [`SeizureClassifier`](SeizureClassifier.py:62) model using the compiled dataset.

**Architecture highlights:**
- CNN-based epoch encoder (3→32→64→128 channels with max pooling)
- Positional encoding + 4-layer Transformer encoder
- Sequence-level classification with per-epoch outputs

**Key training parameters:**
| Parameter | Default | Description |
|-----------|---------|-------------|
| `num_epochs` | 100 | Number of training epochs |
| `batch_size` | 16 | Training batch size |
| `win_len` | 300 | Number of epochs per training window (~5 minutes at 1s/epoch) |
| `learning_rate` | 1e-4 | AdamW learning rate |
| `weight_decay` | 1e-4 | L2 regularization |

**Loss function:** Focal Loss with class weights `[0.2, 0.8]` (higher weight for seizure class to penalize missed seizures more heavily).

**Usage:**
```python
from Training import train_model

data_dir = r"D:\Seizure data-processed"
train_model(data_dir, num_epochs=100, batch_size=16, win_len=300)
```

The best model (based on validation F1 score) is saved as `best_seizure_model_V2.pth`.

### Inference (Inference.py)

Provides programmatic access to the model's inference pipeline.

**Main functions:**

- [`load_and_preprocess()`](Inference.py:22) — Load EDF, filter, normalize, and epoch data
- [`sliding_window_inference()`](Inference.py:94) — Run model with sliding window (300-epoch window, 150-epoch step) for smoothed predictions
- [`run_inference()`](Inference.py:146) — End-to-end inference on a single file

**Usage example:**
```python
from Inference import run_inference

edf_path = r"M:\Data\recording.edf"
model_path = r"best_seizure_model_V2.pth"
output_path = r"recording_predictions.mat"

run_inference(
    edf_path, 
    model_path, 
    output_path, 
    threshold=0.5,      # Adjust as needed
    min_len=5,         # Minimum 5-second duration
    single_channel=False,
    eeg_keyword='EEG'
)
```

### Batch Processing with Custom Thresholds

For running inference on multiple files with a specific threshold (e.g., in a research context):

```python
import os
from Inference import run_inference

model_path = "best_seizure_model_V2.pth"
edf_dir = r"M:\Data\seizure_recordings"
threshold = 0.45  # More sensitive
min_duration = 3  # Shorter minimum (in seconds)

for fname in os.listdir(edf_dir):
    if fname.endswith('.edf'):
        edf_path = os.path.join(edf_dir, fname)
        out_path = edf_path.replace('.edf', '_pred.mat')
        run_inference(edf_path, model_path, out_path, 
                      threshold=threshold, min_len=min_duration)
```

---

## Project Structure

```
Seizure detection V2/
├── Inference_GUI.py       # Main GUI application (PyQt5-based)
├── Inference.py          # Core inference functions
├── Training.py            # Model training script
├── SeizureClassifier.py   # Model architecture (Transformer-based)
├── SeizureDataset.py      # PyTorch dataset class
├── Data_compile.py        # Data preprocessing (EDF+MAT → numpy)
├── process_seizures.py    # Seizure master sheet processor
├── Evaluate_Precision_Recall.py  # Evaluation metrics
├── best_seizure_model_V2.pth  # Trained model weights
├── environment.yml       # Conda environment specification
└── README.md
```

---

## Model Architecture

The [`SeizureClassifier`](SeizureClassifier.py:62) is a Transformer-based sequence classifier:

```
Input: [B, win_len=300, channels=3, samples_per_epoch=128]
        ↓
1. CNN Epoch Encoder (per-epoch)
   Conv1d(3→32) → BN → ReLU → MaxPool
   Conv1d(32→64) → BN → ReLU → MaxPool
   Conv1d(64→128) → BN → ReLU → AdaptiveAvgPool
   FC(128→256)
   ↓
   [B*win_len, 256]
        ↓
2. Reshape to [B, win_len, 256]
        ↓
3. Positional Encoding + Transformer Encoder (4 layers, 8 heads)
        ↓
4. Classification Head: Linear(256→128) → ReLU → Dropout → Linear(128→2)
        ↓
Output: [B, win_len, 2] (logits per epoch)
```

Sliding window inference uses a 300-epoch window with 150-epoch step, averaging probabilities across overlapping windows for smooth predictions.