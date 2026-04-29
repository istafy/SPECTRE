"""
Precision-Recall Curve Evaluation for Seizure Detection

This script evaluates the seizure detection model using event-based overlap agreement.
For each confidence threshold, detected events are matched to reference events based on
temporal overlap - any detected event that overlaps with a reference event is considered
a true positive.

Usage:
    python Evaluate_Precision_Recall.py
"""

import os
import numpy as np
import pandas as pd
import scipy.io as sio
import torch
import mne
from tqdm import tqdm
from scipy.signal import resample_poly, butter, filtfilt

from SeizureClassifier import SeizureClassifier
from Inference import sliding_window_inference, ensure_duration_filter


def bandpass_filter(data, lowcut, highcut, fs, order=4):
    """Bandpass filter for EEG/EMG signals."""
    nyquist = 0.5 * fs
    low = lowcut / nyquist
    high = highcut / nyquist
    b, a = butter(order, [low, high], btype='band')
    return filtfilt(b, a, data)


def normalize(data):
    """Z-score normalization."""
    return (data - np.mean(data)) / (np.std(data) + 1e-8)


def load_and_preprocess(edf_path, target_fs=128, keywords=['LP', 'RF', 'EMG']):
    """
    Load EDF file and preprocess for model inference.
    
    Parameters
    ----------
    edf_path : str
        Path to EDF file
    target_fs : int
        Target sampling rate (default: 128)
    keywords : list
        Channel keywords for LP, RF, EMG
        
    Returns
    -------
    model_input : np.ndarray
        Preprocessed data ready for model inference [n_epochs, 3, target_fs]
    fs : int
        Original sampling rate
    start_time : datetime
        Recording start time
    """
    raw = mne.io.read_raw_edf(edf_path, preload=True, verbose=False)
    fs = int(raw.info['sfreq'])
    start_time = raw.info.get('meas_date', None)
    ch_names = raw.ch_names
    
    lp_kw, rf_kw, emg_kw = keywords
    
    # Extract channels individually to guarantee order: [LP, RF, EMG]
    lp_ch = next((ch for ch in ch_names if lp_kw in ch), None)
    rf_ch = next((ch for ch in ch_names if rf_kw in ch), None)
    emg_ch = next((ch for ch in ch_names if emg_kw in ch), None)
    
    if not all([lp_ch, rf_ch, emg_ch]):
        raise ValueError(f"Missing channels. Found: {ch_names}")
    
    data = np.vstack([
        raw.get_data(picks=lp_ch)[0],
        raw.get_data(picks=rf_ch)[0],
        raw.get_data(picks=emg_ch)[0]
    ])
    del raw
    
    # Filter and downsample
    processed_downsampled = []
    for c in range(data.shape[0]):
        ch_data = data[c]
        if c < 2:
            ch_filt = bandpass_filter(ch_data, 0.5, 30, fs)
        else:
            ch_filt = bandpass_filter(ch_data, 5, 50, fs)
        
        if fs != target_fs:
            ch_res = resample_poly(ch_filt, up=target_fs, down=fs)
        else:
            ch_res = ch_filt.copy()
        
        processed_downsampled.append(normalize(ch_res))
    
    del data
    
    model_input = np.stack(processed_downsampled, axis=0)
    n_epochs = model_input.shape[1] // target_fs
    model_input = model_input[:, :n_epochs * target_fs]
    model_input = model_input.reshape(3, n_epochs, target_fs).transpose(1, 0, 2)
    
    return model_input, fs, start_time


def load_reference_events(mat_path):
    """
    Load reference seizure events from a MAT file.
    
    Parameters
    ----------
    mat_path : str
        Path to the _Confirmed_Seizures.mat file
        
    Returns
    -------
    events : list of dict
        List of {'start': float, 'end': float} dictionaries
    """
    if not os.path.exists(mat_path):
        return []
    
    data = sio.loadmat(mat_path)
    if 'start_s' not in data or 'end_s' not in data:
        return []
    
    starts = data['start_s'].flatten()
    ends = data['end_s'].flatten()
    
    events = []
    for s, e in zip(starts, ends):
        events.append({'start': float(s), 'end': float(e)})
    
    return events


def events_overlap(ev1_start, ev1_end, ev2_start, ev2_end):
    """
    Check if two events overlap temporally.
    Any overlap (not just containment) counts as overlap.
    """
    return (ev1_start < ev2_end) and (ev1_end > ev2_start)


def match_detected_to_reference(detected_events, reference_events):
    """
    Match detected events to reference events based on overlap.
    Each reference event can only be matched once (to the first overlapping detected).
    
    Returns
    -------
    tp : int
        Number of true positives (detected events that overlap with reference)
    fp : int
        Number of false positives (detected events that don't overlap with any reference)
    fn : int
        Number of false negatives (reference events not matched by any detected event)
    """
    if not reference_events:
        # No reference events - all detected are false positives
        return 0, len(detected_events), 0
    
    if not detected_events:
        # No detected events - all reference are false negatives
        return 0, 0, len(reference_events)
    
    # Track which reference events have been matched
    reference_matched = [False] * len(reference_events)
    
    tp = 0
    for det_ev in detected_events:
        matched = False
        for i, ref_ev in enumerate(reference_events):
            if not reference_matched[i]:
                if events_overlap(det_ev['start'], det_ev['end'], 
                                  ref_ev['start'], ref_ev['end']):
                    reference_matched[i] = True
                    tp += 1
                    matched = True
                    break
        # No need to track FP separately for PR calculation
    
    fp = len(detected_events) - tp
    fn = sum(1 for m in reference_matched if not m)
    
    return tp, fp, fn


def extract_events_from_pred(pred_labels, merge_gap=30):
    """
    Extract event list from binary prediction array.
    
    Parameters
    ----------
    pred_labels : np.ndarray
        Binary predictions (1 = seizure, 0 = non-seizure)
    merge_gap : int
        Gap in seconds to merge nearby events
        
    Returns
    -------
    events : list of dict
        List of {'start': float, 'end': float} dictionaries
    """
    events = []
    i = 0
    while i < len(pred_labels):
        if pred_labels[i] == 1:
            start = i
            while i < len(pred_labels) and pred_labels[i] == 1:
                i += 1
            
            if events and (start - events[-1]['end']) <= merge_gap:
                events[-1]['end'] = float(i)
            else:
                events.append({'start': float(start), 'end': float(i)})
        else:
            i += 1
    return events


def compute_pr_at_threshold(seizure_probs, reference_events, threshold, min_len=5):
    """
    Compute precision, recall, F1 at a given threshold.
    
    Parameters
    ----------
    seizure_probs : np.ndarray
        Probability of seizure for each epoch (1D array)
    reference_events : list of dict
        Reference seizure events
    threshold : float
        Confidence threshold for detection
    min_len : int
        Minimum event duration in seconds
        
    Returns
    -------
    precision, recall, f1, tp, fp, fn : tuple
    """
    # Apply threshold
    pred = (seizure_probs > threshold).astype(int)
    
    # Apply minimum duration filter
    pred = ensure_duration_filter(pred, min_len=min_len)
    
    # Extract detected events
    detected_events = extract_events_from_pred(pred)
    
    # Match and compute metrics
    tp, fp, fn = match_detected_to_reference(detected_events, reference_events)
    
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    
    return precision, recall, f1, tp, fp, fn


def evaluate_recordings(excel_path, model_path, thresholds=None, min_len=5, 
                        channel_keywords=['LP', 'RF', 'EMG']):
    """
    Evaluate model performance across all recordings in the Excel file.
    
    Parameters
    ----------
    excel_path : str
        Path to Cleaned_Seizures_V2.xlsx
    model_path : str
        Path to model weights (.pth)
    thresholds : list
        List of confidence thresholds to evaluate
    min_len : int
        Minimum seizure duration in seconds
    channel_keywords : list
        Channel keywords for [LP, RF, EMG]
        
    Returns
    -------
    results_df : pd.DataFrame
        Results for each recording at each threshold
    summary_df : pd.DataFrame
        Aggregated PR curve data
    """
    if thresholds is None:
        thresholds = np.arange(0.1, 1.0, 0.05)
    
    # Load Excel
    df = pd.read_excel(excel_path)
    print(f"Loaded {len(df)} recordings from {excel_path}")
    
    # Load model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    model = SeizureClassifier(in_channels=3, samples_per_epoch=128,
                              d_model=256, nhead=8, num_layers=4)
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device))
    else:
        print(f"Warning: Model not found at {model_path}")
        return None, None
    model.to(device).eval()
    
    # Storage for per-recording results
    all_results = []
    
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Evaluating recordings"):
        edf_path = row['File Path']
        recording_id = row['Recording Identifier']
        
        # Skip if EDF path is not a valid string
        if not isinstance(edf_path, str):
            print(f"Invalid EDF path (not a string): {edf_path}")
            continue
        
        # Get MAT path (same directory, same base name + _Confirmed_Seizures.mat)
        mat_path = edf_path.replace('.edf', '_Confirmed_Seizures.mat')
        
        # Skip if EDF doesn't exist
        if not os.path.exists(edf_path):
            print(f"EDF not found: {edf_path}")
            continue
        
        # Load reference events
        reference_events = load_reference_events(mat_path)
        if not reference_events:
            print(f"No reference events for {recording_id} (MAT: {mat_path})")
            # Continue but note this
            n_ref = 0
        else:
            n_ref = len(reference_events)
        
        try:
            # Load and preprocess
            model_input, fs, start_time = load_and_preprocess(edf_path, keywords=channel_keywords)
            
            # Run inference
            with torch.no_grad():
                avg_probs = sliding_window_inference(model, model_input, device=device)
            
            seizure_probs = avg_probs[:, 1]
            
            # Evaluate at each threshold
            for threshold in thresholds:
                prec, rec, f1, tp, fp, fn = compute_pr_at_threshold(
                    seizure_probs, reference_events, threshold, min_len
                )
                
                all_results.append({
                    'recording_id': recording_id,
                    'edf_path': edf_path,
                    'n_reference_events': n_ref,
                    'threshold': threshold,
                    'precision': prec,
                    'recall': rec,
                    'f1': f1,
                    'tp': tp,
                    'fp': fp,
                    'fn': fn
                })
                
        except Exception as e:
            print(f"Error processing {recording_id}: {e}")
            continue
    
    # Convert to DataFrame
    results_df = pd.DataFrame(all_results)
    
    # Compute aggregated PR curve
    summary = results_df.groupby('threshold').agg({
        'tp': 'sum',
        'fp': 'sum',
        'fn': 'sum',
        'precision': 'mean',
        'recall': 'mean',
        'f1': 'mean'
    }).reset_index()
    
    # Recalculate aggregate precision/recall
    summary['precision_agg'] = summary['tp'] / (summary['tp'] + summary['fp'])
    summary['recall_agg'] = summary['tp'] / (summary['tp'] + summary['fn'])
    summary['f1_agg'] = (2 * summary['precision_agg'] * summary['recall_agg'] / 
                         (summary['precision_agg'] + summary['recall_agg'] + 1e-10))
    
    return results_df, summary


def plot_pr_curve(summary_df, save_path=None):
    """
    Plot precision-recall curve.
    
    Parameters
    ----------
    summary_df : pd.DataFrame
        Summary DataFrame with threshold, precision_agg, recall_agg columns
    save_path : str, optional
        Path to save the plot
    """
    import matplotlib.pyplot as plt
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # PR Curve
    ax1 = axes[0]
    ax1.plot(summary_df['recall_agg'], summary_df['precision_agg'], 'b-o', markersize=4)
    ax1.set_xlabel('Recall')
    ax1.set_ylabel('Precision')
    ax1.set_title('Precision-Recall Curve')
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim([0, 1])
    ax1.set_ylim([0, 1.05])
    
    # Add threshold annotations at some points
    for _, row in summary_df.iterrows():
        if row['threshold'] in [0.3, 0.5, 0.7, 0.9]:
            ax1.annotate(f'{row["threshold"]:.1f}', 
                        (row['recall_agg'], row['precision_agg']),
                        textcoords="offset points", xytext=(5, 5), fontsize=8)
    
    # Precision/Recall vs Threshold
    ax2 = axes[1]
    ax2.plot(summary_df['threshold'], summary_df['precision_agg'], 'b-o', markersize=4, label='Precision')
    ax2.plot(summary_df['threshold'], summary_df['recall_agg'], 'r-s', markersize=4, label='Recall')
    ax2.plot(summary_df['threshold'], summary_df['f1_agg'], 'g-^', markersize=4, label='F1')
    ax2.set_xlabel('Confidence Threshold')
    ax2.set_ylabel('Score')
    ax2.set_title('Metrics vs Threshold')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim([0, 1])
    ax2.set_ylim([0, 1.05])
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Plot saved to {save_path}")
    
    plt.show()


if __name__ == "__main__":
    import argparse
    import matplotlib.pyplot as plt
    
    parser = argparse.ArgumentParser(description='Evaluate seizure detection PR curve')
    parser.add_argument('--excel', '-e', 
                       default=r'm:\Alex\Python\Seizure detection V2\Cleaned_Seizures_V2.xlsx',
                       help='Path to Cleaned_Seizures_V2.xlsx')
    parser.add_argument('--model', '-m',
                       default=r'm:\Alex\Python\Seizure detection V2\best_seizure_model_V2.pth',
                       help='Path to model weights')
    parser.add_argument('--output', '-o',
                       default=r'm:\Alex\Python\Seizure detection V2\pr_curve_results.xlsx',
                       help='Path to save results Excel')
    parser.add_argument('--plot', '-p',
                       default=None,
                       help='Path to save plot (if None, shows plot)')
    parser.add_argument('--min-len', type=int, default=5,
                       help='Minimum seizure duration in seconds')
    args = parser.parse_args()
    
    # Define thresholds to evaluate (finer granularity)
    thresholds = np.arange(0.05, 0.96, 0.02)
    
    print("=" * 60)
    print("Seizure Detection Precision-Recall Evaluation")
    print("=" * 60)
    
    # Run evaluation
    results_df, summary_df = evaluate_recordings(
        args.excel, args.model, 
        thresholds=thresholds, 
        min_len=args.min_len,
        channel_keywords=['LP', 'RF', 'EMG']
    )
    
    if results_df is not None:
        # Create summary sheet with key metrics
        n_files = results_df['recording_id'].nunique()
        # Sum unique recordings' reference events (not per-threshold rows)
        n_ref_events = results_df.groupby('recording_id')['n_reference_events'].first().sum()
        
        # Find best F1, Precision, Recall
        best_f1_idx = summary_df['f1_agg'].idxmax()
        best_prec_idx = summary_df['precision_agg'].idxmax()
        best_rec_idx = summary_df['recall_agg'].idxmax()
        
        summary_sheet = pd.DataFrame({
            'Metric': ['Files Evaluated', 'Total Reference Events',
                      'Best F1', 'Best F1 Threshold',
                      'Best Precision', 'Best Precision Threshold',
                      'Best Recall', 'Best Recall Threshold'],
            'Value': [
                n_files,
                int(n_ref_events),
                f"{summary_df.loc[best_f1_idx, 'f1_agg']:.3f}",
                f"{summary_df.loc[best_f1_idx, 'threshold']:.2f}",
                f"{summary_df.loc[best_prec_idx, 'precision_agg']:.3f}",
                f"{summary_df.loc[best_prec_idx, 'threshold']:.2f}",
                f"{summary_df.loc[best_rec_idx, 'recall_agg']:.3f}",
                f"{summary_df.loc[best_rec_idx, 'threshold']:.2f}"
            ]
        })
        
        # Save both sheets to Excel
        with pd.ExcelWriter(args.output, engine='openpyxl') as writer:
            results_df.to_excel(writer, sheet_name='All Results', index=False)
            summary_df.to_excel(writer, sheet_name='PR Curve', index=False)
            summary_sheet.to_excel(writer, sheet_name='Summary', index=False)
        
        print(f"\nResults saved to {args.output}")
        
        # Print brief summary to console
        n_ref_unique = results_df.groupby('recording_id')['n_reference_events'].first().sum()
        print(f"\nEvaluated {n_files} files with {int(n_ref_unique)} total reference events")
        print(f"Best F1: {summary_df.loc[best_f1_idx, 'f1_agg']:.3f} at threshold {summary_df.loc[best_f1_idx, 'threshold']:.2f}")
        print(f"Best Precision: {summary_df.loc[best_prec_idx, 'precision_agg']:.3f} at threshold {summary_df.loc[best_prec_idx, 'threshold']:.2f}")
        print(f"Best Recall: {summary_df.loc[best_rec_idx, 'recall_agg']:.3f} at threshold {summary_df.loc[best_rec_idx, 'threshold']:.2f}")
        
        # Plot both PR curve and Metrics vs Threshold
        import matplotlib.pyplot as plt
        plot_save = args.plot if args.plot else None
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Left: PR Curve
        ax1 = axes[0]
        ax1.plot(summary_df['recall_agg'], summary_df['precision_agg'], 'b-o', markersize=5)
        
        # Annotate key thresholds
        for _, row in summary_df.iterrows():
            if row['threshold'] % 0.2 < 0.025:
                ax1.annotate(f'{row["threshold"]:.1f}',
                           (row['recall_agg'], row['precision_agg']),
                           textcoords="offset points", xytext=(5, 5), fontsize=9)
        
        ax1.set_xlabel('Recall', fontsize=12)
        ax1.set_ylabel('Precision', fontsize=12)
        ax1.set_title('Precision-Recall Curve', fontsize=14)
        ax1.grid(True, alpha=0.3)
        ax1.set_xlim([0, 1])
        ax1.set_ylim([0, 1.05])
        
        # Right: Precision/Recall/F1 vs Threshold
        ax2 = axes[1]
        ax2.plot(summary_df['threshold'], summary_df['precision_agg'], 'b-o', markersize=4, label='Precision')
        ax2.plot(summary_df['threshold'], summary_df['recall_agg'], 'r-s', markersize=4, label='Recall')
        ax2.plot(summary_df['threshold'], summary_df['f1_agg'], 'g-^', markersize=4, label='F1')
        ax2.set_xlabel('Confidence Threshold', fontsize=12)
        ax2.set_ylabel('Score', fontsize=12)
        ax2.set_title('Metrics vs Threshold', fontsize=14)
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        ax2.set_xlim([0, 1])
        ax2.set_ylim([0, 1.05])
        
        plt.tight_layout()
        
        if plot_save:
            plt.savefig(plot_save, dpi=150, bbox_inches='tight')
            print(f"\nPlot saved to {plot_save}")
        else:
            plt.show()
    else:
        print("Evaluation failed - check model path and Excel file")