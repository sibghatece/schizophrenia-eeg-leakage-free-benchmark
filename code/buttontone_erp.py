#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
buttontone_erp.py - build the feature cache for the button-tone ERP dataset.

The dataset (Kaggle, broach/button-tone-sz) provides trial-averaged ERPs:
3072 samples (3 s at 1024 Hz, -1500 to +1499 ms) per subject and condition,
81 subjects. Two conditions are used here
    condition 1   the subject presses a button that produces a tone
    condition 2   the subject hears the tone passively

Each subject contributes one observation, so every split over observations is
a split over subjects.

Processing
    1. baseline correction with the mean of the pre-stimulus interval
    2. ERP features per channel, from the full-rate waveforms
         peak amplitude and latency of N100 (80-150 ms), P200 (150-250 ms) and
         P300 (250-500 ms) in both conditions, and the difference in peak
         amplitude between the two conditions
         mean amplitude in 80-250 ms and 250-500 ms in both conditions, and
         their differences
       9 channels x 21 features = 189 features
    3. the waveforms are downsampled by 8 (to 128 Hz) for the Tucker model

Input   <data>/ERPdata.csv and <data>/demographic.csv
Output  <base>/outputs/results_v2/
          bt_X.npy        (subjects, 9, 384)  condition-1 ERPs
          bt_X2.npy       (subjects, 9, 384)  condition-2 ERPs
          bt_y.npy        (subjects,)         0 = control, 1 = patient
          bt_erpfeat.npy  (subjects, 189)     ERP features
          bt_meta.json    channel names, time axis, feature names

Usage   python code/buttontone_erp.py --base /path/to/project --data /path/to/button_tone
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

FS_BT = 1024.0
CHANS = ['Fz', 'FCz', 'Cz', 'FC3', 'FC4', 'C3', 'C4', 'CP3', 'CP4']
DOWNSAMPLE = 8
WINDOWS = {'N100': (80, 150, 'neg'), 'P200': (150, 250, 'pos'), 'P300': (250, 500, 'pos')}
MEAN_WINDOWS = {'early': (80, 250), 'late': (250, 500)}


def peak_in_window(wave, t_ms, lo, hi, sign):
    """Peak amplitude and latency of wave within [lo, hi] ms."""
    m = (t_ms >= lo) & (t_ms <= hi)
    if not m.any():
        return 0.0, 0.0
    seg, tt = wave[m], t_ms[m]
    idx = seg.argmin() if sign == 'neg' else seg.argmax()
    return float(seg[idx]), float(tt[idx])


def erp_features(w1, w2, t_ms):
    """ERP features of one subject. w1, w2: (channels, samples) of conditions 1 and 2."""
    feats, names = [], []
    for ci, ch in enumerate(CHANS):
        for comp, (lo, hi, sgn) in WINDOWS.items():
            a1, l1 = peak_in_window(w1[ci], t_ms, lo, hi, sgn)
            a2, l2 = peak_in_window(w2[ci], t_ms, lo, hi, sgn)
            feats += [a1, l1, a2, l2, a2 - a1]
            names += [f'{ch}_{comp}_amp1', f'{ch}_{comp}_lat1', f'{ch}_{comp}_amp2',
                      f'{ch}_{comp}_lat2', f'{ch}_{comp}_supp']
        for wn, (lo, hi) in MEAN_WINDOWS.items():
            m = (t_ms >= lo) & (t_ms <= hi)
            m1 = float(w1[ci, m].mean()) if m.any() else 0.0
            m2 = float(w2[ci, m].mean()) if m.any() else 0.0
            feats += [m1, m2, m2 - m1]
            names += [f'{ch}_{wn}_mean1', f'{ch}_{wn}_mean2', f'{ch}_{wn}_meansupp']
    return np.array(feats, dtype=np.float32), names


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--base', required=True, help='project folder; the cache goes to <base>/outputs/results_v2')
    ap.add_argument('--data', default=None, help='folder with ERPdata.csv and demographic.csv '
                                                 '(default <base>/button_tone)')
    args = ap.parse_args()
    root = args.data or os.path.join(args.base, 'button_tone')
    out_dir = os.path.join(args.base, 'outputs', 'results_v2')
    erp_path = os.path.join(root, 'ERPdata.csv')
    demo_path = os.path.join(root, 'demographic.csv')
    for p in (erp_path, demo_path):
        if not os.path.exists(p):
            sys.exit(f'ERROR: {p} not found.')
    os.makedirs(out_dir, exist_ok=True)

    demo = pd.read_csv(demo_path)
    demo.columns = [c.strip() for c in demo.columns]
    label = dict(zip(demo['subject'].astype(int), demo['group'].astype(int)))   # 0 = HC, 1 = SZ

    df = pd.read_csv(erp_path)
    df.columns = [c.strip() for c in df.columns]
    missing = [c for c in CHANS if c not in df.columns]
    if missing:
        sys.exit(f'ERROR: channels missing from ERPdata.csv: {missing}')

    subs = sorted(df['subject'].unique())
    first = df[(df['subject'] == subs[0]) & (df['condition'] == 1)]
    t_full = np.sort(first['time_ms'].unique())
    t_ds = t_full[::DOWNSAMPLE]
    T = len(t_ds)

    X1 = np.zeros((len(subs), len(CHANS), T), np.float32)
    X2 = np.zeros((len(subs), len(CHANS), T), np.float32)
    y = np.zeros(len(subs), int)
    feats, fnames, keep = [], None, []
    for s in subs:
        if s not in label:
            print(f'  [skip] subject {s}: no label')
            continue
        d1 = df[(df['subject'] == s) & (df['condition'] == 1)].sort_values('time_ms')
        d2 = df[(df['subject'] == s) & (df['condition'] == 2)].sort_values('time_ms')
        if len(d1) == 0 or len(d2) == 0:
            print(f'  [skip] subject {s}: condition 1 or 2 missing')
            continue
        w1 = d1[CHANS].to_numpy(np.float64).T
        w2 = d2[CHANS].to_numpy(np.float64).T
        pre = t_full < 0
        w1 -= w1[:, pre].mean(axis=1, keepdims=True)
        w2 -= w2[:, pre].mean(axis=1, keepdims=True)
        fv, nm = erp_features(w1, w2, t_full)
        fnames = fnames or nm
        feats.append(fv)
        X1[len(keep)] = w1[:, ::DOWNSAMPLE].astype(np.float32)
        X2[len(keep)] = w2[:, ::DOWNSAMPLE].astype(np.float32)
        y[len(keep)] = label[s]
        keep.append(s)

    n = len(keep)
    X1, X2, y = X1[:n], X2[:n], y[:n]
    feats = np.vstack(feats)
    np.save(os.path.join(out_dir, 'bt_X.npy'), X1)
    np.save(os.path.join(out_dir, 'bt_X2.npy'), X2)
    np.save(os.path.join(out_dir, 'bt_y.npy'), y)
    np.save(os.path.join(out_dir, 'bt_erpfeat.npy'), feats)
    meta = dict(channels=CHANS, n_subjects=n, T=T, fs_effective=FS_BT / DOWNSAMPLE, downsample=DOWNSAMPLE,
                times_ms=t_ds.tolist(), erp_feature_names=fnames, label_map={'0': 'HC', '1': 'SZ'},
                conditions_used=[1, 2], note='trial-averaged ERP; temporal basis')
    with open(os.path.join(out_dir, 'bt_meta.json'), 'w') as f:
        json.dump(meta, f, indent=1)
    print(f'cache written for {n} subjects (HC = {int((y == 0).sum())}, SZ = {int((y == 1).sum())}), '
          f'{feats.shape[1]} ERP features, tensor {X1.shape}')


if __name__ == '__main__':
    main()
