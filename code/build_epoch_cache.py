#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
build_epoch_cache.py - read the raw RepOD and MSU recordings, preprocess them
and save the epoch arrays that cc_tucker_v4.py loads.

Steps for every recording
    1. keep the 16 channels common to both datasets
       (F7, F3, F4, F8, T3, C3, Cz, C4, T4, T5, P3, Pz, P4, T6, O1, O2)
    2. zero-phase fourth-order Butterworth band-pass filter, 0.5 to 45 Hz
    3. zero-phase 50 Hz notch filter (Q = 30)
    4. z-score of each channel over the whole recording
    5. 4 s epochs with 50% overlap

Output, in <base>/outputs/results/
    repod_X.npy             (n_epochs, 16, 1000) float64
    repod_y.npy             (n_epochs,)  1 = schizophrenia, 0 = healthy control
    repod_subject_ids.npy   subject index of every RepOD epoch
    msu_X.npy               (n_epochs, 16, 512) float64
    msu_y.npy               (n_epochs,)
Epochs are stored subject by subject, in the order in which the files are read.

Expected layout of the raw data
    <base>/repOD_dataset/**/h01.edf ... h14.edf   (controls)
    <base>/repOD_dataset/**/s01.edf ... s14.edf   (patients)
    <base>/MSU_Dataset/sch/*.eea                  (patients)
    <base>/MSU_Dataset/norm/*.eea                 (controls)

Usage
    python code/build_epoch_cache.py --base /path/to/project
    python code/build_epoch_cache.py --base /path/to/project --dataset msu
"""
import argparse
import os
from pathlib import Path

import numpy as np
from scipy import signal

FS = {'repod': 250, 'msu': 128}
EP_SEC = 4.0
OVERLAP = 0.5
MSU_SECONDS = 60
COMMON_CH = ['F7', 'F3', 'F4', 'F8', 'T3', 'C3', 'Cz', 'C4',
             'T4', 'T5', 'P3', 'Pz', 'P4', 'T6', 'O1', 'O2']
EPS = 1e-9


def preprocess(data, fs):
    """Band-pass, notch and per-channel z-score. data: (channels, samples)."""
    data = np.nan_to_num(data, nan=0.)
    hi = min(45., fs / 2. - 1.)
    b, a = signal.butter(4, [0.5 / (fs / 2), hi / (fs / 2)], btype='band')
    data = signal.filtfilt(b, a, data, axis=1)
    if fs >= 100:
        b2, a2 = signal.iirnotch(50., Q=30, fs=fs)
        data = signal.filtfilt(b2, a2, data, axis=1)
    mu = np.mean(data, axis=1, keepdims=True)
    sd = np.std(data, axis=1, keepdims=True) + EPS
    return np.nan_to_num((data - mu) / sd, nan=0.)


def make_epochs(data, fs):
    """Cut (channels, samples) into (epochs, channels, samples per epoch)."""
    ep = int(EP_SEC * fs)
    step = int(ep * (1. - OVERLAP))
    starts = range(0, data.shape[1] - ep + 1, step)
    return np.array([data[:, s:s + ep] for s in starts])


def n_epochs(n_samples, fs):
    ep = int(EP_SEC * fs)
    step = int(ep * (1. - OVERLAP))
    return 0 if n_samples < ep else (n_samples - ep) // step + 1


def repod_files(base):
    """(path, label) of every RepOD recording; h = control, s = patient."""
    files = sorted(Path(base, 'repOD_dataset').glob('**/*.edf'))
    if not files:
        raise FileNotFoundError(f'no EDF files under {Path(base, "repOD_dataset")}')
    return [(fp, 1 if fp.stem.startswith('s') else 0) for fp in files]


def load_repod(fp):
    """One RepOD recording as (16, samples) in microvolts, channels in COMMON_CH order."""
    import mne
    raw = mne.io.read_raw_edf(str(fp), preload=True, verbose=False)
    missing = [ch for ch in COMMON_CH if ch not in raw.ch_names]
    if missing:
        raise ValueError(f'{fp.name}: channels missing {missing}')
    idx = [raw.ch_names.index(ch) for ch in COMMON_CH]
    data = raw.get_data()[idx] * 1e6
    return np.nan_to_num(data, nan=0., posinf=0., neginf=0.)


def msu_files(base):
    """(path, label) of every MSU recording, patients first."""
    sch = sorted(Path(base, 'MSU_Dataset', 'sch').glob('*.eea'))
    norm = sorted(Path(base, 'MSU_Dataset', 'norm').glob('*.eea'))
    if not sch or not norm:
        raise FileNotFoundError(f'no .eea files under {Path(base, "MSU_Dataset")}')
    return [(f, 1) for f in sch] + [(f, 0) for f in norm]


def load_msu(fp):
    """One MSU recording as (16, 7680).

    Each .eea file is plain text with one value per line. The 16 channels are
    stored one after another, 7680 samples (60 s at 128 Hz) per channel.
    """
    n_samp = FS['msu'] * MSU_SECONDS
    arr = np.genfromtxt(fp, invalid_raise=False).flatten()
    arr = arr[np.isfinite(arr)]
    if len(arr) < len(COMMON_CH) * n_samp:
        raise ValueError(f'{fp.name}: {len(arr)} values, expected {len(COMMON_CH) * n_samp}')
    data = arr[:len(COMMON_CH) * n_samp].reshape(len(COMMON_CH), n_samp)
    return np.nan_to_num(data, nan=0., posinf=0., neginf=0.)


def build(dataset, base, out_dir):
    fs = FS[dataset]
    files = repod_files(base) if dataset == 'repod' else msu_files(base)
    loader = load_repod if dataset == 'repod' else load_msu
    # first pass: number of epochs per recording, so that the array can be
    # written to disk subject by subject
    if dataset == 'repod':
        import mne
        counts = [n_epochs(mne.io.read_raw_edf(str(fp), preload=False, verbose=False).n_times, fs)
                  for fp, _ in files]
    else:
        counts = [n_epochs(FS['msu'] * MSU_SECONDS, fs)] * len(files)
    n = int(sum(counts))
    Xp = os.path.join(out_dir, f'{dataset}_X.npy')
    X = np.lib.format.open_memmap(Xp, mode='w+', dtype=np.float64,
                                  shape=(n, len(COMMON_CH), int(EP_SEC * fs)))
    y = np.zeros(n, dtype=int)
    sid = np.zeros(n, dtype=np.int32)
    c = 0
    for si, ((fp, label), k) in enumerate(zip(files, counts)):
        ep = make_epochs(preprocess(loader(fp), fs), fs)
        assert len(ep) == k, (fp.name, len(ep), k)
        X[c:c + k] = ep
        y[c:c + k] = label
        sid[c:c + k] = si
        c += k
        print(f'  {dataset} {fp.stem}: label {label}, {k} epochs')
    X.flush()
    np.save(os.path.join(out_dir, f'{dataset}_y.npy'), y)
    if dataset == 'repod':
        np.save(os.path.join(out_dir, 'repod_subject_ids.npy'), sid)
    print(f'  saved {Xp}  shape {X.shape}  (SZ epochs {int((y == 1).sum())}, HC epochs {int((y == 0).sum())})')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--base', required=True, help='project folder that holds the raw data')
    ap.add_argument('--dataset', default='both', choices=['repod', 'msu', 'both'])
    args = ap.parse_args()
    out_dir = os.path.join(args.base, 'outputs', 'results')
    os.makedirs(out_dir, exist_ok=True)
    for ds in (['repod', 'msu'] if args.dataset == 'both' else [args.dataset]):
        build(ds, args.base, out_dir)


if __name__ == '__main__':
    main()
