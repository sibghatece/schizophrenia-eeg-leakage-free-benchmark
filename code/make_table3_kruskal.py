#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
make_table3_kruskal.py - Kruskal-Wallis statistics of nine channel-averaged
features for the RepOD and MSU datasets (Table 3 of the paper).

For every epoch the script computes
    Hjorth activity, mobility and complexity        (mean over channels)
    log band power in delta, theta, alpha, beta and gamma, from the Welch
    spectrum of each channel                        (mean over channels)
    mean Pearson correlation over all channel pairs
and compares patients with controls by the Kruskal-Wallis H-test.

The statistics are computed once on all epochs to describe the group
differences. They are not used for classification, where the selection is
repeated on the training data of each fold.

Input   <base>/outputs/results/{repod,msu}_X.npy and _y.npy
        (written by build_epoch_cache.py)
Output  results/Table3_kruskal.csv

Usage   python code/make_table3_kruskal.py --base /path/to/project
"""
import argparse
import csv
import os

import numpy as np
from scipy import signal as sig
from scipy.stats import kruskal

HERE = os.path.dirname(os.path.abspath(__file__))
FS = {'repod': 250, 'msu': 128}          # sampling rate of each dataset in Hz
BANDS = {'Delta': (0.5, 4), 'Theta': (4, 8), 'Alpha': (8, 13), 'Beta': (13, 30), 'Gamma': (30, 45)}
FEATURES = (['Hjorth Activity', 'Hjorth Mobility', 'Hjorth Complexity'] +
            [f'{b} Band Power' for b in BANDS] + ['Mean Channel Correlation'])
BLOCK = 256                               # epochs processed at a time


def block_features(E, fs):
    """Channel-averaged features of a block of epochs. E: (epochs, channels, samples)."""
    dx = np.diff(E, axis=2)
    ddx = np.diff(dx, axis=2)
    v0 = E.var(axis=2) + 1e-12
    v1 = dx.var(axis=2) + 1e-12
    v2 = ddx.var(axis=2) + 1e-12
    mob = np.sqrt(v1 / v0)
    comp = np.sqrt(v2 / v1) / (mob + 1e-12)
    out = {'Hjorth Activity': v0.mean(axis=1), 'Hjorth Mobility': mob.mean(axis=1),
           'Hjorth Complexity': comp.mean(axis=1)}
    f, P = sig.welch(E, fs=fs, nperseg=min(E.shape[2], 256), axis=2)
    for b, (lo, hi) in BANDS.items():
        m = (f >= lo) & (f < hi)
        out[f'{b} Band Power'] = np.log(1.0 + P[:, :, m].mean(axis=2)).mean(axis=1)
    iu = np.triu_indices(E.shape[1], k=1)
    Ec = E - E.mean(axis=2, keepdims=True)
    R = np.einsum('ncl,nml->ncm', Ec, Ec)
    d = np.sqrt(np.einsum('ncc->nc', R))
    R = R / (d[:, :, None] * d[:, None, :])
    out['Mean Channel Correlation'] = np.nanmean(R[:, iu[0], iu[1]], axis=1)
    return out


def dataset_stats(base, ds):
    X = np.load(os.path.join(base, 'outputs', 'results', f'{ds}_X.npy'), mmap_mode='r')
    y = np.load(os.path.join(base, 'outputs', 'results', f'{ds}_y.npy')).astype(int)
    acc = {k: [] for k in FEATURES}
    for s in range(0, X.shape[0], BLOCK):
        blk = block_features(np.asarray(X[s:s + BLOCK], dtype=np.float64), FS[ds])
        for k in FEATURES:
            acc[k].append(blk[k])
    stats = {}
    for k in FEATURES:
        v = np.concatenate(acc[k])
        H, p = kruskal(v[y == 1], v[y == 0])
        stats[k] = (float(H), float(p))
    return stats


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--base', required=True, help='project folder with outputs/results/*_X.npy')
    ap.add_argument('--out', default=os.path.join(HERE, '..', 'results', 'Table3_kruskal.csv'))
    args = ap.parse_args()
    res = {ds: dataset_stats(args.base, ds) for ds in ('repod', 'msu')}
    with open(args.out, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['Feature', 'RepOD H-stat', 'RepOD p-value', 'MSU H-stat', 'MSU p-value'])
        for k in FEATURES:
            (h1, p1), (h2, p2) = res['repod'][k], res['msu'][k]
            w.writerow([k, f'{h1:.2f}', f'{p1:.3g}', f'{h2:.2f}', f'{p2:.3g}'])
            print(f'{k:26s} RepOD H={h1:8.2f} p={p1:.3g}   MSU H={h2:8.2f} p={p2:.3g}')
    print('saved', os.path.abspath(args.out))


if __name__ == '__main__':
    main()
