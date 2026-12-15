#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
wilcoxon_significance.py - paired two-sided Wilcoxon signed-rank tests on the
per-fold accuracies of the soft-voting ensemble (Table 7 of the paper).

The combined configuration C3 (raw-domain + CC-Tucker features) is compared with
the raw baseline B1 and with connectivity alone A2, for RepOD and MSU under
leave-one-subject-out (LOSO) and grouped 10-fold (GKF-10) cross-validation.
The folds are the same for all configurations, so the per-fold accuracies are
paired. Folds with equal accuracy are dropped by the test.

Input   results/v3_<dataset>_spectral_ablation_..._metrics.json
Output  results/Table7_wilcoxon.csv

Usage   python code/wilcoxon_significance.py
"""
import argparse
import csv
import json
import os

import numpy as np
from scipy.stats import wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = {'RepOD': 'v3_repod_spectral_ablation_b5_pooled_ceil_20260725_0351_metrics.json',
       'MSU': 'v3_msu_spectral_ablation_b5_pooled_ceil_20260725_1032_metrics.json'}
COMPARISONS = [('C3', 'B1'), ('C3', 'A2')]
ALPHA = 0.05


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--results', default=os.path.join(HERE, '..', 'results'))
    args = ap.parse_args()
    rows = []
    for ds, fn in SRC.items():
        with open(os.path.join(args.results, fn)) as f:
            d = json.load(f)
        for a, b in COMPARISONS:
            for proto, lab in (('loso', 'LOSO'), ('gkf', 'GKF-10')):
                x = np.asarray(d[a][proto]['ENSEMBLE']['per_fold'], float)
                y = np.asarray(d[b][proto]['ENSEMBLE']['per_fold'], float)
                diff = x - y
                stat, p = wilcoxon(x, y, zero_method='wilcox', alternative='two-sided')
                rows.append([f'{a} vs {b}', ds, lab, len(x), int((diff > 0).sum()), int((diff < 0).sum()),
                             int((diff == 0).sum()), f'{diff.mean():+.2f}', f'{stat:.1f}', f'{p:.4f}',
                             'Yes' if p < ALPHA else 'No'])
                print(f'{a} vs {b}  {ds:5s} {lab:6s}  folds {len(x):2d}  mean difference {diff.mean():+6.2f}  '
                      f'W = {stat:6.1f}  p = {p:.4f}  {"significant" if p < ALPHA else "not significant"}')
    out = os.path.join(args.results, 'Table7_wilcoxon.csv')
    with open(out, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['Comparison', 'Dataset', 'Protocol', 'Folds', 'Wins', 'Losses', 'Ties',
                    'Mean difference (percentage points)', 'W-statistic', 'p-value', 'Significant at 0.05'])
        w.writerows(rows)
    print('saved', os.path.abspath(out))


if __name__ == '__main__':
    main()
