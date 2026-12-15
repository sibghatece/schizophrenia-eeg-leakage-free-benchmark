#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
make_figures_v5.py - draw the result figures (Figs. 2 to 19) from the files in
the results/ folder of this repository.

Inputs (all in results/)
    v3_<dataset>_spectral_ablation_..._metrics.json   subject-wise metrics of all
                                                      configurations (RepOD, MSU)
    v3_<dataset>_..._C3_ensemble_predictions.json     true labels and ensemble
                                                      probabilities of C3, used
                                                      for the ROC curves
    bt_result_r8_20_6_lam0.05.json                    button-tone metrics
    v4_msu_spectral_ranksweep_..._metrics.json        rank sweep (MSU, LOSO)
    v4_<dataset>_<basis>_main_both_..._fig9_*.json    spectral and temporal slab runs

Every figure is saved as SVG and as 600 dpi PNG, named by figure number.

Usage
    python code/make_figures_v5.py                       # reads results/, writes figures/
    python code/make_figures_v5.py --results DIR --out DIR
"""
import argparse
import glob
import json
import os

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument('--results', default=os.path.join(HERE, '..', 'results'))
ap.add_argument('--out', default=os.path.join(HERE, '..', 'figures'))
args = ap.parse_args()

RES = os.path.abspath(args.results)
FIG = os.path.abspath(args.out)
os.makedirs(FIG, exist_ok=True)

V3 = {'repod': 'v3_repod_spectral_ablation_b5_pooled_ceil_20260725_0351',
      'msu': 'v3_msu_spectral_ablation_b5_pooled_ceil_20260725_1032'}
SRC = {
    'repod': os.path.join(RES, V3['repod'] + '_metrics.json'),
    'msu': os.path.join(RES, V3['msu'] + '_metrics.json'),
    'repod_pred': os.path.join(RES, V3['repod'] + '_C3_ensemble_predictions.json'),
    'msu_pred': os.path.join(RES, V3['msu'] + '_C3_ensemble_predictions.json'),
    'bt': os.path.join(RES, 'bt_result_r8_20_6_lam0.05.json'),
    'rank': os.path.join(RES, 'v4_msu_spectral_ranksweep_loso_b1_pooled_C3_rankC3_20261116_0612_metrics.json'),
}

METHODS = ['SVM', 'RF', 'KNN', 'LDA', 'ENSEMBLE']
ABL = [('B1', 'B1\nRaw'), ('A2', 'A2\nConnectivity'),
       ('C2', 'C2\nCC-Tucker'), ('C3', 'C3\nRaw + CC-Tucker')]
GRAYS = ['#111111', '#555555', '#888888', '#aaaaaa', '#cccccc']
# Mean number of epochs averaged into one slab (Section 2.4 of the paper):
# MSU has 29 epochs per subject and one slab per subject; RepOD has 14396
# epochs from 28 subjects and five slabs per subject.
SLAB_EPOCHS = {'MSU': 29, 'RepOD': 14396 / 28 / 5}

plt.rcParams.update({
    'font.size': 9, 'font.family': 'DejaVu Sans', 'axes.linewidth': 0.8,
    'axes.edgecolor': '#333333', 'savefig.bbox': 'tight', 'figure.dpi': 150,
    'axes.grid': True, 'grid.color': '#dddddd', 'grid.linewidth': 0.5,
    'svg.hashsalt': 'cc-tucker',
})


def load(path):
    with open(path) as f:
        return json.load(f)


def ens(node, proto):
    return node[proto]['ENSEMBLE']


def save(fig, name):
    for ext, kw in (('svg', {'metadata': {'Date': None}}), ('png', {'dpi': 600})):
        fig.savefig(os.path.join(FIG, f'{name}.{ext}'), format=ext, **kw)
    plt.close(fig)
    print('  wrote', name)


def roc_curve(e):
    """ROC points and area from true labels and predicted probabilities."""
    y = np.asarray(e['true'])
    p = np.asarray(e['proba'], float)
    thr = np.sort(np.unique(p[~np.isnan(p)]))[::-1]
    P, N = (y == 1).sum(), (y == 0).sum()
    tpr, fpr = [0.0], [0.0]
    for t in thr:
        pred = p >= t
        tpr.append((pred & (y == 1)).sum() / P)
        fpr.append((pred & (y == 0)).sum() / N)
    tpr.append(1.0)
    fpr.append(1.0)
    fpr, tpr = np.array(fpr), np.array(tpr)
    area = float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2.0))
    return fpr, tpr, area


# --------------------------------------------------------------------------
def fig_roc(pred, name):
    fig, ax = plt.subplots(figsize=(4, 4))
    for i, proto in enumerate(('loso', 'gkf')):
        fpr, tpr, auc = roc_curve(pred[proto])
        lab = 'LOSO' if proto == 'loso' else 'GKF-10'
        ax.plot(fpr, tpr, ['-', '--'][i], color=GRAYS[i], lw=1.4,
                label=f'{lab} (AUC = {auc:.3f})')
    ax.plot([0, 1], [0, 1], ':', color='#bbbbbb', lw=0.8)
    ax.set_xlabel('False positive rate')
    ax.set_ylabel('True positive rate')
    ax.legend(frameon=False, loc='lower right', fontsize=8)
    save(fig, name)


def fig_bt_operating_points(bt, name):
    fig, ax = plt.subplots(figsize=(4, 4))
    for proto, marker in (('loso', 'o'), ('gkf', 's')):
        e = ens(bt['C3'], proto)
        tpr = e['tp'] / (e['tp'] + e['fn'])
        fpr = e['fp'] / (e['fp'] + e['tn'])
        lab = 'LOSO' if proto == 'loso' else 'GKF-10'
        ax.scatter(fpr, tpr, marker=marker, s=55, color=GRAYS[0] if proto == 'loso' else GRAYS[2],
                   edgecolor=GRAYS[0], zorder=3, label=f'{lab} (AUC = {e["auc"]:.3f})')
        ax.plot([fpr, fpr], [0, tpr], ':', color=GRAYS[2], lw=0.8)
        ax.plot([0, fpr], [tpr, tpr], ':', color=GRAYS[2], lw=0.8)
    ax.plot([0, 1], [0, 1], '--', color='#bbbbbb', lw=0.8)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_xlabel('False positive rate')
    ax.set_ylabel('True positive rate')
    ax.legend(frameon=False, loc='lower right', fontsize=8)
    save(fig, name)


def fig_c3_vs_b1(repod, msu, bt, name):
    # epoch-level accuracy for MSU and RepOD; subject-level for button-tone
    # (one averaged ERP per subject), hence the neutral axis label
    rows = []
    for lab, d in (('MSU', msu), ('RepOD', repod), ('Button-tone', bt)):
        for proto in ('loso', 'gkf'):
            rows.append((f'{lab}\n{"LOSO" if proto == "loso" else "GKF-10"}',
                         ens(d['B1'], proto)['acc'], ens(d['C3'], proto)['acc']))
    x = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.bar(x - 0.2, [r[1] for r in rows], 0.38, label='Raw baseline (B1)',
           color=GRAYS[3], edgecolor=GRAYS[0], linewidth=0.6)
    ax.bar(x + 0.2, [r[2] for r in rows], 0.38, label='Raw + CC-Tucker (C3)',
           color=GRAYS[1], edgecolor=GRAYS[0], linewidth=0.6)
    ax.set_xticks(x); ax.set_xticklabels([r[0] for r in rows], fontsize=8)
    ax.set_ylabel('Accuracy (%)'); ax.set_ylim(50, 90)
    ax.legend(frameon=False)
    save(fig, name)


def fig_subj_vs_epoch(repod, msu, name):
    fig, ax = plt.subplots(figsize=(4.2, 4))
    for lab, d in (('MSU', msu), ('RepOD', repod)):
        for proto in ('loso', 'gkf'):
            e = ens(d['C3'], proto)
            ep, sb = e['acc'], e['subject_level']['acc']
            ax.scatter(ep, sb, color=GRAYS[0], s=40, zorder=3)
            ax.annotate(f'{lab} {"LOSO" if proto == "loso" else "GKF-10"}', (ep, sb),
                        fontsize=7, xytext=(4, 4), textcoords='offset points')
    ax.plot([50, 95], [50, 95], ':', color='#bbbbbb')
    ax.set_xlim(50, 95); ax.set_ylim(50, 95)
    ax.set_xlabel('Epoch-level accuracy (%)')
    ax.set_ylabel('Subject-level accuracy (%)')
    save(fig, name)


def fig_classifiers(node, name, ylabel='Epoch-level LOSO accuracy (%)'):
    acc = [node['loso'][m]['acc'] for m in METHODS]
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.bar(range(len(METHODS)), acc, color=GRAYS[2], edgecolor=GRAYS[0], linewidth=0.6)
    ax.set_xticks(range(len(METHODS)))
    ax.set_xticklabels(['SVM', 'RF', 'KNN', 'LDA', 'Ensemble'])
    ax.set_ylabel(ylabel)
    ax.set_ylim(min(acc) - 3, max(acc) + 3)
    save(fig, name)


def fig_ablation(d, name):
    acc = [ens(d[c], 'loso')['acc'] for c, _ in ABL]
    cols = [GRAYS[0], GRAYS[3], GRAYS[3], GRAYS[1]]
    fig, ax = plt.subplots(figsize=(5, 3.2))
    ax.bar(range(len(ABL)), acc, color=cols, edgecolor=GRAYS[0], linewidth=0.6, width=0.6)
    ax.axhline(acc[0], color=GRAYS[0], ls='--', lw=1, label=f'B1 = {acc[0]:.2f}%')
    for i, a in enumerate(acc):
        ax.text(i, a + 0.5, f'{a:.2f}', ha='center', va='bottom', fontsize=8, zorder=5,
                bbox=dict(boxstyle='square,pad=0.15', facecolor='white', edgecolor='none'))
    ax.set_xticks(range(len(ABL))); ax.set_xticklabels([l for _, l in ABL], fontsize=8)
    ax.set_ylabel('Epoch-level LOSO accuracy (%)')
    ax.set_ylim(50, max(acc) + 8)
    ax.legend(frameon=False, loc='upper center')
    save(fig, name)


def fig_amplitude(name):
    """Expected surviving fraction 1/sqrt(N) when N epochs that are not
    phase-locked are averaged in the time domain."""
    N = np.arange(5, 251)
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.plot(N, 1 / np.sqrt(N), '-', color=GRAYS[0], lw=1.4)
    for lab, off in (('MSU', (8, 10)), ('RepOD', (8, 12))):
        n = SLAB_EPOCHS[lab]
        txt = f'{lab}, {n:.0f} epochs\nper slab' if lab == 'MSU' else f'{lab}, about {round(n, -1):.0f} epochs per slab'
        ax.axvline(n, color=GRAYS[2], ls='--', lw=1)
        ax.plot([n], [1 / np.sqrt(n)], 'o', color=GRAYS[0], ms=5)
        ax.annotate(txt, (n, 1 / np.sqrt(n)), fontsize=8, xytext=off, textcoords='offset points',
                    va='bottom', linespacing=1.15)
    ax.set_xlim(0, 250)
    ax.set_xlabel('Epochs averaged per slab (N)')
    ax.set_ylabel('Expected surviving fraction')
    save(fig, name)


def find_fig9(ds, basis):
    pat = os.path.join(RES, f'v4_{ds}_{basis}_main_both_b*_pooled_C3_fig9_*.json')
    hits = sorted(glob.glob(pat))
    return hits[-1] if hits else None


def fig_basis(name):
    labels, temp, spec = [], [], []
    for lab, ds in (('RepOD', 'repod'), ('MSU', 'msu')):
        fs, ft = find_fig9(ds, 'spectral'), find_fig9(ds, 'temporal')
        if fs is None or ft is None:
            print(f'  [SKIP] {name}: fig9 runs for {ds} not found')
            return None
        s, t = load(fs), load(ft)
        for proto in ('loso', 'gkf'):
            labels.append(f'{lab}\n{"LOSO" if proto == "loso" else "GKF-10"}')
            temp.append(ens(t, proto)['acc'])
            spec.append(ens(s, proto)['acc'])
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.bar(x - 0.2, temp, 0.38, label='Temporal slab', color=GRAYS[3], edgecolor=GRAYS[0], linewidth=0.6)
    ax.bar(x + 0.2, spec, 0.38, label='Spectral slab', color=GRAYS[1], edgecolor=GRAYS[0], linewidth=0.6)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel('Epoch-level accuracy (%)'); ax.set_ylim(50, 90)
    ax.legend(frameon=False, loc='upper left')
    save(fig, name)
    return list(zip(labels, temp, spec))


def fig_rank(d, name):
    r1s, r2s = [4, 8, 12], [10, 20, 30]
    g = np.array([[d[f'R{a}_{b}']['ENSEMBLE']['acc'] for b in r2s] for a in r1s])
    fig, ax = plt.subplots(figsize=(4.4, 3.6))
    im = ax.imshow(g, cmap='Greys_r', aspect='auto')
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f'{g[i, j]:.2f}', ha='center', va='center',
                    fontweight='bold' if (r1s[i], r2s[j]) == (8, 20) else 'normal',
                    color='black' if g[i, j] > g.mean() else 'white')
    ax.add_patch(plt.Rectangle((0.5, 0.5), 1, 1, fill=False, ls='--', lw=2, ec='black'))
    ax.set_xticks(range(3)); ax.set_xticklabels(r2s)
    ax.set_yticks(range(3)); ax.set_yticklabels(r1s)
    ax.set_xlabel('Spectral rank R2'); ax.set_ylabel('Spatial rank R1')
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.046, label='Epoch-level LOSO accuracy (%)')
    save(fig, name)


def fig_perfold(d, name):
    pf = np.asarray(ens(d['C3'], 'loso')['per_fold'])
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.hist(pf, bins=20, color=GRAYS[2], edgecolor=GRAYS[0], linewidth=0.6)
    ax.axvline(pf.mean(), color=GRAYS[0], ls='--', lw=1.2, label=f'Mean = {pf.mean():.1f}%')
    ax.set_xlabel('Per-subject epoch accuracy under LOSO (%)')
    ax.set_ylabel('Number of subjects')
    ax.legend(frameon=False)
    save(fig, name)


def fig_confusion(node, name):
    e = node['loso']['ENSEMBLE']
    cm = np.array([[e['tn'], e['fp']], [e['fn'], e['tp']]])
    fig, ax = plt.subplots(figsize=(3.2, 3))
    ax.imshow(cm, cmap='Greys', vmin=0, vmax=cm.max())
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha='center', va='center', fontsize=12,
                    color='white' if cm[i, j] > cm.max() / 2 else 'black')
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(['HC', 'SZ']); ax.set_yticklabels(['HC', 'SZ'])
    ax.set_xlabel('Predicted class'); ax.set_ylabel('True class')
    ax.grid(False)
    save(fig, name)


def main():
    repod, msu, bt, rank = (load(SRC[k]) for k in ('repod', 'msu', 'bt', 'rank'))
    # the button-tone file names the CC-Tucker-only configuration T1
    bt = dict(bt)
    bt.setdefault('C2', bt.get('T1'))
    if os.path.exists(SRC['msu_pred']):
        fig_roc(load(SRC['msu_pred']), 'Fig02_msu_roc')
    else:
        print('  [SKIP] Fig02: prediction file not found')
    fig_c3_vs_b1(repod, msu, bt, 'Fig03_c3_vs_b1')
    fig_subj_vs_epoch(repod, msu, 'Fig04_subject_vs_epoch')
    fig_classifiers(msu['C3'], 'Fig05_msu_classifiers')
    fig_bt_operating_points(bt, 'Fig06_buttontone_operating_points')
    fig_ablation(repod, 'Fig07_repod_ablation')
    fig_amplitude('Fig08_amplitude_surviving')
    basis = fig_basis('Fig09_spectral_vs_temporal')
    fig_rank(rank, 'Fig10_rank_sweep')
    fig_ablation(msu, 'Fig11_msu_ablation')
    if os.path.exists(SRC['repod_pred']):
        fig_roc(load(SRC['repod_pred']), 'Fig12_repod_roc')
    else:
        print('  [SKIP] Fig12: prediction file not found')
    fig_perfold(msu, 'Fig13_msu_persubject')
    fig_perfold(repod, 'Fig14_repod_persubject')
    fig_confusion(msu['C3'], 'Fig15_msu_confusion')
    fig_confusion(repod['C3'], 'Fig16_repod_confusion')
    fig_confusion(bt['C3'], 'Fig17_buttontone_confusion')
    fig_classifiers(repod['C3'], 'Fig18_repod_classifiers')
    fig_classifiers(bt['C3'], 'Fig19_buttontone_classifiers', ylabel='LOSO accuracy (%)')
    if basis:
        print('\nFig. 9 values (temporal, spectral):')
        for lab, t, s in basis:
            print(f'  {lab.replace(chr(10), " "):14s} {t:6.2f} {s:6.2f}  gain {s - t:+.2f}')
    print('\nFigures ->', FIG)


if __name__ == '__main__':
    main()
