#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
buttontone_run.py - subject-wise evaluation on the button-tone ERP dataset.

Uses the cache written by buttontone_erp.py and the Tucker, Kruskal-Wallis,
classifier and metric functions of cc_tucker_v4.py. The Tucker ranks (8, 20, 6)
and all other settings are the ones used for the resting-state datasets; nothing
is tuned on this dataset.

Differences from the resting-state pipeline, all due to the data
    one observation per subject (a trial-averaged ERP), so there is no pooling
    of epochs and grouped 10-fold cross-validation is a stratified 10-fold split
    over subjects
    the second tensor mode is time, because ERPs are time-locked to the stimulus

Configurations
    B1   ERP features only
    T1   CC-Tucker descriptors only (configuration C2 in the paper)
    C3   ERP features and CC-Tucker descriptors

CC-Tucker descriptors of one subject (12 values)
    three energy measures of the class-filtered ERP per class, the energy of the
    residual after removing the patient-class subspace, the two normalized
    reconstruction errors, and their difference, ratio and log-ratio

Input   <base>/outputs/results_v2/bt_X.npy, bt_y.npy, bt_erpfeat.npy
Output  <base>/outputs/results_v2/bt_result_r8_20_6_lam0.05.json
        (a copy is kept in results/ of this repository)

Usage   python code/buttontone_run.py --base /path/to/project
"""
import argparse
import json
import os
import sys

import numpy as np
from sklearn.model_selection import LeaveOneOut, StratifiedKFold
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cc_tucker_v4 as core  # noqa: E402


def erp_whitener(Xlist, reg=0.05):
    """Whitening matrix from the shrinkage-regularized spatial covariance of the training ERPs."""
    C = Xlist[0].shape[0]
    S = np.zeros((C, C))
    for X in Xlist:
        E = X.astype(np.float64)
        E = E - E.mean(axis=1, keepdims=True)
        S += E @ E.T
    S /= max(len(Xlist), 1)
    S = (1 - reg) * S + reg * np.trace(S) / C * np.eye(C)
    w, V = np.linalg.eigh(S)
    w = np.maximum(w, 1e-10)
    return V @ np.diag(w ** -0.5) @ V.T


def erp_tucker_descriptors(X, models):
    """CC-Tucker descriptors of each subject. X: (subjects, channels, samples)."""
    W, m0, m1 = models['W'], models[0], models[1]
    out = []
    for E in X.astype(np.float64):
        Ew = W @ E
        row, rec = [], {}
        for cls, mm in ((0, m0), (1, m1)):
            U1, U2 = mm['U1'], mm['U2']
            Ehat = (U1 @ U1.T) @ Ew
            proj = U1.T @ Ew @ U2
            recon = U1 @ proj @ U2.T
            rec[cls] = np.linalg.norm(Ew - recon) / (np.linalg.norm(Ew) + 1e-9)
            row += [np.linalg.norm(Ehat, axis=1).mean(), np.linalg.norm(proj, axis=1).sum(),
                    float((Ehat ** 2).mean())]
        res = Ew - (m1['U1'] @ m1['U1'].T) @ Ew
        row.append(float((res ** 2).mean()))
        e0, e1 = rec[0], rec[1]
        row += [e0, e1, e1 - e0, e1 / (e0 + 1e-9), np.log(e1 / (e0 + 1e-9) + 1e-9)]
        out.append(row)
    return np.array(out, dtype=np.float64)


def tucker_erp_features(Xtr_list, ytr, Xte, ranks, lam):
    """Fit the class subspaces on the training subjects and describe training and test subjects."""
    C = Xtr_list[0].shape[0]
    W = erp_whitener(Xtr_list, reg=0.05)
    labels = np.asarray(ytr)
    models = {}
    for cls in (0, 1):
        idx = np.where(labels == cls)[0]
        if len(idx) < 2:
            idx = np.arange(len(labels))
        T = np.stack([W @ Xtr_list[i].astype(np.float64) for i in idx], axis=2)
        r = [min(ranks[0], C), min(ranks[1], T.shape[1]), min(ranks[2], len(idx))]
        f, _, _ = core.tucker_hosvd_sparse(T, r, lam=lam)
        models[cls] = dict(U1=f[0], U2=f[1])
    models['W'] = W
    return erp_tucker_descriptors(np.stack(Xtr_list), models), erp_tucker_descriptors(Xte, models)


CONFIGS = {'B1': ('erp',), 'T1': ('tucker',), 'C3': ('erp', 'tucker')}


def run(args):
    res_dir = os.path.join(args.base, 'outputs', 'results_v2')
    X1 = np.load(os.path.join(res_dir, 'bt_X.npy'))
    y = np.load(os.path.join(res_dir, 'bt_y.npy'))
    erpf = np.load(os.path.join(res_dir, 'bt_erpfeat.npy'))
    n = len(y)
    print(f'button-tone cache: {n} subjects (HC = {int((y == 0).sum())}, SZ = {int((y == 1).sum())}), '
          f'tensor {X1.shape}, {erpf.shape[1]} ERP features')
    protocols = {'loso': LeaveOneOut(),
                 'gkf': StratifiedKFold(10, shuffle=True, random_state=42)}
    results = {}
    for cfg, groups in CONFIGS.items():
        results[cfg] = {}
        for pname, splitter in protocols.items():
            store = {m: dict(true=[], pred=[], proba=[]) for m in core.METHODS}
            for tr, te in splitter.split(np.zeros(n), y):
                ytr, yte = y[tr], y[te]
                btr, bte = [], []
                if 'erp' in groups:
                    btr.append(erpf[tr])
                    bte.append(erpf[te])
                if 'tucker' in groups:
                    a, b = tucker_erp_features([X1[i] for i in tr], ytr, X1[te], args.ranks, args.lam)
                    btr.append(a)
                    bte.append(b)
                Ftr, Fte = np.hstack(btr), np.hstack(bte)
                sel = core.kw_select(Ftr, ytr, min(args.topk, Ftr.shape[1]))
                sc = StandardScaler()
                Ftr, Fte = sc.fit_transform(Ftr[:, sel]), sc.transform(Fte[:, sel])
                fitted = {}
                for mname, clf in core.make_clfs().items():
                    clf.fit(Ftr, ytr)
                    fitted[mname] = clf
                    store[mname]['true'].extend(yte.tolist())
                    store[mname]['pred'].extend(clf.predict(Fte).tolist())
                    store[mname]['proba'].extend(clf.predict_proba(Fte)[:, 1].tolist())
                pe = core.ensemble_proba(fitted, Fte)
                store['ENSEMBLE']['true'].extend(yte.tolist())
                store['ENSEMBLE']['pred'].extend((pe >= 0.5).astype(int).tolist())
                store['ENSEMBLE']['proba'].extend(pe.tolist())
            summ = {m: core.full_metrics(s['true'], s['pred'], np.array(s['proba'], float))
                    for m, s in store.items()}
            results[cfg][pname] = summ
            e = summ['ENSEMBLE']
            print(f'  {cfg:3s} {pname.upper():4s}  acc = {e["acc"]:6.2f}  sen = {e["sen"]:6.2f}  '
                  f'spe = {e["spe"]:6.2f}  MCC = {e["mcc"]:+.4f}  AUC = {e["auc"]:.4f}')
    out = os.path.join(res_dir, f'bt_result_r{"_".join(map(str, args.ranks))}_lam{args.lam}.json')
    with open(out, 'w') as f:
        json.dump(results, f, indent=1, default=float)
    print('saved', out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--base', required=True, help='project folder with outputs/results_v2/bt_*.npy')
    ap.add_argument('--ranks', default='8,20,6')
    ap.add_argument('--lam', type=float, default=0.05)
    ap.add_argument('--topk', type=int, default=80)
    args = ap.parse_args()
    args.ranks = tuple(int(v) for v in args.ranks.split(','))
    run(args)


if __name__ == '__main__':
    main()
