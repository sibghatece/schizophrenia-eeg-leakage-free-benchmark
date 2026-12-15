# Schizophrenia EEG leakage-free benchmark

Code and results for a subject-wise evaluation of EEG-based schizophrenia
classification on three public cohorts (RepOD, MSU and button-tone). The same
features and classifiers are run under subject-wise splits and, on the two
resting-state cohorts, under leaky splits, so that the effect of data leakage
on accuracy and on the ranking of feature sets can be measured. The feature
sets are conventional EEG features (Hjorth, phase-space, band-power and
connectivity) and class-conditional Tucker (CC-Tucker) features.

Author: Sibghatullah I. Khan, Department of Electronics and Communication
Engineering, Sreenidhi Institute of Science and Technology, Hyderabad, India.
ORCID 0000-0003-1263-8100.

Archived on Zenodo: https://doi.org/10.5281/zenodo.22862301

## Layout

- `code/` analysis and figure scripts
- `results/` metrics of every reported run (JSON) and the two statistical tables (CSV)
- `figures/` Figs. 1 to 19 (SVG)

## Data

The EEG recordings are not redistributed here. Download them from the original
depositors:

- RepOD (Olejarczyk and Jernajczyk): https://doi.org/10.18150/repod.0107441
- MSU adolescent dataset: http://brain.bio.msu.ru/eeg_schizophrenia.htm
- Button-tone dataset: https://www.kaggle.com/datasets/broach/button-tone-sz

Place them in one project folder (called `<base>` below):

```
<base>/repOD_dataset/**/*.edf        h01 ... h14 (controls), s01 ... s14 (patients)
<base>/MSU_Dataset/sch/*.eea         patients
<base>/MSU_Dataset/norm/*.eea        controls
<base>/button_tone/ERPdata.csv, demographic.csv
```

## Requirements

Python 3.10 or later with the packages in `requirements.txt`
(`pip install -r requirements.txt`).

## How to run

1. Preprocess the resting-state recordings and cut them into epochs
   (band-pass 0.5 to 45 Hz, 50 Hz notch, z-score, 4 s epochs with 50% overlap):

   ```
   python code/build_epoch_cache.py --base <base>
   ```

2. Subject-wise results of all feature configurations (LOSO and grouped
   10-fold), five slabs per subject where the recording is long enough:

   ```
   python code/cc_tucker_v4.py --base <base> --dataset both --ablation --protocol both --blocks 5
   ```

3. Leaky and subject-wise splits with the same pipeline:

   ```
   python code/cc_tucker_v4.py --base <base> --dataset both --ablation --only B1,A2,C2,C3 --protocol leakage --tag leak
   python code/cc_tucker_v4.py --base <base> --dataset repod --ablation --only C2,C3 --protocol leakage --blocks 5 --tag leak_b5
   ```

4. Rank sweep and the spectral versus temporal slab comparison:

   ```
   python code/cc_tucker_v4.py --base <base> --dataset msu --rank-sweep --protocol loso --tag rankC3
   python code/cc_tucker_v4.py --base <base> --dataset msu --basis spectral --protocol both --tag fig9
   python code/cc_tucker_v4.py --base <base> --dataset msu --basis temporal --protocol both --tag fig9
   python code/cc_tucker_v4.py --base <base> --dataset repod --basis spectral --protocol both --blocks 5 --tag fig9
   python code/cc_tucker_v4.py --base <base> --dataset repod --basis temporal --protocol both --blocks 5 --tag fig9
   ```

5. Button-tone cohort:

   ```
   python code/buttontone_erp.py --base <base>
   python code/buttontone_run.py --base <base>
   ```

6. Statistical tables and figures (these read the files in `results/`):

   ```
   python code/make_table3_kruskal.py --base <base>
   python code/wilcoxon_significance.py
   python code/make_figures_v5.py
   python code/make_fig1_block_diagram.py
   ```

`cc_tucker_v4.py` writes its output to `<base>/outputs/results_v4/`. The files
in `results/` are these outputs with the per-epoch prediction arrays removed
(`*_metrics.json`). For the combined configuration C3, the true labels and
ensemble probabilities are kept in `*_C3_ensemble_predictions.json`, so that
the ROC curves can be redrawn.

## Result files

| File | Content |
| --- | --- |
| `v3_<dataset>_spectral_ablation_b5_pooled_ceil_*_metrics.json` | subject-wise metrics of all configurations and classifiers, RepOD and MSU |
| `v3_<dataset>_*_C3_ensemble_predictions.json` | true labels and ensemble probabilities of C3 |
| `v4_<dataset>_spectral_ablation_leakage_*_metrics.json` | grouped 10-fold, leaky 10-fold and leaky 10-fold with global feature selection |
| `v4_msu_spectral_ranksweep_*_metrics.json` | rank sweep on MSU under LOSO |
| `v4_<dataset>_<basis>_main_both_*_fig9_*_metrics.json` | spectral and temporal slab runs of C3 |
| `bt_result_r8_20_6_lam0.05.json`, `bt_meta.json` | button-tone metrics and cache description |
| `Table3_kruskal.csv` | Kruskal-Wallis statistics of nine channel-averaged features |
| `Table7_wilcoxon.csv` | paired Wilcoxon signed-rank tests on per-fold accuracies |

The `v3_*` files were written by an earlier revision of the same pipeline.
`cc_tucker_v4.py` reproduces their subject-wise values: for C3 the ensemble
accuracy is identical on MSU and within 0.02 percentage points on RepOD (the
`fig9` spectral runs are this check).

Repeating the button-tone run with scikit-learn 1.7.2 gave the same ensemble
accuracy, sensitivity, specificity and MCC for every configuration. The AUC
values differed by at most 0.003, because the random-forest probabilities
depend on the library version.

## Licence

MIT Licence for the code. The datasets remain under the licences set by their
original depositors.
