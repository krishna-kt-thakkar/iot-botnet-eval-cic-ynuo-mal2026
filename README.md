# Executable-disjoint evaluation of a linear SVM for IoT botnet detection (x86, CIC-YNU-IoTMal 2026)

Code, SHA-256 executable split indices, and result CSVs for the manuscript:

> **Executable-disjoint evaluation of a linear Support Vector Machine for Internet of Things botnet family detection from x86 network features of the CIC-YNU-IoTMal 2026 dataset**  
> Krishna Thakkar (<krishna.24mei10114@vitbhopal.ac.in>), Narottam Das Patel (<narottamdaspatel@vitbhopal.ac.in>)  
> VIT Bhopal University, Sehore, India

In sandbox captures, one binary produces many 10-packet windows (1 to 2,138 windows per malware executable and 20 to 81 per benign executable here). Splitting rows at random leaks windows from the same executable across training and test sets, while class imbalance hides minority-family errors under aggregate accuracy. This repository provides the SHA-256 executable-disjoint split, all training/evaluation/figure scripts, and the archived CSV tables supporting the paper.

**Quick reproduction guide:** Run `02_train_and_evaluate.py` on the raw x86 `pcap.csv` to reproduce Tables 2, 4, 6, 7 (except AUC), 8 (rows 1--7), and 12a and export `pcap_x86_cleaned_with_split.csv`. Then run `03_make_figures.py` (Figs. 1--12, Table 12b), `04_zero_recall_check.py` (Table 5b, Section 5.1), `05_additional_checks.py` (Tables 5a, 7 AUC, 8 trivial rows, 10, A.3, Section 5.2), `main_pipeline_and_bootstrap.py` (Table 8 balanced tree/logistic regression, Table 11), and `new_experiments.py` + `summarize.py` (Tables 9, 12c, Section 3.2, Section 4.10, Fig. 13).

## 1. Dataset and split

The study uses the x86 network (`pcap.csv`) feature file of **CIC-YNU-IoTMal 2026** (<https://www.unb.ca/cic/datasets/ynu-iot-2026.html>). Raw feature files are not redistributed here; only the SHA-256 split index (`splits/executable_split.csv`) and summary result tables (`results/`) are tracked.

After removing 483 rows with infinite `Rate` or missing `Std`/`Variance`, 310 exact duplicate rows, constant columns (`SMTP`, `IRC`, `Arch`), and the `Unknown` label (31,512 rows from 174 executables), 423,336 labelled windows from 4,301 executables remain across 37 numeric features. The primary split uses three-fold `StratifiedGroupKFold` (seed 42) grouped by SHA-256 hash:

| Class | Raw rows | Cleaned rows | Executables | Train exec. | Train rows | Test exec. | Test rows |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Mirai | 319,808 | 319,526 | 1,657 | 1,105 | 213,011 | 552 | 106,515 |
| Benign | 82,622 | 82,334 | 2,570 | 1,714 | 54,903 | 856 | 27,431 |
| DarkNexus | 9,938 | 9,933 | 50 | 33 | 6,635 | 17 | 3,298 |
| Gafgyt | 7,666 | 7,467 | 12 | 8 | 4,995 | 4 | 2,472 |
| Generic | 4,076 | 4,076 | 12 | 7 | 2,647 | 5 | 1,429 |
| Unknown (excluded) | 31,531 | 31,512 | 174 | --- | --- | --- | --- |
| All (incl. Unknown) | 455,641 | 454,848 | 4,475 | --- | --- | --- | --- |
| Labelled total | --- | 423,336 | 4,301 | 2,867 | 282,191 | 1,434 | 141,145 |

No executable hash appears in both partitions. Only 6 of the 141,145 test windows (0.004%) match a 37-feature vector seen in training (`results/duplicate_audit.csv`: 2 DarkNexus, 4 Mirai), and all 6 carry a different label in training.

## 2. Pipeline overview

```mermaid
flowchart LR
    A["Raw x86 pcap.csv<br/>(455,641 rows | 4,475 binaries)"] --> B["01_data_checks.py<br/>data & SAR audit"]
    A --> C["02_train_and_evaluate.py<br/>clean, split, CV, core models"]
    C --> D["pcap_x86_cleaned_with_split.csv<br/>(454,848 cleaned | 423,336 labelled)"]
    D --> E["03_make_figures.py & 04_zero_recall_check.py<br/>Figs. 1-12, leakage & distance checks"]
    D --> F["05_additional_checks.py & main_pipeline_and_bootstrap.py<br/>AUC, sweep, tolerance, timing & bootstrap"]
    D --> G["new_experiments.py & summarize.py<br/>exec rules, duplicate audit, 20 splits, Fig. 13"]
```

Standardisation (`StandardScaler`) and one-way ANOVA feature ranking (`SelectKBest`, `k = 25`) are fitted only on training data in every split. Note on `Table 5a`: on the 454,848 cleaned rows (`results/class_profiles_cleaned.csv`), Benign `AVG` mean is 258.75 (258.85 before duplicate removal) and `Protocol Type == 17` (UDP) holds in 96.76% of Benign windows.

## 3. Main findings and test-set summary

| Model | Train rows | Accuracy | Bal. acc. | Macro-F1 | Weighted F1 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Linear SVM (`C=0.1`, balanced weights) | 282,191 | 0.9231 | 0.4991 | 0.4940 | 0.9071 |
| Linear SVM (`C=1`, unweighted) | 282,191 | 0.9253 | 0.3890 | 0.3795 | 0.9016 |
| Logistic regression (unweighted) | 282,191 | 0.9272 | 0.3939 | 0.3882 | 0.9040 |
| Decision tree (depth 12, unweighted) | 282,191 | 0.9450 | 0.5463 | 0.5574 | 0.9288 |
| Linear SVM (subsample, unweighted) | 10,000 | 0.9238 | 0.3881 | 0.3799 | 0.9008 |
| SVM, RBF kernel (subsample, unweighted) | 10,000 | 0.9391 | 0.5416 | 0.5530 | 0.9229 |
| SVM, polynomial deg 3 (subsample) | 10,000 | 0.9401 | 0.5398 | 0.5517 | 0.9240 |
| Decision tree (depth 12, balanced) | 282,191 | 0.4457 | 0.6350 | 0.3730 | 0.5300 |
| Logistic regression (balanced) | 282,191 | 0.3658 | 0.6388 | 0.3986 | 0.4244 |
| Single rule (`UDP share > 0.5` -> Benign) | --- | 0.8664 | 0.3697 | 0.3448 | 0.8463 |
| Majority class baseline (always Mirai) | --- | 0.7546 | 0.2000 | 0.1720 | 0.6491 |

On unseen executables, the tuned linear SVM separates Benign (F1 = 0.9257, AUC = 0.996), Mirai (F1 = 0.9499, AUC = 0.913), and partially Gafgyt (F1 = 0.5946, AUC = 0.893), but predicts 98.1% of DarkNexus (3,236 of 3,298; AUC = 0.659) and 98.5% of Generic windows (1,407 of 1,429; AUC = 0.753) as Mirai; their standardised feature means lie within 0.060 and 0.108 SD units of Mirai.

Flagging an executable when ≥ 30% of its windows are non-benign detects 545 of 578 malware binaries (94.3%, 95% Wilson CI 92.1%--95.9%; 100% of DarkNexus, Generic, and Gafgyt test binaries) with 855 of 856 benign binaries unflagged (99.9% specificity, 95% Wilson CI 99.3%--100.0%). Majority-vote family naming at executable level gives accuracy 0.9407, balanced accuracy 0.4284, and macro-F1 0.4573 (95% cluster bootstrap CI 0.3738--0.5762).

In the 5,000-resample window-level cluster bootstrap over executables, the depth-12 tree minus linear SVM difference is +0.0218 in accuracy (95% CI 0.0161 to 0.0307), +0.0469 in balanced accuracy (95% CI -0.0298 to 0.0565), and +0.0635 in macro-F1 (95% CI -0.0080 to 0.0707). Over 20 repeated splits (`results/repeated_splits_summary.csv`), macro-F1 averages 0.4590 ± 0.0338 (executable hold-out) vs. 0.4614 ± 0.0017 (random row) for the linear SVM, and 0.5272 ± 0.0507 vs. 0.5395 ± 0.0013 for the depth-12 tree.

## 4. Repository structure and paper mapping

```text
├── CITATION.cff
├── LICENSE
├── README.md
├── requirements.txt
├── splits/
│   └── executable_split.csv
├── scripts/
│   ├── 01_data_checks.py
│   ├── 02_train_and_evaluate.py
│   ├── 03_make_figures.py
│   ├── 04_zero_recall_check.py
│   ├── 05_additional_checks.py
│   ├── main_pipeline_and_bootstrap.py
│   ├── new_experiments.py
│   └── summarize.py
└── results/                        (43 CSV files + run_summary.json)
```

| Manuscript section / table / figure | Script | Output CSVs in `results/` |
| :--- | :--- | :--- |
| Section 3.1--3.2 (`pcap`/`sar` audit) | `scripts/01_data_checks.py` | Writes `checks/` audit tables (`windows_per_hash.csv`, summary) |
| Table 2 (cleaning & split counts) | `scripts/02_train_and_evaluate.py` | `class_distribution_raw.csv`, `class_distribution_cleaned.csv`, `split_summary.csv`, `splits/executable_split.csv` |
| Section 3.2 (duplicate feature check) | `scripts/new_experiments.py` (`part3`) | `duplicate_audit.csv` |
| Table 4 & Section 4.2 (`F`-scores, medians) | `scripts/02_train_and_evaluate.py` | `feature_anova_F_train.csv`, `per_class_median_top12.csv` |
| Table 5a (class profiles incl. Unknown) | `scripts/05_additional_checks.py` | `class_profiles_cleaned.csv` |
| Table 5b & Section 5.1 (distance & deep tree) | `scripts/04_zero_recall_check.py` | `zero_recall_check_gap_to_mirai.csv`, `zero_recall_check_recall.csv` |
| Table 6 (`k`, `C`, weight sweep on val fold) | `scripts/02_train_and_evaluate.py` | `feature_selection_validation.csv`, `hyperparameter_validation.csv` |
| Table 7 & Table A.2 (CM, per-class, ROC AUC) | `scripts/02_train_and_evaluate.py`, `05_additional_checks.py` | `confusion_matrix_final_model.csv`, `per_class_report_final_model.csv`, `roc_auc_per_class.csv`, `confusion_matrix_svm_recomputed.csv` |
| Table 8 (all 11 model/baseline rows) | `02_train_and_evaluate.py`, `main_pipeline_and_bootstrap.py`, `05_additional_checks.py` | `model_comparison_test.csv`, `fair_comparison_recomputed.csv`, `baseline_comparisons_trivial.csv` |
| Table 9 (executable-level confusion & vote) | `scripts/new_experiments.py` (`part1`) | `exec_level_metrics.csv`, `exec_level_table_linear.csv`, `exec_level_table_decision.csv`, `exec_level_confusion_majority_linear.csv`, `exec_level_confusion_majority_decision.csv`, `exec_level_confusion_flagrule_linear.csv`, `exec_level_confusion_flagrule_decision.csv` |
| Table 10 (threshold sweep 10%--90%) | `scripts/05_additional_checks.py` | `executable_threshold_sweep.csv` |
| Table 11 & Fig. 11 (cluster bootstrap, stats) | `scripts/main_pipeline_and_bootstrap.py` | `cluster_bootstrap_recomputed.csv`, `windows_per_executable_stats_recomputed.csv` |
| Table 12a (5-fold grouped CV) | `scripts/02_train_and_evaluate.py` | `cv5_grouped_folds.csv`, `cv5_grouped_summary.csv` |
| Table 12b & Figs. 1--12 (leakage & figures) | `scripts/03_make_figures.py` | `leakage_check.csv`, `run_summary.json` (input config) |
| Table 12c & Fig. 13 (20 repeated splits) | `scripts/new_experiments.py` (`part2`, `part2b`) + `scripts/summarize.py` | `repeated_splits_per_seed.csv`, `repeated_splits_per_seed_0_2.csv`, `repeated_splits_per_seed_1_2.csv`, `repeated_execrandom_per_seed_0_2.csv`, `repeated_execrandom_per_seed_1_2.csv`, `repeated_splits_summary.csv`, `repeated_splits_paired_differences.csv`, `repeated_splits_tree_minus_svm.csv`, `repeated_splits_exec_flagging.csv` |
| Section 4.10 (`StratifiedGroupKFold` check) | `scripts/new_experiments.py` (`part2c`) | `sgkf_rare_class_check.csv` |
| Section 5.2 (tolerance `1e-2` vs `1e-4`) | `scripts/05_additional_checks.py` | `tolerance_check.csv` |
| Table A.3 (parameter count & local timing) | `scripts/05_additional_checks.py` | `model_size_timing.csv` |

*Note on Table A.3 timings:* Table A.3 in the paper reports single-core inference times measured on an Intel Xeon 2.10 GHz server (14.3 ms linear, 11.3 ms tree), whereas `results/model_size_timing.csv` records a local benchmark run (11.94 ms linear, 15.74 ms tree).

## 5. Reproducing the experiments

### Environment

The main paper pipeline ran on Python 3.12.3 with scikit-learn 1.8.0 (server timings on an Intel Xeon 2.10 GHz core); repeated-split and executable-level analyses ran with scikit-learn 1.9.1 (predictions between the two versions differ by at most 7 windows and ≤ 0.001 on all reported scores). Install packages with:

```bash
pip install -r requirements.txt
```

### Step 1: Data audit and primary pipeline (from raw dataset)

Download `pcap.csv` (and optionally `sar.csv`) from the [CIC-YNU-IoTMal 2026 page](https://www.unb.ca/cic/datasets/ynu-iot-2026.html).

```bash
# Optional integrity check against published dataset row/feature counts
python scripts/01_data_checks.py --pcap path/to/pcap.csv --sar path/to/sar.csv --out checks/

# Full cleaning, SHA-256 split, validation sweeps, 7 core models, 5-fold CV, ANOVA ranking
# Also exports out/data/pcap_x86_cleaned_with_split.csv
python scripts/02_train_and_evaluate.py --data path/to/pcap.csv --out out/
```

### Step 2: Figures and secondary analyses

```bash
# Figures 1-12 and leakage check (Table 12b)
python scripts/03_make_figures.py --data out/data/pcap_x86_cleaned_with_split.csv --results out/results --checks checks/ --out figures/ --paper

# Unrestricted tree check & standardised distance to Mirai (Table 5b, Section 5.1)
python scripts/04_zero_recall_check.py --data out/data/pcap_x86_cleaned_with_split.csv --results out/results --out out/results

# Balanced Tree/LogReg & 5,000-resample cluster bootstrap (Table 8 rows 8-9, Table 11)
python scripts/main_pipeline_and_bootstrap.py out/data/pcap_x86_cleaned_with_split.csv out/results

# Class profiles, ROC AUC, trivial baselines, threshold sweep, tolerance & local timings
python scripts/05_additional_checks.py out/data/pcap_x86_cleaned_with_split.csv out/results
```

### Step 3: Executable-level rules, duplicate audit, and 20 repeated splits

```bash
python scripts/new_experiments.py out/data/pcap_x86_cleaned_with_split.csv out/results part1
python scripts/new_experiments.py out/data/pcap_x86_cleaned_with_split.csv out/results part3
python scripts/new_experiments.py out/data/pcap_x86_cleaned_with_split.csv out/results part2 0 20 1
python scripts/new_experiments.py out/data/pcap_x86_cleaned_with_split.csv out/results part2b 0 20 1
python scripts/new_experiments.py out/data/pcap_x86_cleaned_with_split.csv out/results part2c
python scripts/summarize.py out/results fig13_repeated_splits.png
```

*(If starting directly from [`splits/executable_split.csv`](splits/executable_split.csv), drop the 483 NaN/inf rows, 310 duplicate rows, and `SMTP`/`IRC`/`Arch` from `pcap.csv`, join `Hash` onto `sha256` -> `split`, save as `pcap_x86_cleaned_with_split.csv`, and run Steps 2--3 directly against the included `results/run_summary.json`.)*

## 6. Citation

See [`CITATION.cff`](CITATION.cff) or use:

```bibtex
@unpublished{thakkar2026executable,
  title  = {Executable-disjoint evaluation of a linear Support Vector Machine for Internet of Things botnet family detection from x86 network features of the {CIC-YNU-IoTMal} 2026 dataset},
  author = {Thakkar, Krishna and Patel, Narottam Das},
  year   = {2026},
  note   = {Manuscript in preparation. Code and splits available at \url{https://github.com/krishna-kt-thakkar/iot-botnet-eval-cic-ynuo-mal2026}}
}
```

## 7. License

The scripts, split index, and result CSVs in this repository are released under the [MIT License](LICENSE). For the underlying CIC-YNU-IoTMal 2026 dataset files, see the [dataset page](https://www.unb.ca/cic/datasets/ynu-iot-2026.html) for terms of use.
