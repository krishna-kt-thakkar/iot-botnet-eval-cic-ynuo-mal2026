# Executable-disjoint evaluation of a linear SVM for IoT botnet detection (x86, CIC-YNU-IoTMal 2026)

Code, SHA-256 executable split indices, and result tables for the manuscript:

> **Executable-disjoint evaluation of a linear Support Vector Machine for Internet of Things botnet family detection from x86 network features of the CIC-YNU-IoTMal 2026 dataset**  
> Krishna Thakkar (<krishna.24mei10114@vitbhopal.ac.in>), Narottam Das Patel (<narottamdaspatel@vitbhopal.ac.in>)  
> VIT Bhopal University, Sehore, India

In sandbox network datasets, one malware binary generates dozens or hundreds of packet windows. A random row split spreads windows of the same binary across training and test sets, and high class imbalance hides minority-family errors behind overall accuracy. This repository provides an executable-disjoint baseline on the x86 network features of CIC-YNU-IoTMal 2026, evaluated at both window and executable level.

## Dataset and split

The raw data come from the x86 network (PCAP) feature file of **CIC-YNU-IoTMal 2026**, published by the Canadian Institute for Cybersecurity at <https://www.unb.ca/cic/datasets/ynu-iot-2026.html>. In line with dataset terms, raw feature CSVs are not redistributed here; only the SHA-256 split index and aggregated result tables are included.

After dropping 483 rows with infinite `Rate` or missing `Std`/`Variance`, 310 exact duplicate rows, constant columns (`SMTP`, `IRC`, architecture), and the `Unknown` class (31,512 rows from 174 executables), 423,336 labelled windows from 4,301 executables remain across 37 numeric features. Training and test sets were built with `StratifiedGroupKFold` (`k=3`, seed 42) grouped by SHA-256 hash:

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

No executable hash appears on both sides of the split. In the duplicate feature check (`results/duplicate_audit.csv`), only 6 of the 141,145 test windows (0.004%) match a training feature vector exactly (2 DarkNexus, 4 Mirai), and none of those 6 carry the same label in training.

## Pipeline

Scaler means/scales and ANOVA `SelectKBest` (`k = 25`) are fitted inside the training partition only before scoring the held-out test executables.

```mermaid
flowchart LR
    A["x86 PCAP CSV (455,641 rows)"] --> B["Cleaning & drop Unknown<br/>(423,336 rows, 4,301 binaries)"]
    B --> C["SHA-256 grouped split<br/>train: 2,867 | test: 1,434 binaries"]
    C --> D["main_pipeline_and_bootstrap.py<br/>window metrics & cluster bootstrap"]
    C --> E["new_experiments.py<br/>exec rules, duplicate audit, 20 splits"]
    E --> F["summarize.py<br/>summary tables & Fig. 13"]
```

## Summary of main results

**Window level (141,145 test windows, 25 features):**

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

- **Why macro-F1 stays near 0.49:** The linear SVM achieves F1 = 0.9257 on Benign (AUC 0.996), 0.9499 on Mirai (AUC 0.913), and 0.5946 on Gafgyt (AUC 0.893), but 0.0000 on DarkNexus (AUC 0.659) and Generic (AUC 0.753), predicting 98.1% of DarkNexus (3,236 / 3,298) and 98.5% of Generic (1,407 / 1,429) windows as Mirai. Their standardised feature means lie 0.060 and 0.108 SD units from Mirai.
- **Executable level (1,434 test binaries):** Flagging an executable when ≥ 30% of its windows are non-benign detects 545 of 578 malware binaries (94.3%, 95% Wilson CI 92.1%–95.9%; all 17 DarkNexus, 5 Generic, and 4 Gafgyt detected) with 855 of 856 benign binaries unflagged (99.9% specificity, 95% Wilson CI 99.3%–100.0%). Majority-vote family classification reaches accuracy 0.9407, balanced accuracy 0.4284, and macro-F1 0.4573 (95% cluster bootstrap CI 0.3738–0.5762).
- **Bootstrap and repeated splits (`results/repeated_splits_summary.csv`):** In a 5,000-resample executable cluster bootstrap, the depth-12 tree minus linear SVM difference is +0.0218 in accuracy (95% CI 0.0161 to 0.0307), +0.0469 in balanced accuracy (95% CI -0.0298 to 0.0565), and +0.0635 in macro-F1 (95% CI -0.0080 to 0.0707). Across 20 repeated splits (seeds 0–19), macro-F1 is 0.4590 ± 0.0338 (executable) vs. 0.4614 ± 0.0017 (random row) for the linear SVM (paired diff 0.0024), and 0.5272 ± 0.0507 vs. 0.5395 ± 0.0013 for the decision tree (paired diff 0.0123).

## Repository layout

```text
├── LICENSE
├── README.md
├── requirements.txt
├── splits/
│   └── executable_split.csv
├── scripts/
│   ├── main_pipeline_and_bootstrap.py
│   ├── new_experiments.py
│   └── summarize.py
└── results/
    ├── duplicate_audit.csv
    ├── exec_level_confusion_flagrule_decision.csv
    ├── exec_level_confusion_flagrule_linear.csv
    ├── exec_level_confusion_majority_decision.csv
    ├── exec_level_confusion_majority_linear.csv
    ├── exec_level_metrics.csv
    ├── exec_level_table_decision.csv
    ├── exec_level_table_linear.csv
    ├── repeated_execrandom_per_seed_0_2.csv
    ├── repeated_execrandom_per_seed_1_2.csv
    ├── repeated_splits_exec_flagging.csv
    ├── repeated_splits_paired_differences.csv
    ├── repeated_splits_per_seed.csv
    ├── repeated_splits_per_seed_0_2.csv
    ├── repeated_splits_per_seed_1_2.csv
    ├── repeated_splits_summary.csv
    ├── repeated_splits_tree_minus_svm.csv
    └── sgkf_rare_class_check.csv
```

- `splits/executable_split.csv` — mapping from each of the 4,475 SHA-256 `sha256` hashes to `family`, `split` (`train`, `test`, or `unknown_excluded`), and window count.
- `scripts/main_pipeline_and_bootstrap.py` — fits the main linear SVM, decision trees, and logistic regression models on the held-out split and computes the 5,000-resample cluster bootstrap over test executables (`241` parameters / 0.94 KiB vs. `1,977` tree nodes / 7.72 KiB).
- `scripts/new_experiments.py` — runs executable-level evaluation (`part1`), `StratifiedGroupKFold` vs. `StratifiedKFold` over seeds (`part2`), class-stratified executable hold-out (`part2b`), rare-class `StratifiedGroupKFold` stability check (`part2c`), and the feature-vector duplicate audit (`part3`).
- `scripts/summarize.py` — merges per-seed CSVs (`_0_2.csv` / `_1_2.csv` / full runs) into `repeated_splits_per_seed.csv`, `repeated_splits_summary.csv`, `repeated_splits_paired_differences.csv`, and `repeated_splits_exec_flagging.csv`, and writes the repeated-split figure.
- `results/` — the 18 CSV files backing the paper's tables and figures. Lookups include per-executable tables (`exec_level_table_linear.csv`, `exec_level_table_decision.csv`), 5x5 confusion matrices (`exec_level_confusion_*`), executable metrics (`exec_level_metrics.csv`), repeated-split files (`repeated_*`), `duplicate_audit.csv`, and `sgkf_rare_class_check.csv`.

## Running the code

### Environment

Tested on Python 3.12.3 with scikit-learn 1.8.0 (main pipeline) and 1.9.1 (repeated splits and executable-level analyses; predictions between the two versions differ by at most 7 windows and ≤ 0.001 on all reported metrics):

```bash
pip install -r requirements.txt
```

### Preparing the cleaned input CSV

1. Download the x86 PCAP feature CSV from [CIC-YNU-IoTMal 2026](https://www.unb.ca/cic/datasets/ynu-iot-2026.html).
2. Drop rows with infinite `Rate` or missing `Std`/`Variance` (483 rows), drop exact duplicate rows (310 rows), and remove constant columns (`SMTP`, `IRC`, `architecture`) to leave the 37 numeric features plus `Hash` and `MalwareFamily`.
3. Attach the `split` column by joining `Hash` against [`splits/executable_split.csv`](splits/executable_split.csv) (file name in commands below: `pcap_x86_cleaned_with_split.csv`).

### Commands

Main models and 5,000-resample cluster bootstrap:

```bash
python scripts/main_pipeline_and_bootstrap.py path/to/pcap_x86_cleaned_with_split.csv out/
```

Executable-level metrics (`part1`) and duplicate feature audit (`part3`):

```bash
python scripts/new_experiments.py path/to/pcap_x86_cleaned_with_split.csv out/ part1
python scripts/new_experiments.py path/to/pcap_x86_cleaned_with_split.csv out/ part3
```

20 repeated splits across seeds 0–19, rare-class `StratifiedGroupKFold` check, and summary figure:

```bash
python scripts/new_experiments.py path/to/pcap_x86_cleaned_with_split.csv out/ part2 0 20 1
python scripts/new_experiments.py path/to/pcap_x86_cleaned_with_split.csv out/ part2b 0 20 1
python scripts/new_experiments.py path/to/pcap_x86_cleaned_with_split.csv out/ part2c
python scripts/summarize.py out/ fig13_repeated_splits.png
```

## Citation

```bibtex
@article{thakkar2026executable,
  title   = {Executable-disjoint evaluation of a linear Support Vector Machine for Internet of Things botnet family detection from x86 network features of the {CIC-YNU-IoTMal} 2026 dataset},
  author  = {Thakkar, Krishna and Patel, Narottam Das},
  journal = {International Journal of Information Security},
  year    = {2026},
  note    = {Submitted manuscript}
}
```

## License

Code, split indices, and result CSVs in this repository are released under the [MIT License](LICENSE). Usage of the underlying traffic feature data is governed by the [CIC-YNU-IoTMal 2026 dataset terms](https://www.unb.ca/cic/datasets/ynu-iot-2026.html).
