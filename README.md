# Executable-disjoint evaluation of a linear SVM for IoT botnet detection (x86, CIC-YNU-IoTMal 2026)

Companion code, SHA-256 split index, and benchmark result tables for:

> **Executable-disjoint evaluation of a linear Support Vector Machine for Internet of Things botnet family detection from x86 network features of the CIC-YNU-IoTMal 2026 dataset**  
> Krishna Thakkar (<krishna.24mei10114@vitbhopal.ac.in>), Narottam Das Patel (<narottamdaspatel@vitbhopal.ac.in>)  
> VIT Bhopal University, Sehore, India

In sandbox traffic captures, a single executable produces multiple 10-packet windows (1 to 2,138 windows per malware binary and 20 to 81 per benign program in this dataset). When rows are split at random, windows from the same binary fall into both training and test partitions; combined with severe class imbalance, aggregate accuracy masks failures on minority families. This repository holds the exact executable-disjoint split, evaluation scripts, and archived CSV outputs supporting the paper.

## 1. Dataset and executable-disjoint split

The experiments use the x86 network (PCAP) feature file of **CIC-YNU-IoTMal 2026**, released by the Canadian Institute for Cybersecurity (<https://www.unb.ca/cic/datasets/ynu-iot-2026.html>). Because we do not redistribute third-party dataset files, raw PCAP feature rows are omitted; only the SHA-256 hash split table (`splits/executable_split.csv`) and summary CSV outputs (`results/`) are included here.

After removing 483 rows with infinite `Rate` or missing `Std`/`Variance`, 310 exact duplicate rows, constant columns (`SMTP`, `IRC`, and the architecture label), and the `Unknown` class (31,512 rows from 174 executables), 423,336 labelled windows from 4,301 executables remain across 37 numeric features. The primary split assigns executables cleanly using `StratifiedGroupKFold` (`k = 3`, seed `42`) on the SHA-256 binary hash:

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

Training and test partitions share zero executable hashes. Across all 141,145 test windows, only 6 of the 141,145 windows (0.004%) share an identical 37-feature vector with any training row (`results/duplicate_audit.csv`: 2 DarkNexus, 4 Mirai), and all 6 carry a different label in training.

## 2. Evaluation workflow

Feature standardisation (`StandardScaler`) and one-way ANOVA ranking (`SelectKBest`, `k = 25`) are fitted solely on the training partition before transforming test windows.

```mermaid
flowchart LR
    A["Raw x86 PCAP CSV<br/>455,641 rows | 4,475 binaries"] --> B["Clean & drop Unknown<br/>423,336 rows | 4,301 binaries"]
    B --> C["SHA-256 grouped split<br/>2,867 train | 1,434 test binaries"]
    C --> D["main_pipeline_and_bootstrap.py<br/>window scores & cluster bootstrap"]
    C --> E["new_experiments.py<br/>exec rules, duplicate audit, 20 splits"]
    E --> F["summarize.py<br/>repeated-split summary & Fig. 13"]
```

## 3. Summary of reported results

### Window-level benchmarks (141,145 test windows, 25 features)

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
| Single rule (`UDP share > 0.5` → Benign) | --- | 0.8664 | 0.3697 | 0.3448 | 0.8463 |
| Majority class baseline (always Mirai) | --- | 0.7546 | 0.2000 | 0.1720 | 0.6491 |

While overall accuracy is 0.9231, the linear SVM reaches a macro-F1 of 0.4940 because it separates Benign (F1 = 0.9257, AUC = 0.996), Mirai (F1 = 0.9499, AUC = 0.913), and partially Gafgyt (F1 = 0.5946, AUC = 0.893), yet predicts 98.1% of DarkNexus windows (3,236 of 3,298; AUC = 0.659) and 98.5% of Generic windows (1,407 of 1,429; AUC = 0.753) as Mirai. In the standardised 25-feature space, DarkNexus and Generic means lie 0.060 and 0.108 standard-deviation units from Mirai.

### Executable-level detection (1,434 unseen binaries)

Aggregating window predictions with a ≥ 30% non-benign window threshold flags 545 of 578 malware executables (94.3%, 95% Wilson CI 92.1%–95.9%), including all 17 DarkNexus, 5 Generic, and 4 Gafgyt test binaries, while keeping 855 of 856 benign binaries unflagged (99.9% specificity, 95% Wilson CI 99.3%–100.0%). All 33 missed malware binaries are Mirai executables with at most 100 windows. Assigning each executable its majority window label yields accuracy 0.9407, balanced accuracy 0.4284, and macro-F1 0.4573 (95% cluster bootstrap CI 0.3738–0.5762).

### Uncertainty and split stability

In a 5,000-resample cluster bootstrap over the 1,434 test executables, the depth-12 tree minus linear SVM difference is +0.0218 in accuracy (95% CI 0.0161 to 0.0307), +0.0469 in balanced accuracy (95% CI −0.0298 to 0.0565), and +0.0635 in macro-F1 (95% CI −0.0080 to 0.0707), leaving macro-F1 and balanced accuracy unseparated on this test draw. Over 20 repeated splits (seeds 0–19, `results/repeated_splits_summary.csv`), macro-F1 averages 0.4590 ± 0.0338 under executable hold-out versus 0.4614 ± 0.0017 under random row splitting for the linear SVM (mean paired difference 0.0024), and 0.5272 ± 0.0507 versus 0.5395 ± 0.0013 for the depth-12 tree (mean paired difference 0.0123).

## 4. Repository structure and paper mapping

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

| Manuscript section / table | Supporting script or file | Output / archived CSVs |
| :--- | :--- | :--- |
| Table 2 (dataset & split) | `StratifiedGroupKFold`, seed 42 | `splits/executable_split.csv` (4,475 SHA-256 hashes) |
| Section 3.2 (duplicate check) | `scripts/new_experiments.py` (`part3`) | `results/duplicate_audit.csv` |
| Tables 7, 8, 11 (main models & bootstrap) | `scripts/main_pipeline_and_bootstrap.py` | Writes recomputed CSVs (`confusion_matrix_svm_recomputed.csv`, `fair_comparison_recomputed.csv`, `cluster_bootstrap_recomputed.csv`, `windows_per_executable_stats_recomputed.csv`) |
| Table 9 (executable-level metrics) | `scripts/new_experiments.py` (`part1`) | `results/exec_level_metrics.csv`, `results/exec_level_table_linear.csv`, `results/exec_level_table_decision.csv`, `results/exec_level_confusion_majority_linear.csv`, `results/exec_level_confusion_majority_decision.csv`, `results/exec_level_confusion_flagrule_linear.csv`, `results/exec_level_confusion_flagrule_decision.csv` |
| Table 12 & Fig. 13 (20 repeated splits) | `scripts/new_experiments.py` (`part2`, `part2b`) + `scripts/summarize.py` | `results/repeated_splits_per_seed.csv`, `results/repeated_splits_per_seed_0_2.csv`, `results/repeated_splits_per_seed_1_2.csv`, `results/repeated_execrandom_per_seed_0_2.csv`, `results/repeated_execrandom_per_seed_1_2.csv`, `results/repeated_splits_summary.csv`, `results/repeated_splits_paired_differences.csv`, `results/repeated_splits_tree_minus_svm.csv`, `results/repeated_splits_exec_flagging.csv` |
| Section 4.9 (`StratifiedGroupKFold` check) | `scripts/new_experiments.py` (`part2c`) | `results/sgkf_rare_class_check.csv` |

## 5. Reproducing the experiments

### Environment

Experiments were run with Python 3.12.3 using scikit-learn 1.8.0 (main pipeline and timings on an Intel Xeon 2.10 GHz core) and scikit-learn 1.9.1 (repeated splits and executable-level analyses; predictions between the two versions differ by at most 7 windows and ≤ 0.001 on all reported metrics):

```bash
pip install -r requirements.txt
```

### Input data preparation

1. Download the x86 PCAP feature CSV from [CIC-YNU-IoTMal 2026](https://www.unb.ca/cic/datasets/ynu-iot-2026.html).
2. Remove rows with infinite `Rate` or missing `Std`/`Variance` (483 rows), drop exact duplicate rows (310 rows), and remove constant columns (`SMTP`, `IRC`, architecture) so that 37 numeric features remain alongside `Hash` and `MalwareFamily`.
3. Map each SHA-256 `Hash` to `split` (`train`, `test`, or `unknown_excluded`) using [`splits/executable_split.csv`](splits/executable_split.csv) and save as `pcap_x86_cleaned_with_split.csv`.

### Execution

Main model comparison and 5,000-resample executable cluster bootstrap (`241` linear parameters / 0.94 KiB vs. `1,977` decision-tree nodes / 7.72 KiB):

```bash
python scripts/main_pipeline_and_bootstrap.py path/to/pcap_x86_cleaned_with_split.csv out/
```

Executable-level confusion tables (`part1`) and exact feature-vector duplicate audit (`part3`):

```bash
python scripts/new_experiments.py path/to/pcap_x86_cleaned_with_split.csv out/ part1
python scripts/new_experiments.py path/to/pcap_x86_cleaned_with_split.csv out/ part3
```

20 repeated splits (seeds 0–19), `StratifiedGroupKFold` rare-class verification, and Fig. 13 generation:

```bash
python scripts/new_experiments.py path/to/pcap_x86_cleaned_with_split.csv out/ part2 0 20 1
python scripts/new_experiments.py path/to/pcap_x86_cleaned_with_split.csv out/ part2b 0 20 1
python scripts/new_experiments.py path/to/pcap_x86_cleaned_with_split.csv out/ part2c
python scripts/summarize.py out/ fig13_repeated_splits.png
```

## 6. Citation

```bibtex
@article{thakkar2026executable,
  title   = {Executable-disjoint evaluation of a linear Support Vector Machine for Internet of Things botnet family detection from x86 network features of the {CIC-YNU-IoTMal} 2026 dataset},
  author  = {Thakkar, Krishna and Patel, Narottam Das},
  journal = {International Journal of Information Security},
  year    = {2026},
  note    = {Submitted manuscript}
}
```

## 7. License

The scripts, split index, and result CSVs in this repository are released under the [MIT License](LICENSE). Use of the underlying CIC-YNU-IoTMal 2026 features is governed by the [UNB-CIC dataset license](https://www.unb.ca/cic/datasets/ynu-iot-2026.html).
