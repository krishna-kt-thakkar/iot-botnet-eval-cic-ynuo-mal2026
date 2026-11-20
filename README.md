# Executable-Disjoint Evaluation of a Linear SVM for IoT Botnet Detection

This repository contains the code, split indices, and result tables for the paper:
**"Executable-disjoint evaluation of a linear support vector machine for Internet of Things botnet family detection from x86 network features of the CIC-YNU-IoTMal 2026 dataset"**

**Authors:** Krishna Thakkar, Narottam Das Patel  
**Affiliation:** VIT Bhopal University, India  

---

## 1. Dataset

The experiments use the x86 network (PCAP) feature file from the **CIC-YNU-IoTMal 2026** dataset, published by the Canadian Institute for Cybersecurity (CIC):
- Dataset page: https://www.unb.ca/cic/datasets/ynu-iot-2026.html
- The raw file contains 455,641 windows (rows) and 37 numerical traffic features per window.
- In accordance with dataset distribution terms, the raw feature CSV is not redistributed in this repository.

---

## 2. Requirements

- Python 3.12
- scikit-learn (paper uses 1.8.0 / 1.9.1; predictions differ by <= 0.001)
- pandas
- numpy
- matplotlib

Install dependencies:
```bash
pip install -r requirements.txt
```

---

## 3. Repository Structure

```
├── README.md                            # Repository documentation
├── requirements.txt                     # Python dependencies
├── splits/
│   └── executable_split.csv             # Official executable-disjoint train/test split (by SHA-256 hash)
├── scripts/
│   ├── main_pipeline_and_bootstrap.py   # Full pipeline training, SVM, Tree, and cluster bootstrap
│   ├── new_experiments.py               # Executable-level aggregation, flag-rule sweep, 20 repeated splits
│   ├── summarize.py                     # Aggregation script for repeated-split tables and figures
│   └── apply_edits.py                   # Data cleaning and feature selection pipeline
└── results/                             # Output CSV files referenced in the paper tables
    ├── duplicate_audit.csv
    ├── exec_level_metrics.csv
    ├── exec_level_table_linear.csv
    ├── exec_level_table_decision.csv
    ├── repeated_splits_summary.csv
    ├── repeated_splits_paired_differences.csv
    └── ... (19 CSV result files)
```

---

## 4. Reproducing Results

### 4.1 Main Pipeline & Bootstrap
Run the linear SVM and depth-12 decision tree on the official executable-disjoint split:
```bash
python scripts/main_pipeline_and_bootstrap.py path/to/pcap_x86_cleaned_with_split.csv output_dir/
```

### 4.2 Executable-Level Evaluation
Compute executable-level majority voting and 30% flag rule:
```bash
python scripts/new_experiments.py path/to/pcap_x86_cleaned_with_split.csv output_dir/ part1
```

### 4.3 Repeated Random Splits
Run 20 repeated executable-disjoint and random row splits across seeds 0 to 19:
```bash
python scripts/new_experiments.py path/to/pcap_x86_cleaned_with_split.csv output_dir/ part2b
python scripts/summarize.py output_dir/ figure13.png
```

---

## 5. License

The code and result tables in this repository are released under the MIT License.
