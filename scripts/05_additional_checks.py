"""
05_additional_checks.py
Reproduces the supplementary tables and checks reported in the paper from
pcap_x86_cleaned_with_split.csv:
  1. Per-class feature profiles (Table 5a: TCP, UDP, IAT, AVG, DHCP, Telnet + UDP Protocol Type share)
  2. One-vs-rest ROC AUC per class (Table 7, Fig. 10)
  3. Trivial baselines: majority class (always Mirai) and single UDP > 0.5 rule (Table 8)
  4. Executable flagging threshold sweep from 10% to 90% (Table 10)
  5. Solver tolerance sensitivity check: tol=1e-2 vs tol=1e-4 on inner grouped fold (Section 5.2)
  6. Model parameter counts and single-run inference timings (Table 15)

Usage:
    python scripts/05_additional_checks.py path/to/pcap_x86_cleaned_with_split.csv out/
"""
import argparse
import os
import time
import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import accuracy_score, auc, balanced_accuracy_score, f1_score, roc_curve
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data", help="Path to pcap_x86_cleaned_with_split.csv")
    ap.add_argument("out", help="Output directory for CSV tables")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    df = pd.read_csv(args.data)
    classes = ["Benign", "DarkNexus", "Gafgyt", "Generic", "Mirai"]

    # 1. Per-class profiles on all cleaned rows (including Unknown)
    prof_cols = ["TCP", "UDP", "IAT", "AVG", "DHCP", "Telnet"]
    profiles = df.groupby("MalwareFamily")[prof_cols].agg(["mean", "median"]).round(4)
    profiles.to_csv(os.path.join(args.out, "class_profiles_cleaned.csv"))
    ben_udp_proto = float((df.loc[df.MalwareFamily == "Benign", "Protocol Type"] == 17).mean())
    print(f"Benign Protocol Type == 17 share (cleaned): {ben_udp_proto:.4%}")

    # Filter to 5 labelled classes
    lab = df[df.MalwareFamily != "Unknown"].reset_index(drop=True)
    feat = [c for c in lab.columns if c not in ("MalwareFamily", "Hash", "split") and lab[c].dtype in (np.float64, np.int64)]
    tr = lab[lab.split == "train"].reset_index(drop=True)
    te = lab[lab.split == "test"].reset_index(drop=True)

    Xtr, ytr = tr[feat].values.astype(np.float64), tr.MalwareFamily.values
    Xte, yte = te[feat].values.astype(np.float64), te.MalwareFamily.values
    cidx = {c: i for i, c in enumerate(classes)}
    ytr_i = np.array([cidx[y] for y in ytr])
    yte_i = np.array([cidx[y] for y in yte])

    sc = StandardScaler().fit(Xtr)
    sel = SelectKBest(f_classif, k=25).fit(sc.transform(Xtr), ytr_i)
    Xtr_s = sel.transform(sc.transform(Xtr))
    Xte_s = sel.transform(sc.transform(Xte))

    svm = LinearSVC(C=0.1, class_weight="balanced", dual=False, tol=1e-2, max_iter=300, random_state=42)
    svm.fit(Xtr_s, ytr_i)

    # 2. One-vs-rest ROC AUC
    scores = svm.decision_function(Xte_s)
    yb = label_binarize(yte_i, classes=list(range(5)))
    fpr_d, tpr_d, auc_rows = {}, {}, []
    for i, c in enumerate(classes):
        fpr_d[i], tpr_d[i], _ = roc_curve(yb[:, i], scores[:, i])
        auc_rows.append({"class": c, "auc": round(float(auc(fpr_d[i], tpr_d[i])), 3)})
    all_fpr = np.unique(np.concatenate(list(fpr_d.values())))
    mean_tpr = np.mean([np.interp(all_fpr, fpr_d[i], tpr_d[i]) for i in range(5)], axis=0)
    auc_rows.append({"class": "Macro average", "auc": round(float(auc(all_fpr, mean_tpr)), 3)})
    pd.DataFrame(auc_rows).to_csv(os.path.join(args.out, "roc_auc_per_class.csv"), index=False)

    # 3. Trivial baselines
    y_maj = np.full(len(yte_i), cidx["Mirai"])
    udp_idx = feat.index("UDP")
    y_udp = np.where(Xte[:, udp_idx] > 0.5, cidx["Benign"], cidx["Mirai"])
    trivial = []
    for label, pred in (("Majority class (always Mirai)", y_maj), ("Single rule (UDP share > 0.5 -> Benign, else Mirai)", y_udp)):
        trivial.append({
            "model": label,
            "accuracy": round(float(accuracy_score(yte_i, pred)), 4),
            "balanced_accuracy": round(float(balanced_accuracy_score(yte_i, pred)), 4),
            "macro_f1": round(float(f1_score(yte_i, pred, average="macro", zero_division=0)), 4),
            "weighted_f1": round(float(f1_score(yte_i, pred, average="weighted", zero_division=0)), 4),
        })
    pd.DataFrame(trivial).to_csv(os.path.join(args.out, "baseline_comparisons_trivial.csv"), index=False)

    # 4. Executable flagging threshold sweep (10% to 90%)
    pred_labels = np.array([classes[i] for i in svm.predict(Xte_s)])
    te_eval = pd.DataFrame({"Hash": te.Hash.values, "true_mal": te.MalwareFamily.values != "Benign", "pred_mal": pred_labels != "Benign"})
    grp = te_eval.groupby("Hash").agg(true_mal=("true_mal", "first"), ratio=("pred_mal", "mean"))
    n_mal, n_ben = int(grp.true_mal.sum()), int((~grp.true_mal).sum())
    sweep_rows = []
    for pct in range(10, 100, 10):
        flag = grp.ratio >= (pct / 100.0)
        tp = int((flag & grp.true_mal).sum())
        fp = int((flag & ~grp.true_mal).sum())
        sweep_rows.append({
            "threshold_pct": pct,
            "flagged_malware": tp,
            "malware_recall_pct": round(100.0 * tp / n_mal, 1),
            "false_positive_benign": fp,
            "benign_specificity_pct": round(100.0 * (n_ben - fp) / n_ben, 1),
        })
    pd.DataFrame(sweep_rows).to_csv(os.path.join(args.out, "executable_threshold_sweep.csv"), index=False)

    # 5. Tolerance check (first fold of 3-fold grouped split inside training set)
    sgkf_val = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)
    i_fit, i_val = next(sgkf_val.split(Xtr, ytr_i, tr.Hash.values))
    sc_v = StandardScaler().fit(Xtr[i_fit])
    sel_v = SelectKBest(f_classif, k=25).fit(sc_v.transform(Xtr[i_fit]), ytr_i[i_fit])
    Av = sel_v.transform(sc_v.transform(Xtr[i_fit]))
    Bv = sel_v.transform(sc_v.transform(Xtr[i_val]))
    tol_rows = []
    for tol, iters in ((1e-2, 300), (1e-4, 2000)):
        m = LinearSVC(C=0.1, class_weight="balanced", dual=False, tol=tol, max_iter=iters, random_state=42).fit(Av, ytr_i[i_fit])
        pv = m.predict(Bv)
        tol_rows.append({
            "tol": tol,
            "max_iter": iters,
            "val_accuracy": round(float(accuracy_score(ytr_i[i_val], pv)), 4),
            "val_macro_f1": round(float(f1_score(ytr_i[i_val], pv, average="macro")), 4),
        })
    pd.DataFrame(tol_rows).to_csv(os.path.join(args.out, "tolerance_check.csv"), index=False)

    # 6. Model parameter counts and single-run test inference timings
    dt = DecisionTreeClassifier(max_depth=12, random_state=42).fit(Xtr_s, ytr_i)
    n_test = len(Xte_s)
    t0 = time.perf_counter()
    _ = svm.predict(Xte_s)
    ms_svm = (time.perf_counter() - t0) * 1000.0
    t0 = time.perf_counter()
    _ = dt.predict(Xte_s)
    ms_dt = (time.perf_counter() - t0) * 1000.0

    lin_params = int(svm.coef_.size + svm.intercept_.size + sc.mean_.size + sc.scale_.size + len(feat))
    size_rows = [
        {
            "model": "Linear SVM (tuned)",
            "params_or_nodes": lin_params,
            "float32_KiB": round(lin_params * 4 / 1024, 2),
            "test_ms_local": round(ms_svm, 2),
            "us_per_window_local": round(ms_svm * 1000.0 / n_test, 3),
        },
        {
            "model": "Decision tree (depth 12)",
            "params_or_nodes": int(dt.tree_.node_count),
            "float32_KiB": round(int(dt.tree_.node_count) * 4 / 1024, 2),
            "test_ms_local": round(ms_dt, 2),
            "us_per_window_local": round(ms_dt * 1000.0 / n_test, 3),
        },
    ]
    pd.DataFrame(size_rows).to_csv(os.path.join(args.out, "model_size_timing.csv"), index=False)
    print("Saved 6 supplementary result CSVs to:", args.out)


if __name__ == "__main__":
    main()
