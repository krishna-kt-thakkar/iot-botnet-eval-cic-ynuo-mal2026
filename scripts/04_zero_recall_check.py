"""
04_zero_recall_check.py
Why are DarkNexus and Generic never predicted? Three checks, all computed from the cleaned file:
  1. recall per class on TRAIN and TEST for the final LinearSVC and for two decision trees
     (an unrestricted tree can memorise the training set, so it shows what is learnable at all)
  2. confusion-matrix bookkeeping (row sums, accuracy recomputed from the matrix)
  3. average distance of each class from Mirai in standardised feature units

Usage: python 04_zero_recall_check.py --data pcap_x86_cleaned_with_split.csv --results results_dir/results --out results_dir/results
"""
import argparse, json, os
import numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import recall_score

ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); ap.add_argument("--results", required=True); ap.add_argument("--out", required=True)
a = ap.parse_args()
D = pd.read_csv(a.data); S = json.load(open(os.path.join(a.results, "run_summary.json")))
F = [c for c in D.columns if c not in ("Hash", "MalwareFamily", "split")]
CL = ["Benign", "DarkNexus", "Gafgyt", "Generic", "Mirai"]; ci = {c: i for i, c in enumerate(CL)}
tr, te = D[D.split == "train"], D[D.split == "test"]
ytr, yte = tr.MalwareFamily.map(ci).values, te.MalwareFamily.map(ci).values
TR, TE = tr[F].values.astype(np.float32), te[F].values.astype(np.float32)
sc = StandardScaler().fit(TR); se = SelectKBest(f_classif, k=S["k"]).fit(sc.transform(TR), ytr)
A, B = se.transform(sc.transform(TR)), se.transform(sc.transform(TE))
cw = None if S["class_weight"] == "None" else S["class_weight"]
models = {"LinearSVC (final)": LinearSVC(C=S["C"], class_weight=cw, dual=False, max_iter=300, tol=1e-2, random_state=42),
          "Decision tree (depth 12)": DecisionTreeClassifier(max_depth=12, random_state=42),
          "Decision tree (no depth limit)": DecisionTreeClassifier(max_depth=None, random_state=42)}
rows = []
for n, m in models.items():
    m.fit(A, ytr)
    for split, X, y in (("train", A, ytr), ("test", B, yte)):
        r = recall_score(y, m.predict(X), labels=range(5), average=None, zero_division=0)
        rows.append({"model": n, "split": split, **{c: round(float(v), 4) for c, v in zip(CL, r)}})
rec = pd.DataFrame(rows); rec.to_csv(os.path.join(a.out, "zero_recall_check_recall.csv"), index=False); print(rec.to_string(index=False))
mir = B[yte == ci["Mirai"]].mean(0)
gap = pd.DataFrame({"class": CL, "mean_abs_feature_gap_to_Mirai_std_units": [round(float(np.abs(B[yte == ci[c]].mean(0) - mir).mean()), 3) for c in CL]})
gap.to_csv(os.path.join(a.out, "zero_recall_check_gap_to_mirai.csv"), index=False); print("\n" + gap.to_string(index=False))
cm = pd.read_csv(os.path.join(a.results, "confusion_matrix_final_model.csv"), index_col=0).values
print(f"\nconfusion matrix: total {cm.sum():,}, row sums {cm.sum(1).tolist()}, accuracy from matrix {np.trace(cm)/cm.sum():.4f}")
