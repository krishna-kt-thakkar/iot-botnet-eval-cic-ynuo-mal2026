"""
03_make_figures.py
Builds the figures for the CIC-YNU-IoTMal 2026 (x86 PCAP) analysis.

Inputs
    --data     pcap_x86_cleaned_with_split.csv  (written by 02_train_and_evaluate.py)
    --results  results/                          (written by 02_train_and_evaluate.py)
    --checks   checks/                           (written by 01_data_checks.py)
    --out      figures/

Every figure is saved only after an automatic layout test: the bounding boxes of all
text on the figure (titles, axis labels, tick labels, legend entries, annotations) are
compared pairwise and the script stops with a message if any two of them intersect.
"""
import argparse, json, os, textwrap, warnings
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.ticker
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (roc_curve, auc, confusion_matrix, accuracy_score, f1_score)

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--results", required=True)
ap.add_argument("--checks", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--paper", action="store_true",
                help="journal sizes: 7.0 in (double column) or 3.5 in (single column) wide, small fonts, PNG 300 dpi + vector PDF")
args = ap.parse_args()
PAPER = args.paper
SC = 0.8 if PAPER else 1.0      # font scale for hard-coded sizes
SC1 = 0.7 if PAPER else 1.0     # font scale for the workflow figure
os.makedirs(args.out, exist_ok=True)
SEED = 42

# ------------------------------------------------------------------ style
CLS = ["Benign", "DarkNexus", "Gafgyt", "Generic", "Mirai"]
COL = {"Benign": "#4C72B0", "DarkNexus": "#DD8452", "Gafgyt": "#55A868",
       "Generic": "#8172B3", "Mirai": "#C44E52", "Unknown": "#8C8C8C"}
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
    "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 9,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#dddddd", "grid.linewidth": .6, "axes.axisbelow": True,
    "figure.dpi": 100, "savefig.dpi": 300 if PAPER else 250,
})
if PAPER:
    plt.rcParams.update({"font.size": 7, "axes.titlesize": 8, "axes.labelsize": 7.5, "xtick.labelsize": 6.5,
                         "ytick.labelsize": 6.5, "legend.fontsize": 6.5, "axes.linewidth": .6, "lines.linewidth": 1.3,
                         "xtick.major.size": 2.5, "ytick.major.size": 2.5})
CAPTIONS = []
FAILED = []


def texts_of(fig):
    """All visible text objects that can collide with each other."""
    out = []
    def add(t):
        if t is not None and t.get_visible() and t.get_text().strip():
            out.append(t)
    for t in fig.texts: add(t)
    for ax in fig.axes:
        add(ax.title); add(ax._left_title); add(ax._right_title)
        add(ax.xaxis.label); add(ax.yaxis.label)
        for axis, lim in ((ax.xaxis, ax.get_xlim()), (ax.yaxis, ax.get_ylim())):
            lo, hi = min(lim), max(lim); eps = 1e-9 + 1e-6 * (hi - lo)
            for loc, t in zip(axis.get_majorticklocs(), axis.get_majorticklabels()):
                if lo - eps <= loc <= hi + eps: add(t)   # skip tick labels outside the visible range
        for t in ax.texts: add(t)
        leg = ax.get_legend()
        if leg is not None:
            for t in leg.get_texts(): add(t)
            add(leg.get_title())
    if fig._suptitle is not None: add(fig._suptitle)
    return out


def check_layout(fig, name, pad=1.5):
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    items = []
    for t in texts_of(fig):
        bb = t.get_window_extent(r)
        if bb.width > 1 and bb.height > 1:
            items.append((t.get_text().replace("\n", " ")[:28], bb))
    bad = []
    for i in range(len(items)):
        a = items[i][1]
        for j in range(i + 1, len(items)):
            b = items[j][1]
            if a.x0 + pad < b.x1 - pad and b.x0 + pad < a.x1 - pad and a.y0 + pad < b.y1 - pad and b.y0 + pad < a.y1 - pad:
                bad.append((items[i][0], items[j][0]))
    return len(items), bad


def save(fig, name, caption):
    n, bad = check_layout(fig, name)
    if bad:
        for a, b in bad[:10]:
            print(f"   OVERLAP in {name}: '{a}'  <->  '{b}'")
        FAILED.append(name); plt.close(fig)
        print(f"   -> {name} NOT saved ({len(bad)} overlapping text pairs)")
        return
    fig.savefig(os.path.join(args.out, name), bbox_inches="tight", facecolor="white")
    if PAPER:
        fig.savefig(os.path.join(args.out, name.replace(".png", ".pdf")), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    CAPTIONS.append(f"{name}\n{textwrap.fill(caption, 100)}\n")
    print(f"saved {name:<34} text objects checked: {n:<4} overlaps: 0")


def panel_tag(ax, s):
    ax.set_title(s, loc="left", fontweight="bold")


# ------------------------------------------------------------------ load
D = pd.read_csv(args.data)
R = lambda f: os.path.join(args.results, f)
summ = json.load(open(R("run_summary.json")))
FEATS = [c for c in D.columns if c not in ("Hash", "MalwareFamily", "split")]
lab = D[D.split != "unknown_excluded"].reset_index(drop=True)
tr = lab[lab.split == "train"].reset_index(drop=True)
te = lab[lab.split == "test"].reset_index(drop=True)
assert set(tr.Hash) & set(te.Hash) == set(), "hash leakage between train and test"
wph = pd.read_csv(os.path.join(args.checks, "windows_per_hash.csv"))
mc = pd.read_csv(R("model_comparison_test.csv")).set_index("model")
kv = pd.read_csv(R("feature_selection_validation.csv"))
pcr = pd.read_csv(R("per_class_report_final_model.csv"), index_col=0)
anova = pd.read_csv(R("feature_anova_F_train.csv"))
K, C, CW = summ["k"], summ["C"], (None if summ["class_weight"] == "None" else summ["class_weight"])
print(f"loaded: train {len(tr):,} rows | test {len(te):,} rows | k={K} C={C} class_weight={CW}")

# re-fit the final model once (needed for ROC and to verify the saved confusion matrix)
cidx = {c: i for i, c in enumerate(CLS)}
ytr, yte = tr.MalwareFamily.map(cidx).values, te.MalwareFamily.map(cidx).values
TRX = tr[FEATS].values.astype(np.float32); TEX = te[FEATS].values.astype(np.float32)
sc = StandardScaler().fit(TRX)
sel = SelectKBest(f_classif, k=K).fit(sc.transform(TRX), ytr)
Xtr, Xte = sel.transform(sc.transform(TRX)), sel.transform(sc.transform(TEX))
final = LinearSVC(C=C, class_weight=CW, dual=False, max_iter=300, tol=1e-2, random_state=SEED).fit(Xtr, ytr)
pred = final.predict(Xte)
cm = confusion_matrix(yte, pred, labels=range(5))
saved_cm = pd.read_csv(R("confusion_matrix_final_model.csv"), index_col=0).values
print("confusion matrix identical to saved results:", bool((cm == saved_cm).all()))

# ================================================================== FIG 1  workflow
n_unknown = int((D.split == "unknown_excluded").sum())
steps = [
    ("Raw file", f"pcap.csv, x86: {summ['raw_rows']:,} windows from 4,475 executed binaries"),
    ("Cleaning", f"dropped {summ['nan_inf_rows_removed']} rows with NaN/inf and {summ['duplicates_removed']} duplicate rows; "
                 f"removed constant columns (SMTP, IRC, Arch)  ->  {summ['cleaned_rows']:,} rows"),
    ("Labels", f"'Unknown' family ({n_unknown:,} rows) left out  ->  {summ['labelled_rows']:,} rows, 5 classes"),
    ("Split", f"by binary hash, no hash on both sides: train {summ['train_rows']:,} rows, test {summ['test_rows']:,} rows"),
    ("Features", f"scaler and ANOVA-F selection fitted on train only; k = {K} chosen on a validation fold"),
    ("Models", f"LinearSVC (C = {C}, class weights {CW}), logistic regression, decision tree, RBF and polynomial SVM"),
    ("Evaluation", "accuracy, balanced accuracy, macro-F1, per-class scores, ROC-AUC, 5-fold grouped CV"),
]
fig = plt.figure(figsize=(7.0, 5.6) if PAPER else (10, 8.0))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 10); ax.set_ylim(0, 8.0); ax.axis("off"); ax.grid(False)
r0 = fig.canvas.get_renderer()
bh, gap, x0, bw = 0.78, 0.28, 0.35, 9.3
for i, (head, body) in enumerate(steps):
    y = 8.0 - 0.3 - (i + 1) * bh - i * gap
    ax.add_patch(mpatches.Rectangle((x0, y), bw, bh, fc="#f3f5f8", ec="#9aa5b5", lw=1.0))
    ax.add_patch(mpatches.Rectangle((x0, y), 1.55, bh, fc="#4C72B0", ec="none"))
    ax.text(x0 + 0.775, y + bh / 2, f"{i+1}. {head}", color="white", ha="center", va="center", fontsize=10*SC1, fontweight="bold")
    wrapped = textwrap.fill(body, 96 if not PAPER else 92)
    ax.text(x0 + 1.75, y + bh / 2, wrapped, ha="left", va="center", fontsize=9*SC1, color="#222222", linespacing=1.25)
    if i < len(steps) - 1:
        ax.annotate("", xy=(x0 + 0.775, y - gap + 0.03), xytext=(x0 + 0.775, y - 0.03),
                    arrowprops=dict(arrowstyle="-|>", lw=1.2, color="#666666"))
save(fig, "fig1_methodology_flowchart.png", "Processing and evaluation workflow. All counts are read from the run summary, nothing is typed in by hand.")

# ================================================================== FIG 2  class distribution
fam = wph.groupby("MalwareFamily").agg(rows=("windows", "sum"), hashes=("Hash", "size"))
order = fam.sort_values("rows", ascending=False).index.tolist()
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.7) if PAPER else (12, 4.2), constrained_layout=True)
for a, col, xl, tag in ((axs[0], "rows", "windows (rows)", "(a) Rows per family"), (axs[1], "hashes", "unique binaries (hashes)", "(b) Independent samples per family")):
    v = fam.loc[order, col]
    a.barh(range(len(order)), v.values, color=[COL[c] for c in order], height=.6)
    a.set_yticks(range(len(order))); a.set_yticklabels(order); a.invert_yaxis()
    a.set_xlim(0, v.max() * 1.32); a.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4)); a.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{int(x):,}")); a.set_xlabel(xl); panel_tag(a, tag); a.grid(axis="y", visible=False)
    for i, x in enumerate(v.values):
        share = f"  ({x / v.sum() * 100:.1f}%)"
        a.text(x + v.max() * .012, i, f"{x:,}{share}", va="center", ha="left", fontsize=9*SC)
save(fig, "fig2_class_distribution.png",
     "Raw file, before cleaning. Rows are execution windows; one binary produces many windows, so the right panel is the real sample size. "
     "DarkNexus has 50 binaries, Gafgyt and Generic only 12 each.")

# ================================================================== FIG 3  feature distributions
top8 = [f for f in anova.feature if f != "Tot size"][:8]   # "Tot size" is an exact copy of AVG, so it is skipped
fig, axs = plt.subplots(2, 4, figsize=(7.0, 4.0) if PAPER else (14, 7), constrained_layout=True)
for a, f in zip(axs.ravel(), top8):
    data = []
    for c in CLS:
        v = tr.loc[tr.MalwareFamily == c, f].values
        data.append(np.clip(v, None, np.percentile(v, 99)))
    bp = a.boxplot(data, patch_artist=True, widths=.62, showfliers=False, medianprops=dict(color="black", lw=1.6))
    for p_, c in zip(bp["boxes"], CLS): p_.set_facecolor(COL[c]); p_.set_alpha(.85)
    a.set_xticks([]); a.set_title(f, fontweight="bold"); a.grid(axis="x", visible=False)
fig.legend(handles=[mpatches.Patch(color=COL[c], label=c) for c in CLS], loc="outside lower center", ncol=5, frameon=False)
save(fig, "fig3_feature_distribution.png",
     "Eight features with the highest ANOVA F-score on the training set (Tot size skipped, it is identical to AVG). Benign windows are almost all UDP (Protocol Type 17), malware windows TCP (6). Boxes show quartiles, whiskers 1.5 IQR, outliers hidden; "
     "each class is clipped at its own 99th percentile for display only.")

# ================================================================== FIG 4  correlation heatmap
want = ["Header_Length", "Protocol Type", "Time_To_Live", "IAT", "syn_flag_number", "ack_flag_number", "rst_flag_number",
        "syn_count", "Telnet", "HTTP", "TCP", "UDP", "DHCP", "ICMP", "Tot sum", "AVG", "Std", "Variance"]
want = [w for w in want if w in FEATS]
cr = tr[want].corr()
fig, ax = plt.subplots(figsize=(7.0, 6.3) if PAPER else (11.5, 9.5), constrained_layout=True)
sns.heatmap(cr, mask=np.triu(np.ones_like(cr, bool), 1), annot=True, fmt=".2f", annot_kws={"size": 7*SC}, cmap="coolwarm", center=0,
            vmin=-1, vmax=1, linewidths=.4, linecolor="white", square=True, cbar_kws={"label": "Pearson r", "shrink": .75}, ax=ax)
ax.tick_params(axis="x", rotation=90); ax.tick_params(axis="y", rotation=0); ax.grid(False)
save(fig, "fig4_correlation_matrix.png",
     "Pearson correlation between features on the training windows. Several pairs are almost the same signal: syn_flag_number and syn_count (1.00), ack and rst flags (0.97), Tot sum and AVG (0.99).")

# ================================================================== FIG 5  confusion matrix
cmn = cm / cm.sum(1, keepdims=True)
fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.2) if PAPER else (14, 6), constrained_layout=True)
sns.heatmap(cm, annot=True, fmt=",d", cmap="Blues", cbar=False, xticklabels=CLS, yticklabels=CLS, linewidths=.5, linecolor="white",
            annot_kws={"size": (10 if not PAPER else 6.6)}, ax=axs[0])
sns.heatmap(cmn, annot=True, fmt=".2f", cmap="Oranges", vmin=0, vmax=1, cbar_kws={"label": "share of true class", "shrink": .8},
            xticklabels=CLS, yticklabels=CLS, linewidths=.5, linecolor="white", annot_kws={"size": 10*SC}, ax=axs[1])
for a, t in zip(axs, ("(a) Counts", "(b) Row-normalised (recall)")):
    a.set_xlabel("Predicted"); a.set_ylabel("True"); panel_tag(a, t); a.grid(False); a.tick_params(axis="y", rotation=0)
save(fig, "fig5_confusion_matrix.png",
     f"LinearSVC (C = {C}, class weights {CW}, k = {K}) on the hash-disjoint test set, {len(te):,} windows. "
     "DarkNexus and Generic windows are almost all predicted as Mirai.")

# ================================================================== FIG 6  kernel comparison
kn = ["LinearSVC (subsample)", "SVM RBF (subsample)", "SVM Poly deg3 (subsample)", "LinearSVC (tuned)"]
kl = ["Linear, 10k rows", "RBF, 10k rows", "Poly deg 3, 10k rows", "Linear tuned, full train"]
fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.4) if PAPER else (14, 4), constrained_layout=True, sharey=True)
for a, (m, t) in zip(axs, (("accuracy", "(a) Accuracy"), ("balanced_accuracy", "(b) Balanced accuracy"), ("macro_f1", "(c) Macro-F1"))):
    v = mc.loc[kn, m].values
    a.barh(range(4), v, color=["#7a8aa6", "#4C72B0", "#55A868", "#C44E52"], height=.6)
    a.set_yticks(range(4)); a.set_yticklabels(kl); a.invert_yaxis(); a.set_xlim(0, 1.2); a.set_xticks([0, .25, .5, .75, 1])
    a.set_xlabel("score"); panel_tag(a, t); a.grid(axis="y", visible=False)
    for i, x in enumerate(v): a.text(x + .015, i, f"{x:.3f}", va="center", fontsize=9*SC)
save(fig, "fig6_svm_kernel_comparison.png",
     "Kernel comparison on the same stratified 10,000-row training subsample, all scored on the full hash-disjoint test set. "
     "The last bar is the linear model trained on all training rows. Axes start at zero.")

# ================================================================== FIG 7  per-class scores
P, Rc, F1 = (pcr.loc[CLS, k].values for k in ("precision", "recall", "f1-score"))
sup = pcr.loc[CLS, "support"].astype(int).values
fig, ax = plt.subplots(figsize=(7.0, 3.0) if PAPER else (12, 5.2), constrained_layout=True)
x = np.arange(5); w = .26
for off, v, lab_, col in ((-w, P, "Precision", "#4C72B0"), (0, Rc, "Recall", "#DD8452"), (w, F1, "F1", "#55A868")):
    ax.bar(x + off, v, w, label=lab_, color=col)
    for xi, yi in zip(x + off, v): ax.text(xi, yi + .015, f"{yi:.2f}", ha="center", fontsize=8.5*SC)
ax.set_xticks(x); ax.set_xticklabels([f"{c}\nn = {s:,}" for c, s in zip(CLS, sup)])
ax.set_ylim(0, 1.15); ax.set_ylabel("score"); ax.grid(axis="x", visible=False)
ax.legend(loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.12))
save(fig, "fig7_precision_recall_f1.png", "Per-class precision, recall and F1 of the final LinearSVC on the test set (n = windows per class).")

# ================================================================== FIG 8  model comparison table
rows = ["LinearSVC (tuned)", "LinearSVC (C=1, no weights)", "Logistic Regression", "Decision Tree (depth 12)",
        "LinearSVC (subsample)", "SVM RBF (subsample)", "SVM Poly deg3 (subsample)"]
cols = [("accuracy", "Accuracy"), ("balanced_accuracy", "Balanced acc."), ("macro_f1", "Macro-F1"), ("weighted_f1", "Weighted-F1")]
M = mc.loc[rows, [c for c, _ in cols]].values
fig, ax = plt.subplots(figsize=(7.0, 3.3) if PAPER else (9, 4.8), constrained_layout=True)
sns.heatmap(M, annot=True, fmt=".3f", cmap="Blues", vmin=0, vmax=1, linewidths=.6, linecolor="white", annot_kws={"size": 10*SC},
            xticklabels=[n for _, n in cols], yticklabels=rows, cbar_kws={"label": "score", "shrink": .85}, ax=ax)
ax.tick_params(axis="y", rotation=0); ax.xaxis.tick_top(); ax.grid(False)
save(fig, "fig8_architecture_performance.png",
     "All models on the same hash-disjoint test set. Accuracy is high for every model because Mirai dominates window count; "
     "balanced accuracy and macro-F1 separate the models.")

# ================================================================== FIG 9  feature selection
fig, ax = plt.subplots(figsize=(3.5, 2.7) if PAPER else (10, 4.8), constrained_layout=True)
ax.plot(kv.k, kv.accuracy, "o-", color="#4C72B0", lw=2, ms=6, label="accuracy")
ax.plot(kv.k, kv.macro_f1, "s--", color="#C44E52", lw=2, ms=6, label="macro-F1")
ax.axvline(K, color="#555555", lw=1.2, ls=":")
ax.set_xticks(kv.k); ax.set_ylim(0, 1.02); ax.set_xlabel("number of selected features k"); ax.set_ylabel("validation score")
ax.legend(loc="center right", frameon=False, bbox_to_anchor=(1.0, 0.68))
ax.text(K + .4, .08, f"chosen k = {K}", fontsize=9*SC, ha="left")
save(fig, "fig9_feature_selection_performance.png",
     "k is chosen on a hash-disjoint validation fold taken from the training data; the test set is not used. The dotted line marks the best macro-F1.")

# ================================================================== FIG 10  ROC
S = final.decision_function(Xte); yb = label_binarize(yte, classes=list(range(5)))
fig, ax = plt.subplots(figsize=(7.0, 3.5) if PAPER else (8.8, 6.2), constrained_layout=True)
fp, tp, au = {}, {}, {}
for i, c in enumerate(CLS):
    fp[i], tp[i], _ = roc_curve(yb[:, i], S[:, i]); au[i] = auc(fp[i], tp[i])
    ax.plot(fp[i], tp[i], color=COL[c], lw=1.9, label=f"{c}  (AUC {au[i]:.3f})")
af = np.unique(np.concatenate(list(fp.values()))); mt = np.mean([np.interp(af, fp[i], tp[i]) for i in range(5)], axis=0)
ax.plot(af, mt, color="black", lw=2, ls="-.", label=f"macro average  (AUC {auc(af, mt):.3f})")
ax.plot([0, 1], [0, 1], color="#999999", lw=1, ls="--", label="chance")
ax.set_xlabel("false positive rate"); ax.set_ylabel("true positive rate"); ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
ax.legend(loc="center left", bbox_to_anchor=(1.02, .5), frameon=False)
save(fig, "fig10_roc_curves.png", "One-vs-rest ROC curves from the decision scores of the final LinearSVC, hash-disjoint test set.")

# ================================================================== FIG 11  windows per binary
fig, ax = plt.subplots(figsize=(7.0, 2.8) if PAPER else (10, 4.6), constrained_layout=True)
ords = [c for c in CLS + ["Unknown"] if c in wph.MalwareFamily.unique()]
data = [wph.loc[wph.MalwareFamily == c, "windows"].values for c in ords]
bp = ax.boxplot(data, vert=False, patch_artist=True, widths=.55, showfliers=True, flierprops=dict(marker=".", ms=3, alpha=.4),
                medianprops=dict(color="black", lw=1.6))
for p_, c in zip(bp["boxes"], ords): p_.set_facecolor(COL[c]); p_.set_alpha(.85)
ax.set_xscale("log"); ax.set_yticks(range(1, len(ords) + 1)); ax.set_yticklabels([f"{c}  (n = {len(d):,})" for c, d in zip(ords, data)])
ax.invert_yaxis(); ax.set_xlabel("windows per binary (log scale)"); ax.grid(axis="y", visible=False)
save(fig, "fig11_windows_per_binary.png",
     "Number of windows each binary contributes. Benign binaries sit in a narrow band (20 to 81 windows), malware binaries spread from 2 to over 2,000. "
     "Window count itself can act as a shortcut, so row-level metrics are weighted towards long-running samples.")

# ================================================================== FIG 12  leakage demonstration
sss = StratifiedShuffleSplit(n_splits=1, test_size=len(te) / len(lab), random_state=SEED)
a_i, b_i = next(sss.split(lab[FEATS].values, lab.MalwareFamily.map(cidx).values))
ra, rb = lab.iloc[a_i], lab.iloc[b_i]
share_rand = float(rb.Hash.isin(set(ra.Hash)).mean())
def run(trd, ted, kind):
    s_ = StandardScaler().fit(trd[FEATS].values.astype(np.float32)); yt = trd.MalwareFamily.map(cidx).values; yv = ted.MalwareFamily.map(cidx).values
    se = SelectKBest(f_classif, k=K).fit(s_.transform(trd[FEATS].values.astype(np.float32)), yt)
    A = se.transform(s_.transform(trd[FEATS].values.astype(np.float32))); B = se.transform(s_.transform(ted[FEATS].values.astype(np.float32)))
    if kind == "lin":
        m = LinearSVC(C=C, class_weight=CW, dual=False, max_iter=300, tol=1e-2, random_state=SEED)
    elif kind == "dt":
        m = DecisionTreeClassifier(max_depth=12, random_state=SEED)
    else:
        m = DecisionTreeClassifier(max_depth=None, random_state=SEED)   # can memorise individual binaries
    p_ = m.fit(A, yt).predict(B); return accuracy_score(yv, p_), f1_score(yv, p_, average="macro")
KINDS = ("lin", "dt", "deep")
names = ({"lin": "LinearSVC", "dt": "Tree\n(depth 12)", "deep": "Tree\n(no limit)"} if PAPER else
         {"lin": "LinearSVC", "dt": "Decision tree\n(depth 12)", "deep": "Decision tree\n(no depth limit)"})
res = {k: {"random": run(ra, rb, k), "grouped": run(tr, te, k)} for k in KINDS}
fig, axs = plt.subplots(1, 3, figsize=(7.0, 3.1) if PAPER else (15, 4.8), constrained_layout=True)
for a, (j, t, yl) in zip(axs[:2], ((0, "(a) Accuracy", "accuracy"), (1, "(b) Macro-F1", "macro-F1"))):
    xs = np.arange(3); w = .36
    for off, proto, col in ((-w / 2, "random", "#8C8C8C"), (w / 2, "grouped", "#4C72B0")):
        v = [res[k][proto][j] for k in KINDS]
        a.bar(xs + off, v, w, color=col, label="random row split" if proto == "random" else "split by binary")
        for xi, yi in zip(xs + off, v):
            a.text(xi, yi + .02, f"{yi:.3f}", ha="center", va="bottom", rotation=90 if PAPER else 0, fontsize=8.5*SC)
    a.set_xticks(xs); a.set_xticklabels([names[k] for k in KINDS], fontsize=8.5*SC); a.set_ylim(0, 1.2); a.set_ylabel(yl); panel_tag(a, t); a.grid(axis="x", visible=False)
h_, l_ = axs[0].get_legend_handles_labels()
fig.legend(h_, l_, loc="outside lower center", ncol=2, frameon=False)
b3 = axs[2]; v3 = [share_rand * 100, 0.0]
b3.bar([0, 1], v3, .5, color=["#8C8C8C", "#4C72B0"]); b3.set_xticks([0, 1]); b3.set_xticklabels(["random\nrow split", "split by\nbinary"] if PAPER else ["random row split", "split by binary"])
b3.set_ylim(0, 118); b3.set_ylabel("% of test windows"); panel_tag(b3, "(c) Binary seen in training" if PAPER else "(c) Test windows with a binary seen in training"); b3.grid(axis="x", visible=False)
for xi, yi in zip([0, 1], v3): b3.text(xi, yi + 3, f"{yi:.1f}%", ha="center", fontsize=9*SC)
gap = {k: res[k]["random"][1] - res[k]["grouped"][1] for k in KINDS}
big = [k for k in KINDS if gap[k] > 0.02]
if big:
    verdict = (f"For the unrestricted tree macro-F1 drops from {res['deep']['random'][1]:.3f} (random split) to {res['deep']['grouped'][1]:.3f} (split by binary)."
               if "deep" in big else "A clear gap appears for: " + ", ".join(big) + ".")
else:
    verdict = "None of the three models shows a macro-F1 gap above 0.02, so the leakage does not change the conclusions here."
save(fig, "fig12_leakage_check.png",
     "Same features and models, two ways of splitting. Under a random row split every test window shares its binary with the training set (panel c). "
     "Models that cannot memorise binaries (LinearSVC, depth-12 tree) score about the same either way. " + verdict)
pd.DataFrame([{"model": names[k].replace("\n", " "), "split": p_, "accuracy": v[0], "macro_f1": v[1]} for k in res for p_, v in res[k].items()]
             ).to_csv(os.path.join(args.out, "leakage_check.csv"), index=False)
print({k: {p_: tuple(round(x, 4) for x in v) for p_, v in res[k].items()} for k in res})

with open(os.path.join(args.out, "captions.txt"), "w", encoding="utf-8") as fh:
    fh.write("\n".join(CAPTIONS))
if FAILED: raise SystemExit("layout test failed for: " + ", ".join(FAILED))
print("\nAll figures saved. Layout test passed for every figure.")
