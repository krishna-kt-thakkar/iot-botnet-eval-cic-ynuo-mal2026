"""Independent re-run from the cleaned+split CSV (written by me, not taken from the package).
Pipeline as in the paper: Unknown removed, 37 numeric features, SelectKBest(f_classif,k=25) and
StandardScaler fitted on train only. Outputs go to the directory given as argv[2]."""
import sys, os, json
import numpy as np, pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix

csv, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
L = ['Benign', 'DarkNexus', 'Gafgyt', 'Generic', 'Mirai']
raw = pd.read_csv(csv)

# ---- Fig. 3 / windows-per-executable table (includes Unknown, as in the package CSV)
g = raw.groupby(['MalwareFamily', 'Hash']).size().rename('n').reset_index()
st = g.groupby('MalwareFamily')['n'].describe()
st.to_csv(f'{out}/windows_per_executable_stats_recomputed.csv')

df = raw[raw.MalwareFamily != 'Unknown'].copy()
feat = [c for c in df.columns if c not in ('MalwareFamily', 'Hash', 'split') and df[c].dtype in (np.float64, np.int64)]
tr, te = df[df.split == 'train'], df[df.split == 'test']
Xtr, ytr, Xte, yte = tr[feat].values, tr.MalwareFamily.values, te[feat].values, te.MalwareFamily.values
sel = SelectKBest(f_classif, k=25).fit(Xtr, ytr)
Xtr_k, Xte_k = sel.transform(Xtr), sel.transform(Xte)
sc = StandardScaler().fit(Xtr_k)
Xtr_s, Xte_s = sc.transform(Xtr_k), sc.transform(Xte_k)
print('features', len(feat), 'train', len(tr), 'test', len(te), 'test exes', te.Hash.nunique(), flush=True)

models = {
 'Linear SVM (balanced, main)': (LinearSVC(C=0.1, class_weight='balanced', tol=1e-2, max_iter=300, random_state=42), True),
 'Decision tree d=12 (unweighted)': (DecisionTreeClassifier(max_depth=12, random_state=42), False),
 'Decision tree d=12 (balanced)': (DecisionTreeClassifier(max_depth=12, class_weight='balanced', random_state=42), False),
 'Logistic regression (unweighted)': (LogisticRegression(max_iter=1000, random_state=42), True),
 'Logistic regression (balanced)': (LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42), True),
}
rows, preds = [], {}
for name, (m, scaled) in models.items():
    m.fit(Xtr_s if scaled else Xtr_k, ytr)
    p = m.predict(Xte_s if scaled else Xte_k)
    preds[name] = p
    cm = confusion_matrix(yte, p, labels=L)
    tp = np.diag(cm); rs = cm.sum(1); cs = cm.sum(0)
    rec = tp / rs; prec = np.divide(tp, cs, out=np.zeros(5), where=cs > 0)
    f1 = np.divide(2 * tp, rs + cs, out=np.zeros(5), where=(rs + cs) > 0)
    r = {'Model': name, 'Accuracy': tp.sum() / cm.sum(), 'Balanced acc': rec.mean(), 'Macro-F1': f1.mean(), 'Weighted F1': (f1 * rs).sum() / rs.sum()}
    for i, l in enumerate(L): r[f'Recall {l}'] = rec[i]
    for i, l in enumerate(L): r[f'Precision {l}'] = prec[i]
    rows.append(r); print(name, {k: round(v, 4) for k, v in r.items() if k != 'Model'}, flush=True)
    if 'main' in name: pd.DataFrame(cm, index=L, columns=L).to_csv(f'{out}/confusion_matrix_svm_recomputed.csv')
pd.DataFrame(rows).round(4).to_csv(f'{out}/fair_comparison_recomputed.csv', index=False)

# ---- executable-level cluster bootstrap from per-executable confusion tensors
hashes = te.Hash.values
uh, inv = np.unique(hashes, return_inverse=True)
yi = pd.Categorical(yte, categories=L).codes
def tensor(p):
    pi = pd.Categorical(p, categories=L).codes
    T = np.zeros((len(uh), 5, 5)); np.add.at(T, (inv, yi, pi), 1); return T.reshape(len(uh), 25)
def metrics(C):  # C: (R,25) -> acc, balacc, macroF1 with sklearn's label convention (labels seen in truth or prediction)
    C = C.reshape(-1, 5, 5); tp = np.einsum('rii->ri', C); rs = C.sum(2); cs = C.sum(1)
    acc = tp.sum(1) / C.sum((1, 2))
    okr = rs > 0; ba = np.where(okr, tp / np.maximum(rs, 1), 0).sum(1) / okr.sum(1)
    uni = (rs + cs) > 0; f1 = np.where(uni, 2 * tp / np.maximum(rs + cs, 1), 0).sum(1) / uni.sum(1)
    return acc, ba, f1
rng = np.random.default_rng(42); R = 5000
W = np.stack([np.bincount(rng.integers(0, len(uh), len(uh)), minlength=len(uh)) for _ in range(R)]).astype(float)
res, bs = [], {}
for name in ('Linear SVM (balanced, main)', 'Decision tree d=12 (unweighted)'):
    T = tensor(preds[name]); pt = metrics(T.sum(0, keepdims=True)); bt = metrics(W @ T); bs[name] = bt
    for k, nm in enumerate(['Accuracy', 'Balanced acc', 'Macro-F1']):
        res.append({'Model': name, 'Metric': nm, 'Point estimate': pt[k][0], 'Bootstrap mean': bt[k].mean(),
                    'CI2.5': np.percentile(bt[k], 2.5), 'CI97.5': np.percentile(bt[k], 97.5), 'Resamples': R})
a, b = 'Decision tree d=12 (unweighted)', 'Linear SVM (balanced, main)'
for k, nm in enumerate(['Accuracy', 'Balanced acc', 'Macro-F1']):
    d = bs[a][k] - bs[b][k]
    pt = metrics(tensor(preds[a]).sum(0, keepdims=True))[k][0] - metrics(tensor(preds[b]).sum(0, keepdims=True))[k][0]
    res.append({'Model': 'Tree(unweighted) minus SVM (paired)', 'Metric': nm, 'Point estimate': pt, 'Bootstrap mean': d.mean(),
                'CI2.5': np.percentile(d, 2.5), 'CI97.5': np.percentile(d, 97.5), 'Resamples': R})
pd.DataFrame(res).round(4).to_csv(f'{out}/cluster_bootstrap_recomputed.csv', index=False)
print(pd.DataFrame(res).round(4).to_string(), flush=True)
