"""Executable-level evaluation, duplicate feature audit, and repeated-split stability experiments.
Usage: python3 -I new_experiments.py <csv> <outdir> part1|part3|part2|part2b|part2c [seed_start seed_stop seed_step]"""
import sys, os, warnings
import numpy as np, pandas as pd
import sklearn
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
warnings.filterwarnings('ignore')
csv, out, part = sys.argv[1:4]
os.makedirs(out, exist_ok=True)
L = ['Benign', 'DarkNexus', 'Gafgyt', 'Generic', 'Mirai']
raw = pd.read_csv(csv)
df = raw[raw.MalwareFamily != 'Unknown'].reset_index(drop=True)
FEAT = [c for c in df.columns if c not in ('MalwareFamily', 'Hash', 'split')]
assert len(FEAT) == 37 and len(df) == 423336
X, y, H = df[FEAT].values, df.MalwareFamily.values, df.Hash.values

def scores(yt, yp):
    cm = confusion_matrix(yt, yp, labels=L); tp = np.diag(cm); rs = cm.sum(1); cs = cm.sum(0)
    ok = rs > 0; uni = (rs + cs) > 0
    rec = np.divide(tp, rs, out=np.zeros(5), where=ok)
    f1 = np.divide(2 * tp, rs + cs, out=np.zeros(5), where=uni)
    prec = np.divide(tp, cs, out=np.zeros(5), where=cs > 0)
    return dict(acc=tp.sum() / cm.sum(), bal=rec[ok].mean(), mf1=f1[uni].mean()), cm, rec, prec, f1

def fit_predict(tr, te):
    sel = SelectKBest(f_classif, k=25).fit(X[tr], y[tr])
    a, b = sel.transform(X[tr]), sel.transform(X[te])
    sc = StandardScaler().fit(a)
    svm = LinearSVC(C=0.1, class_weight='balanced', tol=1e-2, max_iter=300, random_state=42).fit(sc.transform(a), y[tr])
    tree = DecisionTreeClassifier(max_depth=12, random_state=42).fit(a, y[tr])
    return svm.predict(sc.transform(b)), tree.predict(b)

def exec_table(hashes, ytrue, ypred):
    d = pd.DataFrame({'h': hashes, 't': ytrue, 'p': ypred})
    rows = []
    for h, g in d.groupby('h', sort=True):
        cnt = g.p.value_counts()
        maj = sorted(cnt.index, key=lambda c: (-cnt[c], c))[0]
        nb = (g.p != 'Benign').mean()
        rows.append((h, g.t.iloc[0], len(g), maj, nb))
    return pd.DataFrame(rows, columns=['hash', 'true', 'n', 'major', 'nonbenign'])

def exec_rules(et, thr=0.30):
    flagged = et.nonbenign >= thr
    # Rule M: family = most frequent window label over all windows (majority vote)
    # Rule F: flagged if >=30% windows non-benign; family = most frequent label among non-benign windows needs window labels -> use 'maj_nb'
    return flagged

if part == 'part1':
    te = (raw[raw.MalwareFamily != 'Unknown'].reset_index(drop=True).split == 'test').values
    tr = ~te
    assert not set(H[tr]) & set(H[te])
    ps, pt = fit_predict(np.where(tr)[0], np.where(te)[0])
    res = []; lines = []
    for name, p in (('Linear SVM', ps), ('Decision tree d=12', pt)):
        et = exec_table(H[te], y[te], p)
        et.to_csv(f'{out}/exec_level_table_{name.split()[0].lower()}.csv', index=False)
        # rule M : majority vote
        sc_m, cm_m, rec_m, prec_m, f1_m = scores(et.true.values, et.major.values)
        pd.DataFrame(cm_m, index=L, columns=L).to_csv(f'{out}/exec_level_confusion_majority_{name.split()[0].lower()}.csv')
        # rule F : flagged (>=30% non-benign) -> family = most frequent non-benign window label, else Benign
        d = pd.DataFrame({'h': H[te], 'p': p})
        famF = {}
        for h, g in d.groupby('h'):
            nb = g.p[g.p != 'Benign']
            if len(g) and (len(nb) / len(g)) >= 0.30:
                c = nb.value_counts(); famF[h] = sorted(c.index, key=lambda k: (-c[k], k))[0]
            else: famF[h] = 'Benign'
        et['famF'] = et.hash.map(famF)
        sc_f, cm_f, rec_f, prec_f, f1_f = scores(et.true.values, et.famF.values)
        pd.DataFrame(cm_f, index=L, columns=L).to_csv(f'{out}/exec_level_confusion_flagrule_{name.split()[0].lower()}.csv')
        for rule, sc, rec, prec, f1, cm in (('majority vote', sc_m, rec_m, prec_m, f1_m, cm_m), ('30% flag then most frequent non-benign label', sc_f, rec_f, prec_f, f1_f, cm_f)):
            r = {'Model': name, 'Rule': rule, 'Executables': len(et), 'Accuracy': sc['acc'], 'Balanced acc': sc['bal'], 'Macro-F1': sc['mf1']}
            for i, l in enumerate(L): r[f'Recall {l}'] = rec[i]
            for i, l in enumerate(L): r[f'Precision {l}'] = prec[i]
            for i, l in enumerate(L): r[f'F1 {l}'] = f1[i]
            res.append(r)
        # paper's definition (Table 9): flagged>=30% ; family correct = most frequent window label among ALL windows
        fl = et.nonbenign >= 0.30
        for l in L[1:]:
            s = et[et.true == l]
            res.append({'Model': name, 'Rule': 'Table 9 definition (flagged; family = majority of all windows)', 'Class': l, 'Executables': len(s),
                        'Flagged': int((s.nonbenign >= .30).sum()), 'Family correct (majority)': int((s.major == l).sum())})
        # bootstrap over executables for macro-F1 / balanced accuracy under majority vote and flag rule
        rng = np.random.default_rng(42); R = 5000; n = len(et)
        ti = pd.Categorical(et.true, categories=L).codes
        for rule, col in (('majority vote', 'major'), ('30% flag rule', 'famF')):
            pi = pd.Categorical(et[col], categories=L).codes
            T = np.zeros((n, 25)); T[np.arange(n), ti * 5 + pi] = 1
            W = np.stack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(R)]).astype(float)
            C = (W @ T).reshape(R, 5, 5); tp = np.einsum('rii->ri', C); rs = C.sum(2); cs = C.sum(1)
            okr = rs > 0; ba = np.where(okr, tp / np.maximum(rs, 1), 0).sum(1) / okr.sum(1)
            uni = (rs + cs) > 0; f1 = np.where(uni, 2 * tp / np.maximum(rs + cs, 1), 0).sum(1) / uni.sum(1)
            for nm, v in (('Balanced acc', ba), ('Macro-F1', f1)):
                res.append({'Model': name, 'Rule': rule + ' (bootstrap over executables, 5000, seed 42)', 'Metric': nm, 'Boot mean': v.mean(), 'CI2.5': np.percentile(v, 2.5), 'CI97.5': np.percentile(v, 97.5)})
    pd.DataFrame(res).round(4).to_csv(f'{out}/exec_level_metrics.csv', index=False)
    print(pd.DataFrame(res).round(4).to_string())
    print('sklearn', sklearn.__version__)

elif part == 'part3':
    te = (raw[raw.MalwareFamily != 'Unknown'].reset_index(drop=True).split == 'test').values
    hv = pd.util.hash_pandas_object(df[FEAT], index=False).values
    d = pd.DataFrame({'hv': hv, 'y': y, 'h': H, 'te': te})
    trs = d[~d.te].groupby('hv').y.agg(lambda s: set(s)); trh = d[~d.te].groupby('hv').h.agg(lambda s: set(s))
    t = d[d.te].copy()
    t['in_train'] = t.hv.isin(trs.index)
    t['same_label'] = [ (yy in trs[v]) if v in trs.index else False for v, yy in zip(t.hv, t.y)]
    rows = []
    for l in L + ['All']:
        s = t if l == 'All' else t[t.y == l]
        rows.append({'Class': l, 'Test windows': len(s), 'Feature vector also in training': int(s.in_train.sum()),
                     'Share (%)': round(100 * s.in_train.mean(), 3), 'Same label in training': int(s.same_label.sum()),
                     'Only different label in training': int((s.in_train & ~s.same_label).sum())})
    # duplicates inside the file by feature vector (all labelled rows)
    dup_all = d.duplicated('hv', keep=False).sum()
    pd.DataFrame(rows).to_csv(f'{out}/duplicate_audit.csv', index=False)
    print(pd.DataFrame(rows).to_string()); print('rows sharing a feature vector with another row (all labelled):', int(dup_all), 'of', len(d))
    print('distinct feature vectors:', len(set(hv)), 'rows', len(hv))

elif part == 'part2':
    s0, s1, st = [int(v) for v in sys.argv[4:7]]
    rows = []
    for seed in range(s0, s1, st):
        for split in ('executable', 'random'):
            if split == 'executable':
                sp = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=seed)
                tr, te = next(sp.split(X, y, groups=H))
                assert not set(H[tr]) & set(H[te])
            else:
                sp = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
                tr, te = next(sp.split(X, y))
            ps, pt = fit_predict(tr, te)
            seen = np.isin(H[te], np.unique(H[tr])).mean()
            for name, p in (('Linear SVM', ps), ('Decision tree d=12', pt)):
                sc, cm, rec, prec, f1 = scores(y[te], p)
                r = dict(seed=seed, split=split, model=name, test_windows=len(te), test_exec=len(np.unique(H[te])),
                         test_windows_exec_in_train_pct=round(100 * seen, 2), **sc)
                for i, l in enumerate(L): r[f'recall_{l}'] = rec[i]; r[f'f1_{l}'] = f1[i]
                for l in L: r[f'n_exec_{l}'] = len(np.unique(H[te][y[te] == l]))
                et = exec_table(H[te], y[te], p); mal = et[et.true != 'Benign']; ben = et[et.true == 'Benign']
                r['exec_malware_flagged_pct'] = round(100 * (mal.nonbenign >= .3).mean(), 2); r['exec_benign_flagged'] = int((ben.nonbenign >= .3).sum()); r['exec_benign'] = len(ben)
                rows.append(r)
            pd.DataFrame(rows).to_csv(f'{out}/repeated_splits_per_seed_{s0}_{st}.csv', index=False)
            print('seed', seed, split, 'done', flush=True)

elif part == 'part2b':
    # class-stratified random executable hold-out: one third of the executables of every family go to the test set
    s0, s1, st = [int(v) for v in sys.argv[4:7]]
    fam_of = df.groupby('Hash').MalwareFamily.nunique(); assert (fam_of == 1).all()
    ex = df.groupby('Hash').MalwareFamily.first()
    rows = []
    for seed in range(s0, s1, st):
        rng = np.random.default_rng(1000 + seed)
        test_h = []
        for fam in L:
            hs = np.array(sorted(ex.index[ex == fam])); rng.shuffle(hs); test_h += list(hs[:int(round(len(hs) / 3))])
        te_mask = np.isin(H, test_h); tr, te = np.where(~te_mask)[0], np.where(te_mask)[0]
        assert not set(H[tr]) & set(H[te])
        ps, pt = fit_predict(tr, te)
        for name, p in (('Linear SVM', ps), ('Decision tree d=12', pt)):
            sc, cm, rec, prec, f1 = scores(y[te], p)
            r = dict(seed=seed, split='executable_random', model=name, test_windows=len(te), test_exec=len(np.unique(H[te])), test_windows_exec_in_train_pct=0.0, **sc)
            for i, l in enumerate(L): r[f'recall_{l}'] = rec[i]; r[f'f1_{l}'] = f1[i]
            for l in L: r[f'n_exec_{l}'] = len(np.unique(H[te][y[te] == l]))
            et = exec_table(H[te], y[te], p); mal = et[et.true != 'Benign']; ben = et[et.true == 'Benign']
            r['exec_malware_flagged_pct'] = round(100 * (mal.nonbenign >= .3).mean(), 2); r['exec_benign_flagged'] = int((ben.nonbenign >= .3).sum()); r['exec_benign'] = len(ben)
            rows.append(r)
        pd.DataFrame(rows).to_csv(f'{out}/repeated_execrandom_per_seed_{s0}_{st}.csv', index=False)
        print('seed', seed, 'done', flush=True)

elif part == 'part2c':
    # does StratifiedGroupKFold change the rare-class test executables across seeds?
    ex = df.groupby('Hash').MalwareFamily.first(); X0 = np.zeros((len(df), 1)); res = []
    sets = {}
    for seed in range(20):
        tr, te = next(StratifiedGroupKFold(3, shuffle=True, random_state=seed).split(X0, y, groups=H))
        sets[seed] = set(H[te])
    for fam in ['DarkNexus', 'Gafgyt', 'Generic']:
        fh = set(ex.index[ex == fam]); distinct = len({frozenset(sets[s] & fh) for s in sets})
        res.append({'Family': fam, 'Executables': len(fh), 'Seeds': 20, 'Distinct test sets of this family across seeds': distinct})
    pd.DataFrame(res).to_csv(f'{out}/sgkf_rare_class_check.csv', index=False); print(pd.DataFrame(res).to_string())
