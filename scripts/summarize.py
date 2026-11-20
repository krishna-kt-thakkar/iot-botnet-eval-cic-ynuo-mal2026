import sys, glob, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
out, figpath = sys.argv[1:3]
old = pd.concat([pd.read_csv(f) for f in glob.glob(f'{out}/repeated_splits_per_seed_*.csv')]).drop_duplicates(['seed','split','model'])
old['split'] = old.split.replace({'executable': 'sgkf'})
new = pd.concat([pd.read_csv(f) for f in glob.glob(f'{out}/repeated_execrandom_per_seed_*.csv')]).drop_duplicates(['seed','split','model'])
new['split'] = new.split.replace({'executable_random': 'executable'})
d = pd.concat([old, new]).sort_values(['model','split','seed'])
d.to_csv(f'{out}/repeated_splits_per_seed.csv', index=False)
S = []
for (m, s), g in d.groupby(['model', 'split']):
    r = {'Model': m, 'Split': s, 'Seeds': g.seed.nunique()}
    for c, n in (('acc', 'Accuracy'), ('bal', 'Balanced acc'), ('mf1', 'Macro-F1')):
        r[n + ' mean'] = g[c].mean(); r[n + ' sd'] = g[c].std(ddof=1); r[n + ' min'] = g[c].min(); r[n + ' max'] = g[c].max()
    r['Test windows in seen executables (%) mean'] = g.test_windows_exec_in_train_pct.mean()
    S.append(r)
S = pd.DataFrame(S); S.round(4).to_csv(f'{out}/repeated_splits_summary.csv', index=False)
# paired differences random minus executable within seed (split names: executable = class-stratified executable hold-out, random = random row split, sgkf = StratifiedGroupKFold)
P = []
for m, g in d.groupby('model'):
    a = g[g.split == 'executable'].set_index('seed'); b = g[g.split == 'random'].set_index('seed')
    k = a.index.intersection(b.index)
    for c, n in (('acc', 'Accuracy'), ('bal', 'Balanced acc'), ('mf1', 'Macro-F1')):
        diff = (b.loc[k, c] - a.loc[k, c])
        P.append({'Model': m, 'Metric': n, 'Seeds': len(k), 'Random minus executable mean': diff.mean(), 'sd': diff.std(ddof=1),
                  'min': diff.min(), 'max': diff.max(), 'Seeds where random is higher': int((diff > 0).sum())})
P = pd.DataFrame(P); P.round(4).to_csv(f'{out}/repeated_splits_paired_differences.csv', index=False)
# executable-level flagging across seeds (executable split)
E = d[d.split == 'executable'].groupby('model').agg(flag_mean=('exec_malware_flagged_pct', 'mean'), flag_min=('exec_malware_flagged_pct', 'min'), flag_max=('exec_malware_flagged_pct', 'max'),
     fp_mean=('exec_benign_flagged', 'mean'), fp_max=('exec_benign_flagged', 'max')).reset_index()
E.round(3).to_csv(f'{out}/repeated_splits_exec_flagging.csv', index=False)
print(S.round(4).to_string()); print(P.round(4).to_string()); print(E.round(3).to_string())
# figure
fig, ax = plt.subplots(1, 3, figsize=(11, 3.6))
cols = {'executable': '#4C72B0', 'random': '#8C8C8C'}
order = [('Linear SVM', 'executable'), ('Linear SVM', 'random'), ('Decision tree d=12', 'executable'), ('Decision tree d=12', 'random')]
labs = ['Linear\nexecutable', 'Linear\nrandom', 'Tree\nexecutable', 'Tree\nrandom']
rng = np.random.default_rng(1)
for a, (c, t) in zip(ax, (('acc', 'Accuracy'), ('bal', 'Balanced accuracy'), ('mf1', 'Macro-F1'))):
    for i, (m, s) in enumerate(order):
        v = d[(d.model == m) & (d.split == s)][c].values
        a.scatter(i + rng.uniform(-.12, .12, len(v)), v, s=14, color=cols[s], alpha=.75, zorder=3)
        a.hlines(v.mean(), i - .3, i + .3, color='black', lw=1.6, zorder=4)
    a.set_xticks(range(4)); a.set_xticklabels(labs, fontsize=8); a.set_title(t, fontsize=10, fontweight='bold', loc='left')
    a.grid(axis='y', alpha=.3); a.spines[['top', 'right']].set_visible(False)
fig.tight_layout(); fig.savefig(figpath, dpi=300)
