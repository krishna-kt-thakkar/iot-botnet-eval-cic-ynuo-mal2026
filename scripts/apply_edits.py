import json,sys
v=json.load(open('../new/out/text_values.json'))
tabc=open('../new/out/table12c.tex').read()
s=open('main.tex').read()
def rep(a,b):
    global s
    assert s.count(a)==1,(s.count(a),a[:70]); s=s.replace(a,b)
rep("""Generic   & 0.000 & 98.8 & 5 of 5    & 0 of 5 \\\\
\\bottomrule
\\end{tabularx}}
\\end{table}""","""Generic   & 0.000 & 98.8 & 5 of 5    & 0 of 5 \\\\
\\bottomrule
\\end{tabularx}}

\\vspace{8pt}
{\\textbf{(d) Executable-level confusion matrix (linear SVM)}\\\\[3pt]
\\setlength{\\tabcolsep}{3pt}
\\begin{tabularx}{\\columnwidth}{@{} l C C C C C r @{}}
\\toprule
\\textbf{True \\textbackslash\\ predicted} & \\textbf{Benign} & \\textbf{DarkNexus} & \\textbf{Gafgyt} & \\textbf{Generic} & \\textbf{Mirai} & \\textbf{Recall} \\\\
\\midrule
Benign    & 855 & 0 & 0 & 0 &   1 & 0.999 \\\\
DarkNexus &   0 & 0 & 0 & 0 &  17 & 0.000 \\\\
Gafgyt    &   0 & 0 & 1 & 0 &   3 & 0.250 \\\\
Generic   &   0 & 0 & 0 & 0 &   5 & 0.000 \\\\
Mirai     &  59 & 0 & 0 & 0 & 493 & 0.893 \\\\
\\midrule
Precision & 0.935 & --- & 1.000 & --- & 0.950 & \\\\
\\bottomrule
\\end{tabularx}}
\\end{table}""")
rep("For Benign, the non-benign share and the flagged executables are false positives.}","For Benign, the non-benign share and the flagged executables are false positives. (d)~Executable-level confusion matrix from the majority vote of window labels (rows: true family; columns: predicted family; ``---'': undefined because the class is never predicted). Accuracy 0.941, balanced accuracy 0.428, macro-F1 0.457 over 1\\,434 executables.}")
rep("""and 89.3\\,\\% of Mirai executables (493 of 552).""","""and 89.3\\,\\% of Mirai executables (493 of 552). Scored at executable level with the majority vote (Table~\\ref{tab:levels}d), the model reaches an accuracy of 0.941, a balanced accuracy of 0.428 and a macro-F1 of 0.457 (95\\,\\% cluster-bootstrap interval 0.374 to 0.576); the depth-12 tree reaches 0.978, 0.448 and 0.474. Executable-level macro-F1 is therefore as low as window-level macro-F1: aggregating windows fixes detection but not family naming.""")
anchor="                & $\\Delta$      & $-$0.0001 & +0.0057 \\\\\n\\bottomrule\n\\end{tabularx}\n\\end{table}"
rep(anchor,"                & $\\Delta$      & $-$0.0001 & +0.0057 \\\\\n\\bottomrule\n\\end{tabularx}\n\n\\vspace{8pt}\n\\textbf{(c) Twenty repeated random splits (mean $\\pm$ sd)}\\\\[3pt]\n\\begin{tabularx}{\\columnwidth}{@{} l l C C C C @{}}\n\\toprule\n\\textbf{Model} & \\textbf{Split} & \\textbf{Accuracy} & \\textbf{Bal.\\ acc.} & \\textbf{Macro-F1} & \\textbf{Macro-F1 range} \\\\\n\\midrule\n"+tabc+"\n\\bottomrule\n\\end{tabularx}\n\\end{table}")
rep("$\\Delta$ is the executable split minus the random split.}","$\\Delta$ is the executable split minus the random split. (c)~Twenty repeated splits (seeds 0--19) in which one third of the executables of each family are held out (``Executable'') or one third of the windows (``Random row''); mean $\\pm$ sample standard deviation and range of macro-F1.}")
new410=f"""To check that this does not depend on one draw, we repeated the comparison for 20 seeds (Table~\\ref{{tab:stability}}c, Fig.~\\ref{{fig:repeat}}). In each seed one third of the executables of every family were held out (the scikit-learn splitter \\texttt{{StratifiedGroupKFold}} does not randomise the rare families: it put the same Gafgyt and Generic executables in the test fold for every seed, so we did not use it here). With executable-disjoint splits the linear model reached a macro-F1 of ${v['sv_e_mean']}\\pm{v['sv_e_sd']}$ (range {v['sv_e_min']} to {v['sv_e_max']}) and the tree ${v['tr_e_mean']}\\pm{v['tr_e_sd']}$ (range {v['tr_e_min']} to {v['tr_e_max']}). The spread comes mostly from which Gafgyt executables fall into the test set: the Gafgyt F1 of the linear model ranged from {v['gafmin']} to {v['gafmax']}. Random row splits gave nearly the same means ({v['sv_r_mean']} and {v['tr_r_mean']}) with a much smaller spread. The mean macro-F1 difference between random and executable splits was {v['sd_sv']} for the linear model (random higher in {v['sd_sv_n']} of 20 seeds) and {v['sd_tr']} for the tree ({v['sd_tr_n']} of 20), far below the spread across draws, so in these data a random row split did not systematically inflate the scores. The tree scored higher than the linear model in {v['tm_n']} of 20 seeds on macro-F1 (mean difference {v['tm_d']}) and in {v['tb_n']} of 20 on balanced accuracy.

\\begin{{figure}}[!htbp]
\\centering
\\includegraphics[width=0.96\\textwidth]{{figures_paper/fig13_repeated_splits.png}}
\\caption{{Twenty repeated splits: accuracy, balanced accuracy and macro-F1 of the linear SVM and the depth-12 tree, with executable-disjoint and random row splits.}}
\\label{{fig:repeat}}
\\end{{figure}}

"""
rep("We found no sign that the random split inflated the scores.\n\n","We found no sign that the random split inflated the scores in this single split.\n\n"+new410)
rep("Here it did not. Macro-F1 under the random split was lower than under the executable split for all three models, and the largest gap (0.033) is smaller than the cross-validation spread (0.056).",
f"Here it did not. In the single split, macro-F1 under the random split was lower than under the executable split for all three models, and the largest gap (0.033) is smaller than the cross-validation spread (0.056). Over 20 repeated splits the mean difference was {v['sd_sv']} (linear) and {v['sd_tr']} (tree), while the spread across executable draws was {v['sv_e_sd']} and {v['tr_e_sd']}.")
rep("Most results come from one held-out split, and cross-validation was run for two models only.","The main results come from one held-out split; cross-validation was run for two models and the 20 repeated splits for the linear model and the tree only, and they show that macro-F1 moves by several hundredths with the draw of executables. No ARM or MIPS data were used, so nothing is claimed across architectures. The code is not yet public; a repository link will be added before publication.")
rep("Window-level traffic features alone are therefore enough to detect these botnets but not to tell Mirai, DarkNexus and Generic apart.","In this x86 sandbox data, window-level traffic features separated the benign programs from the botnet samples at executable level but did not separate Mirai, DarkNexus and Generic, and the benign programs may be easier to separate than real traffic would be.")
rep("Window-level traffic features alone sufficed to detect these botnets but not to distinguish Mirai, DarkNexus and Generic from one another.","In this x86 sandbox data, window-level traffic features separated benign from botnet executables but not Mirai, DarkNexus and Generic from one another.")
rep("changed accuracy by less than 0.002 and macro-F1 by at most 0.033, within the fold-to-fold standard deviation.","changed accuracy by less than 0.002 and macro-F1 by at most 0.033; over 20 repeated splits, macro-F1 varied by 0.03 (linear) to 0.05 (tree) with the executables drawn, more than the difference between split types.")
rep("Features were standardised with statistics from the part of the data used for fitting.","Features were standardised with statistics from the part of the data used for fitting. Section~\\ref{sec:res_cv} also uses 20 repeated class-stratified random splits by executable (seeds 0--19).")
rep("All code is in Python 3.12.3 with scikit-learn 1.8.0.","All code is in Python 3.12.3 with scikit-learn 1.8.0; the repeated-split and executable-level confusion analyses were run with 1.9.1.")
open('main.tex','w').write(s); print('ok')
