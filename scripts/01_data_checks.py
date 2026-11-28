"""
01_data_checks.py
Independent consistency checks on the CIC-YNU-IoTMal 2026 x86 files (pcap.csv, sar.csv).

Each check prints PASS / WARN / FAIL and the numbers behind it. Nothing is assumed:
the official figures (row counts, feature counts) were taken from the UNB CIC dataset page
(https://www.unb.ca/cic/datasets/ynu-iot-2026.html, Table 1, x86 row).

Usage:
    python 01_data_checks.py --pcap pcap.csv --sar sar.csv --out results_checks
"""
import argparse, os
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--pcap", required=True)
ap.add_argument("--sar", required=True)
ap.add_argument("--out", required=True)
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)

OFFICIAL = {"pcap_rows": 455_641, "sar_rows": 529_212, "pcap_features": 40, "sar_features": 409}
lines, table = [], []


def say(s=""):
    print(s, flush=True)
    lines.append(s)


def record(name, status, detail):
    table.append({"check": name, "status": status, "detail": detail})
    say(f"[{status:<4}] {name}: {detail}")


# ------------------------------------------------------------------ PCAP
say("=" * 78)
say("PCAP FILE")
say("=" * 78)
p = pd.read_csv(args.pcap)
labels = ["MalwareFamily", "Hash", "Arch"]
feat = [c for c in p.columns if c not in labels]

record("pcap row count vs official table", "PASS" if len(p) == OFFICIAL["pcap_rows"] else "FAIL",
       f"file {len(p):,} | official {OFFICIAL['pcap_rows']:,}")
record("pcap feature count vs official table", "PASS" if len(feat) == OFFICIAL["pcap_features"] else "WARN",
       f"file {len(feat)} numeric feature columns | official {OFFICIAL['pcap_features']}")
record("architecture column", "PASS" if set(p.Arch.unique()) == {"x86"} else "FAIL", f"values {p.Arch.unique().tolist()}")

# value ranges
frac_cols = ["fin_flag_number", "syn_flag_number", "rst_flag_number", "psh_flag_number", "ack_flag_number",
             "ece_flag_number", "cwr_flag_number", "HTTP", "HTTPS", "DNS", "Telnet", "SMTP", "SSH", "IRC",
             "TCP", "UDP", "DHCP", "ARP", "ICMP", "IGMP", "IPv", "LLC"]
bad = {c: int(((p[c] < 0) | (p[c] > 1)).sum()) for c in frac_cols}
bad = {k: v for k, v in bad.items() if v}
record("flag / protocol fractions inside [0,1]", "PASS" if not bad else "FAIL", f"violations: {bad or 'none'}")
record("Time_To_Live inside [0,255]", "PASS" if p.Time_To_Live.between(0, 255).all() else "FAIL",
       f"min {p.Time_To_Live.min():.1f} max {p.Time_To_Live.max():.1f}")
cnt_cols = ["ack_count", "syn_count", "fin_count", "rst_count"]
record("packet counts within window size (0..Number)", "PASS" if all((p[c] >= 0).all() and (p[c] <= p.Number).all() for c in cnt_cols) else "WARN",
       f"max count {p[cnt_cols].max().max():.0f}, max Number {p.Number.max():.0f}")

# arithmetic that must hold if the features were really computed from packet windows
ok = p.replace([np.inf, -np.inf], np.nan).dropna(subset=["Tot sum", "Number", "AVG", "Std", "Variance", "Min", "Max"])
e_avg = (ok["Tot sum"] / ok["Number"] - ok["AVG"]).abs()
record("AVG == Tot sum / Number", "PASS" if (e_avg < 1e-6).mean() > 0.999 else "WARN",
       f"{(e_avg < 1e-6).mean():.4%} of rows exact (max error {e_avg.max():.3g})")
e_var = (ok["Std"] ** 2 - ok["Variance"]).abs() / (ok["Variance"].abs() + 1e-9)
record("Variance == Std^2", "PASS" if (e_var < 1e-6).mean() > 0.999 else "WARN",
       f"{(e_var < 1e-6).mean():.4%} of rows exact")
order_ok = ((ok["Min"] <= ok["AVG"] + 1e-9) & (ok["AVG"] <= ok["Max"] + 1e-9)).mean()
record("Min <= AVG <= Max", "PASS" if order_ok > 0.999 else "WARN", f"{order_ok:.4%} of rows")
record("Tot size duplicates AVG", "WARN" if (ok["Tot size"] == ok["AVG"]).mean() > 0.99 else "PASS",
       f"Tot size == AVG in {(ok['Tot size'] == ok['AVG']).mean():.2%} of rows (redundant column; keep only one in models)")

# NaN / inf
nan_c = p[feat].isna().sum(); nan_c = nan_c[nan_c > 0].to_dict()
inf_c = pd.Series(np.isinf(p[feat].values).sum(0), index=feat); inf_c = inf_c[inf_c > 0].to_dict()
record("NaN / inf cells", "WARN" if (nan_c or inf_c) else "PASS", f"NaN {nan_c or 'none'} | inf {inf_c or 'none'}")

# label consistency
multi = p.groupby("Hash").MalwareFamily.nunique()
record("each hash has exactly one family label", "PASS" if (multi == 1).all() else "FAIL",
       f"{int((multi > 1).sum())} hashes with >1 label out of {len(multi):,}")
fv = p[feat].replace([np.inf, -np.inf], np.nan).dropna()
fv = fv.assign(lbl=p.loc[fv.index, "MalwareFamily"])
d = fv.groupby(feat).lbl.nunique()
record("identical feature vectors with different labels", "PASS" if (d > 1).sum() < 0.001 * len(fv) else "WARN",
       f"{int((d > 1).sum()):,} conflicting vectors out of {len(d):,} unique vectors")
dup_rate = p.duplicated(subset=feat).mean()
record("exact duplicate feature rows", "WARN" if dup_rate > 0.001 else "PASS", f"{dup_rate:.3%} of rows ({int(p.duplicated(subset=feat).sum()):,})")

# windows per hash
wph = p.groupby(["MalwareFamily", "Hash"]).size().rename("windows").reset_index()
wph.to_csv(os.path.join(args.out, "windows_per_hash.csv"), index=False)
summ = wph.groupby("MalwareFamily").windows.describe()[["count", "min", "50%", "mean", "max"]].round(1)
summ.to_csv(os.path.join(args.out, "windows_per_hash_summary.csv"))
say("\nWindows per hash (each hash = one executed binary):\n" + summ.to_string())
record("rows are NOT independent samples", "WARN",
       f"{len(p):,} rows come from only {p.Hash.nunique():,} binaries (median {wph.windows.median():.0f} windows per binary) -> split by hash")

fam_n = p.MalwareFamily.value_counts().to_dict()
record("family labels present", "PASS", str(fam_n))
fam_hash = p.groupby("MalwareFamily").Hash.nunique().to_dict()
say(f"Unique hashes per family: {fam_hash}")

# ------------------------------------------------------------------ SAR (only the columns needed)
say("\n" + "=" * 78)
say("SAR FILE (read in chunks, only the columns needed)")
say("=" * 78)
head = pd.read_csv(args.sar, nrows=0).columns.tolist()
cpu_parts = [f"cpu-load[0].{x}" for x in ("usr", "nice", "sys", "iowait", "steal", "irq", "soft", "guest", "gnice", "idle")]
use = ["Hash", "MalwareFamily", "Arch"] + [c for c in cpu_parts if c in head]
rows, fam_counts, hash_fam = 0, {}, {}
cpu_err, cpu_n = 0.0, 0
cpu_bad, nan_cells = 0, 0
for ch in pd.read_csv(args.sar, usecols=use, chunksize=150_000):
    rows += len(ch)
    for k, v in ch.MalwareFamily.value_counts().items():
        fam_counts[k] = fam_counts.get(k, 0) + int(v)
    for h, f_ in ch.drop_duplicates("Hash")[["Hash", "MalwareFamily"]].itertuples(index=False):
        hash_fam.setdefault(h, set()).add(f_)
    tot = ch[[c for c in cpu_parts if c in ch.columns]].sum(axis=1)
    cpu_bad += int(((tot - 100).abs() > 1.0).sum()); cpu_n += len(ch)
    nan_cells += int(ch.isna().sum().sum())
record("sar row count vs official table", "PASS" if rows == OFFICIAL["sar_rows"] else "FAIL", f"file {rows:,} | official {OFFICIAL['sar_rows']:,}")
record("sar column count vs official table", "PASS" if len(head) - 3 == OFFICIAL["sar_features"] else "WARN",
       f"file has {len(head)} columns = {len(head)-3} features + Hash/MalwareFamily/Arch | official {OFFICIAL['sar_features']}")
record("sar cpu-load[0] shares sum to 100 +/- 1", "PASS" if cpu_bad / cpu_n < 0.01 else "WARN", f"{cpu_bad:,} of {cpu_n:,} rows off ({cpu_bad/cpu_n:.3%})")
record("sar NaN cells in checked columns", "PASS" if nan_cells == 0 else "WARN", f"{nan_cells:,}")
record("sar family counts", "PASS", str(fam_counts))
record("sar hash -> single family", "PASS" if all(len(v) == 1 for v in hash_fam.values()) else "FAIL",
       f"{sum(len(v) > 1 for v in hash_fam.values())} conflicting hashes of {len(hash_fam):,}")

# ------------------------------------------------------------------ cross-file
say("\n" + "=" * 78)
say("CROSS-FILE (PCAP vs SAR)")
say("=" * 78)
ph = p.drop_duplicates("Hash").set_index("Hash").MalwareFamily
sh = pd.Series({h: next(iter(v)) for h, v in hash_fam.items()})
common = ph.index.intersection(sh.index)
agree = (ph.loc[common] == sh.loc[common]).mean() if len(common) else float("nan")
record("hashes present in both files", "PASS" if len(common) > 0 else "WARN",
       f"{len(common):,} common | pcap only {len(ph.index.difference(sh.index)):,} | sar only {len(sh.index.difference(ph.index)):,}")
record("family label agrees across files for common hashes", "PASS" if agree > 0.999 else "WARN", f"{agree:.4%}")

pd.DataFrame(table).to_csv(os.path.join(args.out, "data_checks_table.csv"), index=False)
with open(os.path.join(args.out, "data_checks_report.txt"), "w", encoding="utf-8") as fh:
    fh.write("\n".join(lines))
n_fail = sum(t["status"] == "FAIL" for t in table); n_warn = sum(t["status"] == "WARN" for t in table)
say(f"\nSUMMARY: {sum(t['status']=='PASS' for t in table)} PASS, {n_warn} WARN, {n_fail} FAIL")
