"""
Compile per-seed and average results for one or more jobs into a DataFrame.

Usage:
    uv run python compile_results.py --jobs mainPerso-Moment
    uv run python compile_results.py --jobs ablvae ablmeanpool ablconcat
    uv run python compile_results.py --jobs mainPerso-Moment --seeds 42 123 456
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

LOG_BASE = Path("final_logs")
METRICS  = ["acc", "mf1", "wf1"]
SEEDS    = [42, 123, 456, 789, 1024]


def load_job(job: str, seeds: list[int]) -> dict[int, dict]:
    """Return {seed: {user: [acc, mf1, wf1]}} for available seeds."""
    job_dir = LOG_BASE / f"job_{job}"
    result = {}
    for seed in seeds:
        path = job_dir / f"perf_{job}_{seed}.json"
        if path.exists():
            with open(path) as f:
                result[seed] = json.load(f)
        else:
            print(f"  [warn] {path} not found, skipping seed {seed}")
    return result


def build_dataframe(job: str, seeds: list[int]) -> pd.DataFrame:
    data = load_job(job, seeds)
    if not data:
        raise FileNotFoundError(f"No perf files found for job '{job}'")

    found_seeds = sorted(data.keys())
    all_users   = sorted(set(u for s in data.values() for u in s))

    cols = pd.MultiIndex.from_tuples(
        [(str(s), m) for s in found_seeds for m in METRICS] +
        [("avg", m) for m in METRICS] +
        [("std", m) for m in METRICS],
        names=["seed", "metric"]
    )
    rows = all_users + ["mean"]
    df   = pd.DataFrame(index=rows, columns=cols, dtype=float)

    for seed in found_seeds:
        for user in all_users:
            vals = data[seed].get(user)
            if vals is not None:
                for i, m in enumerate(METRICS):
                    df.loc[user, (str(seed), m)] = vals[i] * 100

    # per-seed mean row
    for seed in found_seeds:
        for m in METRICS:
            df.loc["mean", (str(seed), m)] = df.loc[all_users, (str(seed), m)].mean()

    # avg / std across seeds (user-level then mean row)
    seed_strs = [str(s) for s in found_seeds]
    for m in METRICS:
        user_seed_vals = df.loc[all_users, [(s, m) for s in seed_strs]].values  # (U, S)
        df.loc[all_users, ("avg", m)] = np.nanmean(user_seed_vals, axis=1)
        df.loc[all_users, ("std", m)] = np.nanstd(user_seed_vals, axis=1)
        mean_vals = df.loc["mean", [(s, m) for s in seed_strs]].values.astype(float)
        df.loc["mean", ("avg", m)] = np.nanmean(mean_vals)
        df.loc["mean", ("std", m)] = np.nanstd(mean_vals)

    return df.round(2)


def print_summary(job: str, df: pd.DataFrame):
    print(f"\n{'='*60}")
    print(f"Job: {job}")
    print(f"{'='*60}")

    # compact summary: avg ± std per metric, mean row only
    row = df.loc["mean"]
    for m in METRICS:
        print(f"  {m.upper():6s}  {row[('avg', m)]:.2f} ± {row[('std', m)]:.2f}")

    print()
    # full table: users × (avg metrics + per-seed acc)
    display_cols = [("avg", m) for m in METRICS] + \
                   [(str(s), "acc") for s in sorted(
                       int(s) for s in df.columns.get_level_values(0).unique()
                       if s not in ("avg", "std")
                   )]
    print(df[display_cols].to_string())


LATEX_SUBCAPTIONS = {
    "baseline":         "Baseline",
    "mainPerso-Moment": "Personalised (Moment)",
    "mainPerso-Hubert": "Personalised (HuBERT)",
    "mainPerso-Chronos":"Personalised (Chronos)",
}

USER_ORDER = ["2","3","4","5","6","7","8","9","10","11","13","14","15","16","17"]


def fmt(mean, std):
    return f"${mean:.2f} \\pm {std:.2f}$"


def colored_fmt(mean, std, diff, threshold):
    """Green/red if |diff| > median_diff threshold."""
    cell = fmt(mean, std)
    if diff > threshold:
        return r"\cellcolor{green!20}" + cell
    elif diff < -threshold:
        return r"\cellcolor{red!20}" + cell
    return cell


def subtable(job: str, df: pd.DataFrame, baseline_df: pd.DataFrame = None) -> str:
    """Single subtable body. If baseline_df given, color cells outside ±median_diff."""
    subcap = LATEX_SUBCAPTIONS.get(job, job)
    label  = f"tab:{job.lower().replace('-','_')}"

    # compute per-metric thresholds and diffs vs baseline
    users      = [u for u in USER_ORDER if u in df.index]
    diffs, thresholds = {}, {}
    if baseline_df is not None:
        for m in ["acc", "mf1"]:
            d = {u: df.loc[u,('avg',m)] - baseline_df.loc[u,('avg',m)]
                 for u in users if u in baseline_df.index}
            diffs[m]      = d
            thresholds[m] = np.median(np.abs(list(d.values())))

    lines = [
        r"  \begin{subtable}[t]{0.48\textwidth}",
        r"    \centering",
        r"    \begin{tabular}{lcc}",
        r"      \toprule",
        r"      \textbf{User} & \textbf{Accuracy} & \textbf{Macro F1} \\",
        r"      \midrule",
    ]
    for user in users:
        if baseline_df is not None and user in diffs.get("acc", {}):
            acc = colored_fmt(df.loc[user,('avg','acc')], df.loc[user,('std','acc')],
                              diffs["acc"][user], thresholds["acc"])
            mf1 = colored_fmt(df.loc[user,('avg','mf1')], df.loc[user,('std','mf1')],
                              diffs["mf1"][user], thresholds["mf1"])
        else:
            acc = fmt(df.loc[user,('avg','acc')], df.loc[user,('std','acc')])
            mf1 = fmt(df.loc[user,('avg','mf1')], df.loc[user,('std','mf1')])
        lines.append(f"      {user} & {acc} & {mf1} \\\\")
    lines.append(r"      \midrule")
    acc = fmt(df.loc['mean',('avg','acc')], df.loc['mean',('std','acc')])
    mf1 = fmt(df.loc['mean',('avg','mf1')], df.loc['mean',('std','mf1')])
    lines += [
        f"      \\textbf{{Mean}} & {acc} & {mf1} \\\\",
        r"      \bottomrule",
        r"    \end{tabular}",
        f"    \\caption{{{subcap}}}",
        f"    \\label{{{label}}}",
        r"  \end{subtable}",
    ]
    return "\n".join(lines)


def to_latex_figure(dfs: dict) -> str:
    jobs        = list(dfs.keys())
    baseline_df = dfs.get("baseline")
    lines  = [
        r"% Requires \usepackage{booktabs,subcaption,colortbl,xcolor}",
        r"\begin{figure}[h]",
        r"  \centering",
    ]
    for i, job in enumerate(jobs):
        bdf = baseline_df if job != "baseline" else None
        lines.append(subtable(job, dfs[job], baseline_df=bdf))
        if i % 2 == 1 and i < len(jobs) - 1:
            lines.append(r"  \\[1em]")
        elif i % 2 == 0 and i < len(jobs) - 1:
            lines.append(r"  \hfill")
    lines += [
        r"  \caption{Per-user accuracy and macro F1 (mean $\pm$ std across seeds).}",
        r"  \label{fig:perf_tables}",
        r"\end{figure}",
    ]
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--jobs",  nargs="+", required=True, help="Job name(s) (no 'job_' prefix)")
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    p.add_argument("--csv",   default=None, help="Save full DataFrame to CSV")
    p.add_argument("--latex", default=None, help="Save LaTeX tables to .tex file")
    args = p.parse_args()

    dfs = {}
    for job in args.jobs:
        df = build_dataframe(job, args.seeds)
        dfs[job] = df
        print_summary(job, df)

    if args.csv:
        combined = pd.concat(dfs, axis=0, names=["job", "user"])
        combined.to_csv(args.csv)
        print(f"\nSaved → {args.csv}")

    if args.latex:
        out = to_latex_figure(dfs)
        with open(args.latex, "w") as f:
            f.write(out + "\n")
        print(f"Saved → {args.latex}")
        print("\n" + out)


if __name__ == "__main__":
    main()
