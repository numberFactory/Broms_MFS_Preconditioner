"""
Visualize cProfile results for the MFS sphere-cluster solver, comparing any number of
solver variants (direct, precon, LSQR, LSMR, ...) and averaging across repeated trials.

Expected file names (in PROF_DIR):
    <N>_sphere_<method>_trial_no_<T>.prof     e.g. 5_sphere_LSMR_trial_no_3.prof
<method> can be any single word (direct, precon, LSQR, LSMR, ...); new methods are picked up
automatically. Files without a trial suffix are treated as a single trial.

For each (N, method) scenario every trial is loaded, and the plots show the mean across
trials, with error bars (min-max by default, or +/- 1 std with --err std).

Produces (saved to OUT_DIR and optionally shown):
  1. runtime_scaling.png          - mean total runtime vs. number of spheres (log-y) + speedup
                                    relative to the baseline method (default: direct)
  2. time_breakdown.png           - mean exclusive time by category, per N, one panel per method
  3. time_breakdown_percent.png   - same, as % of total
  4. top_functions.png            - top-K functions by mean exclusive time for the largest N
  5. summary.csv                  - per-scenario mean / std / min / max
  6. trials.csv                   - every individual trial (handy for spotting outliers)

Usage:
    python visualize_profiles.py path/to/profs
    python visualize_profiles.py path/to/profs --show
    python visualize_profiles.py path/to/profs --err std
    python visualize_profiles.py path/to/profs --baseline LSQR
    python visualize_profiles.py path/to/profs --drop-first-trial   # discard warm-up/JIT run
"""

import argparse
import math
import re
import pstats
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

PROF_DIR = Path(".")
OUT_DIR = Path("profile_plots")
TOP_K = 8

FILE_PAT = re.compile(r"(\d+)_sphere_([A-Za-z0-9]+)(?:_trial_no_(\d+))?\.prof$")

# Display order / colors for known methods; unknown methods are appended after these
# (alphabetically) and get colors from the default cycle.
METHOD_ORDER = ["direct", "LSQR", "LSMR", "precon"]
_KNOWN_COLORS = {"direct": "tab:red", "LSQR": "tab:orange",
                 "LSMR": "tab:green", "precon": "tab:blue"}

# ---------------------------------------------------------------------------
# Categorise functions. Each rule is (label, predicate(filename, funcname)).
# First match wins. Categories use *tottime* (exclusive time), so they sum to
# the total runtime with no double counting.
# ---------------------------------------------------------------------------
CATEGORIES = [
    ("SVD (numpy.linalg)",
     lambda f, fn: "linalg" in f and fn == "svd"),
    ("Iterative solver + matvecs",          # gmres / lsqr / lsmr and their LinearOperator calls
     lambda f, fn: "scipy" in f and ("sparse" in f or "linalg" in f)),
    ("buildLinearSystem (own)",
     lambda f, fn: fn == "buildLinearSystem"),
    ("Geometry / sphere setup",
     lambda f, fn: "sphereCluster" in f or "icosphere" in f
                   or fn in ("loadtxt", "_read", "open", "geometryReader")),
    ("Solver driver (own)",
     lambda f, fn: fn in ("directSolver", "preconSolver", "mfsSolver", "solveForWeights")),
]
OTHER = "Other"
CAT_ORDER = [c[0] for c in CATEGORIES] + [OTHER]
CAT_COLORS = dict(zip(CAT_ORDER, plt.cm.Set2(np.linspace(0, 1, len(CAT_ORDER)))))


def categorize(filename, funcname):
    for label, pred in CATEGORIES:
        if pred(filename, funcname):
            return label
    return OTHER


def order_methods(methods):
    methods = set(methods)
    known = [m for m in METHOD_ORDER if m in methods]
    extra = sorted(methods - set(known))
    return known + extra


def method_colors(methods):
    cycle = plt.cm.tab10.colors
    colors, i = {}, 0
    for m in methods:
        if m in _KNOWN_COLORS:
            colors[m] = _KNOWN_COLORS[m]
        else:
            colors[m] = cycle[(4 + i) % len(cycle)]
            i += 1
    return colors


def short_name(key):
    """(filename, lineno, funcname) -> 'file.py:func'"""
    f, _, fn = key
    f = re.split(r"[\\/]", f)[-1]
    return f"{f}:{fn}" if f != "~" else fn


def load_profile(path):
    st = pstats.Stats(str(path))
    rows = []
    for key, (cc, nc, tt, ct, _callers) in st.stats.items():
        rows.append(dict(filename=key[0], line=key[1], func=key[2],
                         ncalls=nc, tottime=tt, cumtime=ct,
                         name=short_name(key),
                         category=categorize(key[0], key[2])))
    return st.total_tt, pd.DataFrame(rows)


def find_profiles(prof_dir, drop_first=False):
    """Return {(n, method): [(trial, path), ...]} sorted by trial number."""
    found = {}
    for p in sorted(Path(prof_dir).glob("*.prof")):
        m = FILE_PAT.match(p.name)
        if not m:
            continue
        n, method = int(m.group(1)), m.group(2)
        trial = int(m.group(3)) if m.group(3) is not None else 0
        found.setdefault((n, method), []).append((trial, p))
    if not found:
        raise SystemExit(f"No <N>_sphere_<method>[_trial_no_<T>].prof files in {prof_dir}")
    for k in found:
        found[k].sort()
        if drop_first and len(found[k]) > 1:
            found[k] = found[k][1:]
    return found


def build_tables(found):
    """
    Returns
      profiles : {(n, method): DataFrame of per-function mean tottime / ncalls across trials}
      trials   : one row per individual trial
      summary  : one row per scenario with mean/std/min/max of the total and mean of each category
    """
    profiles, trial_rows = {}, []
    for (n, method), items in found.items():
        dfs = []
        for trial, path in items:
            total, df = load_profile(path)
            cat = df.groupby("category")["tottime"].sum().reindex(CAT_ORDER, fill_value=0.0)
            mv = df[df["func"] == "_shared_matvec"]["ncalls"]
            trial_rows.append(dict(n=n, method=method, trial=trial, total=total,
                                   matvecs=int(mv.iloc[0]) if len(mv) else np.nan,
                                   **cat.to_dict()))
            dfs.append(df.assign(trial=trial))

        # per-function mean exclusive time (a function missing from a trial counts as 0)
        allf = pd.concat(dfs)
        k = len(items)
        g = allf.groupby(["name", "category"], as_index=False).agg(
            tottime=("tottime", "sum"), ncalls=("ncalls", "sum"))
        g["tottime"] /= k
        g["ncalls"] /= k
        profiles[(n, method)] = g

    trials = pd.DataFrame(trial_rows)

    grp = trials.groupby(["method", "n"])
    summary = pd.DataFrame({
        "total": grp["total"].mean(),
        "total_std": grp["total"].std(ddof=1).fillna(0.0),
        "total_min": grp["total"].min(),
        "total_max": grp["total"].max(),
        "matvecs": grp["matvecs"].mean(),
        "n_trials": grp.size(),
    })
    for c in CAT_ORDER:
        summary[c] = grp[c].mean()
    summary = summary.reset_index()

    # consistent method ordering in every table
    order = {m: i for i, m in enumerate(order_methods(trials.method.unique()))}
    for df in (trials, summary):
        df["_o"] = df.method.map(order)
    trials = trials.sort_values(["_o", "n", "trial"]).drop(columns="_o")
    summary = summary.sort_values(["_o", "n"]).drop(columns="_o").reset_index(drop=True)
    return profiles, trials, summary


def err_bars(s, kind):
    """Return asymmetric yerr (2 x len) for the totals of one method's summary rows."""
    mean = s["total"].values
    if kind == "std":
        sd = s["total_std"].values
        return np.vstack([sd, sd])
    lo = mean - s["total_min"].values
    hi = s["total_max"].values - mean
    return np.clip(np.vstack([lo, hi]), 0, None)   # guard against float round-off


def panel_grid(n_panels, ncols=2, w=6.5, h=4.8):
    ncols = min(ncols, n_panels)
    nrows = math.ceil(n_panels / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(w * ncols, h * nrows), squeeze=False)
    flat = list(axes.ravel())
    for ax in flat[n_panels:]:
        ax.set_visible(False)
    return fig, flat[:n_panels]


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------
def plot_scaling(summary, trials, methods, colors, baseline, out, err_kind):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5))

    for method in methods:
        s = summary[summary.method == method].sort_values("n")
        c = colors[method]
        t = trials[trials.method == method]
        ax1.scatter(t.n, t.total, color=c, alpha=0.25, s=18, zorder=2)   # individual trials
        ax1.errorbar(s.n, s.total, yerr=err_bars(s, err_kind), fmt="o-", color=c, lw=2,
                     capsize=4, label=method, zorder=3)
    ax1.set_yscale("log")
    ax1.set_xlabel("Number of spheres")
    ax1.set_ylabel("Total runtime (s, log scale)")
    lbl = "min-max" if err_kind == "minmax" else "±1 std"
    ax1.set_title(f"Mean runtime vs. cluster size (bars: {lbl}; dots: trials)")
    ax1.grid(alpha=0.3, which="both")
    ax1.legend()
    ns_all = sorted(summary.n.unique())
    ax1.set_xticks(ns_all)

    # Speedup relative to baseline, grouped bars
    others = [m for m in methods if m != baseline]
    if baseline in methods and others:
        b = summary[summary.method == baseline].set_index("n")
        width = 0.8 / len(others)
        for j, m in enumerate(others):
            s = summary[summary.method == m].set_index("n")
            common = b.index.intersection(s.index).sort_values()
            if not len(common):
                continue
            sp = b.loc[common, "total"] / s.loc[common, "total"]
            rel = np.sqrt((b.loc[common, "total_std"] / b.loc[common, "total"]) ** 2 +
                          (s.loc[common, "total_std"] / s.loc[common, "total"]) ** 2)
            yerr = (sp * rel).values if err_kind == "std" else None
            xs = np.array([ns_all.index(n) for n in common]) - 0.4 + width * (j + 0.5)
            bars = ax2.bar(xs, sp.values, width=width * 0.95, color=colors[m],
                           alpha=0.85, label=m, yerr=yerr, capsize=3)
            for bar, v in zip(bars, sp.values):
                ax2.text(bar.get_x() + bar.get_width() / 2, v, f"{v:.1f}x",
                         ha="center", va="bottom", fontsize=8)
        ax2.axhline(1, color="k", lw=0.8, ls="--")
        ax2.set_xticks(range(len(ns_all)))
        ax2.set_xticklabels([str(n) for n in ns_all])
        ax2.set_ylabel(f"Speedup vs. {baseline} (mean time ratio)")
        ax2.set_title(f"Speedup relative to {baseline}")
        ax2.legend()
        ax2.grid(alpha=0.3, axis="y")
    else:
        ax2.text(0.5, 0.5, f"baseline '{baseline}' not found\nor no other methods",
                 ha="center", va="center", transform=ax2.transAxes)
        ax2.set_axis_off()
    ax2.set_xlabel("Number of spheres")

    fig.tight_layout()
    fig.savefig(out, dpi=200)
    return fig


def _stacked(ax, s, ns, percent):
    s = s.set_index("n").reindex(ns)
    data = s[CAT_ORDER].fillna(0)
    if percent:
        data = data.div(data.sum(axis=1), axis=0) * 100
    bottom = np.zeros(len(ns))
    for cat in CAT_ORDER:
        vals = data[cat].values
        if vals.sum() <= 0:
            continue
        ax.bar([str(n) for n in ns], vals, bottom=bottom, label=cat, color=CAT_COLORS[cat])
        bottom += vals


def plot_breakdown(summary, methods, out):
    ns = sorted(summary.n.unique())
    figs = []
    for percent, fname in ((False, out), (True, Path(out).with_name("time_breakdown_percent.png"))):
        fig, axes = panel_grid(len(methods))
        for ax, method in zip(axes, methods):
            s = summary[summary.method == method]
            _stacked(ax, s, ns, percent)
            ntr = int(s.n_trials.max())
            ax.set_title(f"{method}: mean {'share of runtime' if percent else 'exclusive time'}"
                         f" ({ntr} trial{'s' if ntr != 1 else ''})")
            ax.set_xlabel("Number of spheres")
            ax.set_ylabel("% of total" if percent else "Time (s)")
            if percent:
                ax.set_ylim(0, 100)
            ax.grid(alpha=0.3, axis="y")
            ax.legend(fontsize=7, loc="lower left" if percent else "best")
        fig.tight_layout()
        fig.savefig(fname, dpi=200)
        figs.append(fig)
    return figs


def plot_top_functions(profiles, n, methods, colors, out, k=TOP_K):
    present = [m for m in methods if (n, m) in profiles]
    fig, axes = panel_grid(len(present), h=4.6)
    for ax, method in zip(axes, present):
        df = profiles[(n, method)]
        top = df.sort_values("tottime", ascending=False).head(k).iloc[::-1]
        ax.barh(top["name"], top["tottime"], color=colors[method])
        ax.set_title(f"{method}, N={n}: top {k} by mean exclusive time")
        ax.set_xlabel("mean tottime (s)")
        ax.grid(alpha=0.3, axis="x")
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    return fig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prof_dir", nargs="?", default=str(PROF_DIR))
    ap.add_argument("--out", default=str(OUT_DIR))
    ap.add_argument("--show", action="store_true", help="open plot windows")
    ap.add_argument("--err", choices=["minmax", "std"], default="minmax",
                    help="error bars: min-max across trials (default) or +/-1 std")
    ap.add_argument("--baseline", default="direct",
                    help="method that speedups are measured against (default: direct)")
    ap.add_argument("--drop-first-trial", action="store_true",
                    help="discard the lowest-numbered trial of each scenario (warm-up / JIT)")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    found = find_profiles(args.prof_dir, drop_first=args.drop_first_trial)
    profiles, trials, summary = build_tables(found)
    methods = order_methods(summary.method.unique())
    colors = method_colors(methods)

    summary.to_csv(out / "summary.csv", index=False)
    trials.to_csv(out / "trials.csv", index=False)
    with pd.option_context("display.width", 220, "display.float_format", "{:.4f}".format):
        print(summary[["method", "n", "n_trials", "total", "total_std", "total_min",
                       "total_max", "matvecs"]].to_string(index=False))

    plot_scaling(summary, trials, methods, colors, args.baseline,
                 out / "runtime_scaling.png", args.err)
    plot_breakdown(summary, methods, out / "time_breakdown.png")
    plot_top_functions(profiles, max(summary.n), methods, colors, out / "top_functions.png")
    print(f"\nSaved figures + CSVs to {out.resolve()}")

    if args.show:
        plt.show()


if __name__ == "__main__":
    main()