"""Draw the RESULTS.md figures from the stored benchmark results.

Reads only the CSV files in benchmarks/qmof_fidelity/results/ (predictions
already made by the benchmark run). Nothing is refitted or re-estimated here.

    python figures/make_figures.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "benchmarks" / "qmof_fidelity" / "results"
OUT = Path(__file__).resolve().parent

SCILINK = "#257de0"   # categorical slot 1
OTHER = "#f47230"     # categorical slot 2 (baseline / previous version)
NEUTRAL = "#9a9a9a"   # raw PBE, references
INK = "#191919"
INK_2 = "#666666"
GRID = "#e6e6e6"

NONMETALS = {"H", "He", "B", "C", "N", "O", "F", "Ne", "Si", "P", "S", "Cl",
             "Ar", "As", "Se", "Br", "Kr", "Te", "I", "Xe"}

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": INK_2, "axes.labelcolor": INK,
    "xtick.color": INK_2, "ytick.color": INK_2, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "legend.frameon": False, "savefig.dpi": 200,
})


def _supported(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["scilink_status"] == "supported"].copy()


def _mae(a, b) -> float:
    return float(np.mean(np.abs(np.asarray(a) - np.asarray(b))))


def _r2(pred, ref) -> float:
    pred, ref = np.asarray(pred), np.asarray(ref)
    return float(1 - np.sum((ref - pred) ** 2) / np.sum((ref - ref.mean()) ** 2))


def fig1_parity() -> None:
    df = pd.read_csv(RESULTS / "predictions_grouped.csv")
    sup = _supported(df)
    lim = (0, float(np.ceil(max(df.hse06_gap_ev.max(), sup.scilink_estimate_ev.max()))))
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.4), sharex=True, sharey=True)
    panels = [
        (axes[0], df.pbe_gap_ev, df.hse06_gap_ev, NEUTRAL, "PBE band gap used as is",
         len(df)),
        (axes[1], sup.scilink_estimate_ev, sup.hse06_gap_ev, SCILINK, "SciLink estimate",
         len(sup)),
    ]
    for ax, x, y, color, title, n in panels:
        ax.plot(lim, lim, color=INK_2, linewidth=1, linestyle="--", zorder=1)
        ax.scatter(x, y, s=9, color=color, alpha=0.45, linewidths=0, zorder=2)
        ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect("equal")
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_xlabel("Predicted band gap (eV)")
        ax.text(0.04, 0.96, f"n = {n:,}\nMAE = {_mae(x, y):.2f} eV\nR² = {_r2(x, y):.2f}",
                transform=ax.transAxes, va="top", fontsize=9.5)
    axes[0].set_ylabel("Reference HSE06 band gap (eV)")
    fig.suptitle("Held-out MOFs whose formula never appeared in training (grouped split)",
                 x=0.01, ha="left", fontsize=11.5)
    fig.tight_layout()
    fig.savefig(OUT / "fig1_parity.png")
    plt.close(fig)


SPLITS = [
    ("random", "Random rows"),
    ("grouped", "Unseen formulas"),
    ("leave_Yb_out", "No Yb in training"),
    ("leave_lanthanides_out", "No lanthanides\nin training"),
    ("leave_Zr_out", "No Zr in training"),
    ("open_shell_TM_out", "No magnetic TM\nMOFs in training"),
]


def fig2_holdouts() -> None:
    s = pd.read_csv(RESULTS / "summary.csv").set_index("split")
    labels = [lab for _, lab in SPLITS]
    lin = [s.loc[k, "linear_MAE"] for k, _ in SPLITS]
    sci = [s.loc[k, "SciLink_all_MAE"] for k, _ in SPLITS]
    x = np.arange(len(SPLITS)); w = 0.36
    fig, ax = plt.subplots(figsize=(9.2, 4.2))
    b1 = ax.bar(x - w / 2 - 0.01, lin, w, color=OTHER, label="Linear PBE→HSE06 fit")
    b2 = ax.bar(x + w / 2 + 0.01, sci, w, color=SCILINK, label="SciLink")
    for bars in (b1, b2):
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.015,
                    f"{bar.get_height():.2f}", ha="center", va="bottom", fontsize=8.5,
                    color=INK)
    i = [k for k, _ in SPLITS].index("open_shell_TM_out")
    ax.annotate("SciLink refuses all of these;\nbar = error if forced to answer",
                xy=(x[i] + w / 2 + 0.01, sci[i] + 0.06), xytext=(x[i] - 2.15, 0.80),
                fontsize=8.5, color=INK_2,
                arrowprops=dict(arrowstyle="-", color=INK_2, linewidth=0.8))
    ax.set_xticks(x, labels)
    ax.set_ylabel("Mean absolute error (eV)")
    ax.set_ylim(0, max(lin) * 1.15)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", ncols=2)
    ax.set_title("Error on held-out MOFs, every MOF in each test set (lower is better)",
                 loc="left", fontsize=11.5)
    fig.tight_layout()
    fig.savefig(OUT / "fig2_holdouts.png")
    plt.close(fig)


def _per_metal(path: Path) -> pd.DataFrame:
    d = _supported(pd.read_csv(path))
    d["half"] = (d.interval90_high - d.interval90_low) / 2
    d["inside"] = d.in_interval.astype(str).str.lower().eq("true")
    rows = []
    for el in sorted({e for s in d.elements for e in s.split()} - NONMETALS):
        m = d[d.elements.str.split().apply(lambda xs: el in xs)]
        rows.append((el, len(m), m.inside.mean() * 100, m.half.median()))
    return pd.DataFrame(rows, columns=["metal", "n", "coverage", "half"]).set_index("metal")


def per_metal_table(min_rows: int = 30) -> pd.DataFrame:
    before = _per_metal(RESULTS / "predictions_grouped_spin_v1.csv")
    after = _per_metal(RESULTS / "predictions_grouped.csv")
    t = before.join(after, lsuffix="_before", rsuffix="_after")
    return t[t.n_after >= min_rows].sort_values("n_after", ascending=False)


def fig3_per_metal() -> None:
    t = per_metal_table()
    y = np.arange(len(t))[::-1]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.2, 5.6), sharey=True)
    for ax, col, xlabel in (
        (a1, "coverage", "True value inside the 90% error bar (%)"),
        (a2, "half", "Typical error bar, ± (eV, median)"),
    ):
        ax.hlines(y, t[f"{col}_before"], t[f"{col}_after"], color=GRID, linewidth=2.5, zorder=1)
        ax.scatter(t[f"{col}_before"], y, s=46, color=OTHER, zorder=2,
                   edgecolors="white", linewidths=1.5, label="Before (one bar for all metals)")
        ax.scatter(t[f"{col}_after"], y, s=46, color=SCILINK, zorder=3,
                   edgecolors="white", linewidths=1.5, label="After (per-metal bars)")
        ax.set_xlabel(xlabel)
        ax.grid(axis="y", visible=False)
    a1.axvline(90, color=INK_2, linestyle="--", linewidth=1, zorder=0)
    a1.text(90.6, y[0] + 0.55, "90% target", fontsize=8.5, color=INK_2)
    a1.set_xlim(40, 103)
    a1.set_yticks(y, [f"{m}  (n={int(n)})" for m, n in zip(t.index, t.n_after)])
    for m in ("Ni", "Co", "Cu"):
        if m in t.index:
            yi = y[list(t.index).index(m)]
            mid = (t.loc[m, "coverage_before"] + t.loc[m, "coverage_after"]) / 2
            a1.text(mid, yi + 0.32,
                    f"{t.loc[m, 'coverage_before']:.0f}% → {t.loc[m, 'coverage_after']:.0f}%",
                    fontsize=8.5, color=INK, ha="center", va="bottom")
    handles, labels = a1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.005, 0.945), ncols=2,
               fontsize=9)
    fig.suptitle("Per-metal error bars, metals with ≥30 test MOFs (unseen-formula split)",
                 x=0.01, ha="left", fontsize=11.5, y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(OUT / "fig3_per_metal.png")
    plt.close(fig)


def fig4_yb_blind() -> None:
    d = pd.read_csv(RESULTS / "predictions_leave_Yb_out.csv").sort_values("hse06_gap_ev")
    d = d.reset_index(drop=True)
    x = np.arange(len(d))
    sup = d[d.scilink_status == "supported"]
    ref = d[d.scilink_status != "supported"]
    fig, ax = plt.subplots(figsize=(9.2, 4.4))
    ax.scatter(x, d.pbe_gap_ev, s=22, color=NEUTRAL, marker="s", zorder=2,
               label="PBE band gap (input)")
    lo = sup.scilink_estimate_ev - sup.interval90_low
    hi = sup.interval90_high - sup.scilink_estimate_ev
    ax.errorbar(sup.index, sup.scilink_estimate_ev, yerr=[lo, hi], fmt="o", ms=6,
                color=SCILINK, ecolor=SCILINK, elinewidth=1.5, capsize=0, zorder=3,
                label="SciLink estimate ± 90% error bar")
    ax.scatter(x, d.hse06_gap_ev, s=34, facecolors="none", edgecolors=INK, linewidths=1.3,
               zorder=4, label="True HSE06 (hidden until after prediction)")
    for i in ref.index:
        ax.annotate("refused\n(out of domain)", xy=(i, d.loc[i, "hse06_gap_ev"]),
                    xytext=(i - 3.5, d.loc[i, "hse06_gap_ev"] + 1.0), fontsize=8.5,
                    color=INK_2, arrowprops=dict(arrowstyle="-", color=INK_2, linewidth=0.8))
    mae = _mae(sup.scilink_estimate_ev, sup.hse06_gap_ev)
    inside = sup.in_interval.astype(str).str.lower().eq("true").mean() * 100
    ax.text(0.01, 0.97, f"{len(sup)} of {len(d)} answered · MAE {mae:.2f} eV · "
            f"{inside:.0f}% inside the error bar · PBE alone off by "
            f"{_mae(d.pbe_gap_ev, d.hse06_gap_ev):.2f} eV",
            transform=ax.transAxes, va="top", fontsize=9.5)
    ax.set_xticks([])
    ax.set_xlabel("The 36 Yb-containing MOFs in QMOF, sorted by true HSE06 band gap")
    ax.set_ylabel("Band gap (eV)")
    ax.set_ylim(0, float(np.ceil(d[["hse06_gap_ev", "interval90_high"]].max().max())) + 0.8)
    ax.legend(loc="lower right", fontsize=9)
    ax.set_title("Yb blind test: trained with no Yb MOF at all, then predicted every Yb MOF",
                 loc="left", fontsize=11.5)
    fig.tight_layout()
    fig.savefig(OUT / "fig4_yb_blind_test.png")
    plt.close(fig)


if __name__ == "__main__":
    fig1_parity(); fig2_holdouts(); fig3_per_metal(); fig4_yb_blind()
    print(per_metal_table().round(3).to_string())
    print("wrote", sorted(p.name for p in OUT.glob("fig*.png")))
