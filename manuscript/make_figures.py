#!/usr/bin/env python3
"""Generate publication figures for the VEIN manuscript from the real results."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import networkx as nx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))   # the vein package lives at the repo root
RES = ROOT / "results"
FIG = Path(__file__).resolve().parent / "figures"
FIG.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.family": "serif", "font.size": 10, "axes.titlesize": 11,
    "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 200,
})
BLUE, RED, GREY, GREEN = "#2b5d8a", "#b3402f", "#888888", "#3a7d44"


def load(name):
    return json.loads((RES / name).read_text())


def load_optional(name):
    """Parsed results file, or None if it has not been produced yet."""
    p = RES / name
    return json.loads(p.read_text()) if p.exists() else None


# --- Fig 1: USDe on-chain transfer volume around the cascade (real on-chain data) --
def fig_usde():
    # Prefer the BigQuery rebuild (results/data_build.json, written by run_build_data.py).
    # Without it, fall back to the Dune daily volumes the paper was first built from.
    build = RES / "data_build.json"
    if build.exists() and "usde_daily" in json.loads(build.read_text()):
        rows = json.loads(build.read_text())["usde_daily"]
        days = [f"Oct {int(r['day'][-2:])}" for r in rows]
        vol = [r["usde_bn"] for r in rows]
        source = "BigQuery crypto_ethereum"
    else:
        days = ["Oct 8", "Oct 9", "Oct 10", "Oct 11", "Oct 12", "Oct 13"]
        vol = [1.405, 0.745, 3.090, 8.828, 1.328, 0.688]   # $B, erc20 USDe transfers (Dune, v1)
        source = "Dune, decoded ERC-20"
    fig, ax = plt.subplots(figsize=(3.4, 3.0))
    bars = ax.bar(days, vol, color=[GREY, GREY, RED, RED, GREY, GREY][:len(vol)])
    ax.set_ylabel("USDe transfer volume (USD bn)", fontsize=8)
    ax.set_title("USDe transfers, October 2025", fontsize=9)
    ax.tick_params(labelsize=7)
    for b, v in zip(bars, vol):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.15, f"{v:.2f}", ha="center", fontsize=7)
    ax.set_ylim(0, 9.8)
    fig.tight_layout(); fig.savefig(FIG / "fig_usde_spike.pdf"); plt.close(fig)






# --- Fig 7: counterfactual attribution shares (hourly) -------------------------
def fig_attribution():
    """Top 8 channels by share with 95% block-bootstrap intervals (main specification)."""
    unc = load("uncertainty.json")
    fig, ax = plt.subplots(figsize=(5.0, 3.0))
    ch = sorted(unc["attribution"]["channels"], key=lambda c: -c["share"])[:8][::-1]
    names = [f"{c['i']}$\\to${c['j']}" for c in ch]
    vals = np.array([c["share"] * 100 for c in ch])
    lo = np.array([c["share_ci95"][0] * 100 for c in ch])
    hi = np.array([c["share_ci95"][1] * 100 for c in ch])
    ax.barh(names, vals, color=RED)
    ax.errorbar(vals, range(len(names)), xerr=[vals - lo, hi - vals], fmt="none", ecolor="black",
                capsize=2, lw=0.8)
    ax.set_xlabel("share of the target's realised loss (%)")
    ax.set_title("Full-abduction channel shares, October 2025, 95% CI", fontsize=9)
    ax.tick_params(labelsize=7)
    fig.tight_layout(); fig.savefig(FIG / "fig_attribution.pdf"); plt.close(fig)


# --- Fig 10: ranking uncertainty, point rank and 95% bootstrap rank interval ---
def fig_rank_ci():
    unc = load_optional("uncertainty.json")
    if not unc:
        print("fig_rank_ci skipped: uncertainty.json not produced yet")
        return
    by = unc["ranking"]["by_entity"]
    ents = sorted(by, key=lambda e: by[e]["rank_point"])
    y = np.arange(len(ents))[::-1]
    fig, ax = plt.subplots(figsize=(5.4, 0.28 * len(ents) + 1.4))
    for yi, e in zip(y, ents):
        lo, hi = by[e]["rank_ci95"]
        ax.plot([lo, hi], [yi, yi], color=GREY, lw=2.5, solid_capstyle="butt", zorder=2)
    ax.scatter([by[e]["rank_point"] for e in ents], y, marker="D", color=BLUE, zorder=3,
               label="point rank")
    ax.scatter([by[e]["rank_median"] for e in ents], y, marker="o", s=14, color=RED, zorder=4,
               label="bootstrap median")
    ax.set_yticks(y); ax.set_yticklabels(ents, fontsize=8)
    ax.set_xlim(0.5, len(ents) + 0.5)
    ax.set_xlabel("rank of exported risk (1 = largest)")
    ax.set_title("Ranking uncertainty: 95% bootstrap rank intervals")
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    fig.tight_layout(); fig.savefig(FIG / "fig_rank_ci.pdf"); plt.close(fig)


# --- Fig 11: pairwise order probabilities among the top-6 point-ranked entities ---
def fig_pairwise_top6():
    unc = load_optional("uncertainty.json")
    if not unc:
        print("fig_pairwise_top6 skipped: uncertainty.json not produced yet")
        return
    pw = unc["ranking"]["pairwise_top6"]
    ents = pw["entities"]
    M = np.ma.masked_invalid(np.array([[np.nan if v is None else v for v in row]
                                       for row in pw["p_row_above_col"]], dtype=float))
    fig, ax = plt.subplots(figsize=(4.8, 4.1))
    im = ax.imshow(M, vmin=0, vmax=1, cmap="Blues")
    for i in range(len(ents)):
        for j in range(len(ents)):
            if i != j:
                ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if M[i, j] > 0.6 else "black")
    ax.set_xticks(range(len(ents))); ax.set_xticklabels(ents, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(ents))); ax.set_yticklabels(ents, fontsize=8)
    ax.set_xlabel("entity j"); ax.set_ylabel("entity i")
    ax.set_title("P(exported risk of row $i$ > column $j$)")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout(); fig.savefig(FIG / "fig_pairwise_top6.pdf"); plt.close(fig)




# --- Fig 9: hourly entity stress with prices (flow + peg + discount + redemption) ---
def fig_stress():
    """Hourly stress panel rebuilt from the same context as run_best.py, with the prices and the
    stETH series, so the Ethena curve includes its USDe peg component (flow-only recomputes
    do not). The event window is checked against hourly_scm_export.json event_stress."""
    import pandas as pd
    from vein import pipeline as pl
    ctx = pl.build_hourly_context(k=12, graph_window="fit", topk_window="fit", own_lag=True)
    S = ctx.stress.sort_index()
    exp = load("hourly_scm_export.json")
    ev = pd.DataFrame.from_dict(exp["event_stress"], orient="index")
    ev.index = pd.to_datetime(ev.index)
    diff = float(np.max(np.abs(S.loc[ev.index, ev.columns].values - ev.values)))
    assert diff < 1e-9, f"stress differs from hourly_scm_export.json event_stress by {diff}"
    win = S[(S.index >= pd.Timestamp("2025-10-08")) & (S.index <= pd.Timestamp("2025-10-13 23:00"))]
    show = [e for e in ["Binance", "Bybit", "Ethena", "retail"] if e in win.columns]
    fig, ax = plt.subplots(figsize=(4.4, 3.2))
    for e, c in zip(show, [BLUE, RED, GREEN, GREY]):
        ax.plot(win.index, win[e], label=e, color=c, lw=1.3)
    ax.axvspan(pd.Timestamp("2025-10-10"), pd.Timestamp("2025-10-11 23:00"),
               color="orange", alpha=0.12, label="event window")
    ax.set_ylabel("stress $S_{i,t}$ (z-score)")
    ax.set_title("Hourly entity stress, October 2025", fontsize=9)
    ax.tick_params(labelsize=7)
    ax.legend(frameon=False, ncol=3, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.30))
    fig.autofmt_xdate()
    fig.tight_layout(); fig.savefig(FIG / "fig_stress.pdf"); plt.close(fig)




if __name__ == "__main__":
    fig_usde(); fig_attribution(); fig_stress(); fig_rank_ci(); fig_pairwise_top6()
    print("figures written to", FIG)
    for p in sorted(FIG.glob("*.pdf")):
        print(" ", p.name)
