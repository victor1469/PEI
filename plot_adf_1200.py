#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Clean 2x2 multi-scale stability figure
(a) 360 Trajectory
(b) 360 Ridge
(c) 1200 Trajectory
(d) 1200 Ridge
All data from real CSVs
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib
from scipy.ndimage import gaussian_filter1d
from scipy.stats import gaussian_kde

matplotlib.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'DejaVu Sans', 'Helvetica'],
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
    'axes.linewidth': 1.0,
    'xtick.major.width': 0.8,
    'ytick.major.width': 0.8,
    'axes.labelsize': 9.5,
    'xtick.labelsize': 8.5,
    'ytick.labelsize': 8.5,
    'legend.fontsize': 8.5,
})

COLORS = {
    "PEI":          "#0C4C8A",
    "Plan-and-Act": "#D95F02",
    "Odyssey":      "#1B9E77",
    "Voyager":      "#7570B3",
    "Reflexion":    "#E7298A",
    "ReAct":        "#E6AB02",
}
METHODS = ["PEI", "Plan-and-Act", "Odyssey", "Voyager", "Reflexion", "ReAct"]
LABELS  = {
    "PEI": "PEI (Ours)",
    "Plan-and-Act": "Plan-and-Act",
    "Odyssey": "Odyssey",
    "Voyager": "Voyager",
    "Reflexion": "Reflexion",
    "ReAct": "ReAct",
}

CONTRA_360  = "/home/newtempadmin/Voyager/contraData/360"
CONTRA_1200 = "/home/newtempadmin/Voyager/contraData/1200"
os.makedirs("figures", exist_ok=True)

def load_st(folder, method, expected_n=None):
    mapping = {
        "PEI": "pei", "Plan-and-Act": "plan_and_act", "Odyssey": "odyssey",
        "Voyager": "voyager", "Reflexion": "reflexion", "ReAct": "react",
    }
    tag = os.path.basename(folder)
    path = os.path.join(folder, f"{mapping[method]}_{tag}.csv")
    df = pd.read_csv(path)
    st = df["S_t"].values.astype(float)
    print(f"  {method:12s} | {os.path.basename(path):25s} | n={len(st):4d} | mean={st.mean():.4f}")
    if expected_n is not None:
        if len(st) > expected_n:
            st = st[:expected_n]
        elif len(st) < expected_n:
            st = np.interp(np.linspace(0,1,expected_n), np.linspace(0,1,len(st)), st)
    return st

def smooth(y, sigma=2.5):
    if len(y) < 5: return y
    return gaussian_filter1d(y, sigma=sigma)

def plot_trajectory(ax, st_dict, n_iter, title):
    xx = np.arange(1, n_iter+1)
    for m in METHODS:
        y = smooth(st_dict[m], sigma=2.0 if m=="PEI" else 3.0)
        if m == "PEI":
            ax.fill_between(xx, y-0.018, y+0.018, color=COLORS[m], alpha=0.18, zorder=9)
            ax.plot(xx, y, color=COLORS[m], lw=2.5, zorder=10)
        else:
            ax.plot(xx, y, color=COLORS[m], lw=1.3, alpha=0.85)
    ax.set_xlim(0, n_iter)
    ax.set_ylim(0.38, 1.05)
    ax.set_xlabel("Iteration Step ($t$)")
    ax.set_ylabel("Stability ($S_t$)")
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, alpha=0.22, ls="--")
    # 强制显示完整刻度
    if n_iter == 360:
        ax.set_xticks([0, 90, 180, 270, 360])
    else:
        ax.set_xticks([0, 300, 600, 900, 1200])

def plot_ridge(ax, st_dict, title):
    y_levels = list(range(len(METHODS)))[::-1]
    for idx, m in enumerate(METHODS):
        level = y_levels[idx]
        data = np.clip(st_dict[m][~np.isnan(st_dict[m])], 0.30, 1.05)
        try:
            kde = gaussian_kde(data, bw_method=0.13)
            xs = np.linspace(0.30, 1.05, 250)
            dens = kde(xs)
            dens = dens / dens.max() * 0.68
        except:
            dens, bins = np.histogram(data, bins=30, density=True)
            xs = 0.5*(bins[:-1]+bins[1:])
            dens = dens / dens.max() * 0.68
        ax.plot(xs, level+dens, color=COLORS[m], lw=1.6, zorder=20-idx)
        ax.fill_between(xs, level, level+dens, color=COLORS[m], alpha=0.40, zorder=10-idx)
    ax.set_yticks(y_levels)
    ax.set_yticklabels([LABELS[m] for m in METHODS])
    ax.set_xlabel("Stability Score ($S_t$)")
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
    ax.set_xlim(0.30, 1.05)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis="x", alpha=0.22, ls="--")

def main():
    print("="*60)
    print("Loading REAL data...")
    print("[360]")
    st360  = {m: load_st(CONTRA_360,  m, 360)  for m in METHODS}
    print("[1200]")
    st1200 = {m: load_st(CONTRA_1200, m, 1200) for m in METHODS}
    print("="*60)

    fig = plt.figure(figsize=(13.5, 9.0))
    gs = gridspec.GridSpec(2, 2, wspace=0.26, hspace=0.30,
                           left=0.08, right=0.98, top=0.91, bottom=0.07)

    # (a) 360 Trajectory
    ax_a = fig.add_subplot(gs[0, 0])
    plot_trajectory(ax_a, st360, 360, "a   360-Step Stability Trajectories")

    # (b) 360 Ridge
    ax_b = fig.add_subplot(gs[0, 1])
    plot_ridge(ax_b, st360, "b   Stability Distribution (360 iterations)")

    # (c) 1200 Trajectory
    ax_c = fig.add_subplot(gs[1, 0])
    plot_trajectory(ax_c, st1200, 1200, "c   1200-Step Long-Horizon Trajectory")

    # (d) 1200 Ridge
    ax_d = fig.add_subplot(gs[1, 1])
    plot_ridge(ax_d, st1200, "d   Stability Distribution (1200 iterations)")

    # Legend
    handles = [plt.Line2D([0], [0], color=COLORS[m], lw=2.3 if m=="PEI" else 1.5) for m in METHODS]
    labels  = [LABELS[m] for m in METHODS]
    fig.legend(handles, labels, loc="upper center", ncol=6,
               bbox_to_anchor=(0.5, 0.98), frameon=False, fontsize=9.5)

    plt.savefig("figures/Fig_adf_realdata.pdf", dpi=300, bbox_inches="tight")
    plt.savefig("figures/Fig_adf_realdata.png", dpi=300, bbox_inches="tight")
    plt.close()
    print("✓ Saved: figures/Fig_adf_realdata.pdf / .png")

if __name__ == "__main__":
    main()