#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
High-quality 60-iteration comparison figure
All data loaded from real CSVs in contraData/60/
Left : Real S_t trajectories
Right: Cumulative completed tasks
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
from scipy.ndimage import gaussian_filter1d

matplotlib.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'DejaVu Sans', 'Helvetica'],
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
    'axes.linewidth': 1.0,
    'xtick.major.width': 0.8,
    'ytick.major.width': 0.8,
    'axes.labelsize': 10,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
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

CONTRA = "/home/newtempadmin/Voyager/contraData/60"
os.makedirs("figures", exist_ok=True)

def load_csv(method):
    fname = {
        "PEI": "pei_60.csv",
        "Plan-and-Act": "plan_and_act_60.csv",
        "Odyssey": "odyssey_60.csv",
        "Voyager": "voyager_60.csv",
        "Reflexion": "reflexion_60.csv",
        "ReAct": "react_60.csv",
    }[method]
    path = os.path.join(CONTRA, fname)
    df = pd.read_csv(path)
    return df

def smooth(y, sigma=1.8):
    if len(y) < 5:
        return y
    return gaussian_filter1d(y, sigma=sigma)

# ====================== Load all data ======================
data = {}
for m in METHODS:
    df = load_csv(m)
    st = df["S_t"].values.astype(float)
    success = df["success"].values.astype(int)
    # cumulative completed tasks
    cum_completed = np.cumsum(success)
    data[m] = {
        "st": st,
        "cum": cum_completed,
        "iter": np.arange(1, len(st)+1)
    }

# ====================== Plot ======================
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
fig.subplots_adjust(wspace=0.28, left=0.08, right=0.98, top=0.88, bottom=0.14)

# ---------- Left: S_t trajectories ----------
ax = axes[0]
for m in METHODS:
    y = smooth(data[m]["st"], sigma=1.6)
    x = data[m]["iter"]
    if m == "PEI":
        ax.plot(x, y, color=COLORS[m], lw=2.6, label=LABELS[m], zorder=10)
        ax.fill_between(x, y-0.018, y+0.018, color=COLORS[m], alpha=0.18, zorder=9)
    else:
        ax.plot(x, y, color=COLORS[m], lw=1.4, alpha=0.85, label=LABELS[m])

ax.axhline(0.55, color="#999999", ls="--", lw=1.0, alpha=0.7)
ax.text(58, 0.565, "Baseline level", fontsize=8, color="#555555", ha="right")

ax.set_xlim(1, 60)
ax.set_ylim(0.40, 1.02)
ax.set_xlabel("Iteration")
ax.set_ylabel(r"System Stability $S_t$")
ax.set_title("a   Stability Trajectories (60 iterations)", loc="left", fontsize=11, fontweight="bold")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.grid(True, alpha=0.22, ls="--")

# ---------- Right: Cumulative completed tasks ----------
ax = axes[1]
for m in METHODS:
    y = data[m]["cum"]
    x = data[m]["iter"]
    if m == "PEI":
        ax.plot(x, y, color=COLORS[m], lw=2.6, label=LABELS[m], zorder=10)
    else:
        ax.plot(x, y, color=COLORS[m], lw=1.5, alpha=0.85, label=LABELS[m])

ax.set_xlim(1, 60)
ax.set_ylim(0, 65)
ax.set_xlabel("Iteration")
ax.set_ylabel("Cumulative Completed Tasks")
ax.set_title("b   Cumulative Task Completion", loc="left", fontsize=11, fontweight="bold")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.grid(True, alpha=0.22, ls="--")

# Unified legend
handles, labels = axes[0].get_legend_handles_labels()
# put PEI first
if "PEI (Ours)" in labels:
    idx = labels.index("PEI (Ours)")
    order = [idx] + [i for i in range(len(labels)) if i != idx]
    handles = [handles[i] for i in order]
    labels  = [labels[i] for i in order]

fig.legend(handles, labels, loc="upper center", ncol=6,
           bbox_to_anchor=(0.5, 0.98), frameon=False, fontsize=9)

plt.savefig("figures/Fig_main_comparison_final.pdf", dpi=300, bbox_inches="tight")
plt.savefig("figures/Fig_main_comparison_final.png", dpi=300, bbox_inches="tight")
print("✓ Saved: figures/Fig_main_comparison_final.pdf / .png")
plt.close()