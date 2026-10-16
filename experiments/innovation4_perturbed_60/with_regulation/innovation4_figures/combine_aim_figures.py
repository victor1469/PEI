import os
import json
import numpy as np
import matplotlib.pyplot as plt


# ============================================================
# Configuration
# ============================================================

DATA_DIR = os.path.expanduser(
    "~/Voyager/experiments/innovation4_perturbed_60/with_regulation"
)

LOG_FILE = os.path.join(
    DATA_DIR,
    "adaptive_intervention_log.jsonl"
)

OUTPUT_DIR = os.path.join(
    DATA_DIR,
    "innovation4_figures"
)

OUTPUT_FILE_PNG = os.path.join(
    OUTPUT_DIR,
    "fig_aim_combined.png"
)

OUTPUT_FILE_PDF = os.path.join(
    OUTPUT_DIR,
    "fig_aim_combined.pdf"
)

TAU = 0.3


# ============================================================
# Load the same real experimental data
# ============================================================

records = []

with open(LOG_FILE, "r", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if line:
            records.append(json.loads(line))

if len(records) == 0:
    raise RuntimeError(
        "No records found in adaptive_intervention_log.jsonl"
    )


# ============================================================
# Extract data
# ============================================================

# Use the actual record order as the x-axis.
x = np.arange(1, len(records) + 1)

stability = np.array(
    [r["stability"] for r in records],
    dtype=float
)

uncertainty = 1.0 - stability

lambda_values = np.array(
    [r["lambda"] for r in records],
    dtype=float
)

intervention = np.array(
    [r["intervention_active"] for r in records],
    dtype=bool
)

temperature_before = np.array(
    [r["policy_before"]["temperature"] for r in records],
    dtype=float
)

temperature_after = np.array(
    [r["policy_after"]["temperature"] for r in records],
    dtype=float
)

top_p_before = np.array(
    [r["policy_before"]["top_p"] for r in records],
    dtype=float
)

top_p_after = np.array(
    [r["policy_after"]["top_p"] for r in records],
    dtype=float
)

intervention_indices = np.where(intervention)[0]


# ============================================================
# Create 2 x 2 composite figure
# ============================================================

fig, axes = plt.subplots(
    2,
    2,
    figsize=(10, 8.2)
)

ax1, ax2, ax3, ax4 = axes.flatten()


# ============================================================
# (a) Stability
# ============================================================

ax1.plot(
    x,
    stability,
    linewidth=2
)

ax1.axhline(
    TAU,
    linestyle="--",
    linewidth=1.3
)

for idx in intervention_indices:
    ax1.scatter(
        x[idx],
        stability[idx],
        marker="o",
        s=55,
        zorder=5
    )

ax1.set_xlabel("Iteration")
ax1.set_ylabel(r"Stability $S_t$")
ax1.set_xlim(1, len(records))
ax1.set_ylim(0, 1.05)

ax1.grid(True, alpha=0.20)


# ============================================================
# (b) Uncertainty
# ============================================================

ax2.plot(
    x,
    uncertainty,
    linewidth=2
)

for idx in intervention_indices:
    ax2.scatter(
        x[idx],
        uncertainty[idx],
        marker="o",
        s=55,
        zorder=5
    )

ax2.set_xlabel("Iteration")
ax2.set_ylabel(r"Uncertainty $U_t$")
ax2.set_xlim(1, len(records))
ax2.set_ylim(
    0,
    max(0.35, np.max(uncertainty) + 0.05)
)

ax2.grid(True, alpha=0.20)


# ============================================================
# (c) Intervention strength
# ============================================================

ax3.plot(
    x,
    lambda_values,
    linewidth=2
)

for idx in intervention_indices:
    ax3.scatter(
        x[idx],
        lambda_values[idx],
        marker="o",
        s=55,
        zorder=5
    )

ax3.set_xlabel("Iteration")
ax3.set_ylabel(r"Intervention strength $\lambda_t$")
ax3.set_xlim(1, len(records))
ax3.set_ylim(
    -0.02,
    max(0.4, np.max(lambda_values) + 0.05)
)

ax3.grid(True, alpha=0.20)


# ============================================================
# (d) Policy adaptation
# ============================================================

ax4.plot(
    x,
    temperature_before,
    linewidth=1.8,
    label="Temperature before AIM"
)

ax4.plot(
    x,
    temperature_after,
    linestyle="--",
    linewidth=1.8,
    label="Temperature after AIM"
)

ax4.plot(
    x,
    top_p_before,
    linewidth=1.8,
    label=r"$top_p$ before AIM"
)

ax4.plot(
    x,
    top_p_after,
    linestyle="--",
    linewidth=1.8,
    label=r"$top_p$ after AIM"
)

for idx in intervention_indices:
    ax4.axvline(
        x[idx],
        linestyle=":",
        linewidth=1.3
    )

ax4.set_xlabel("Iteration")
ax4.set_ylabel("Policy value")
ax4.set_xlim(1, len(records))

ax4.grid(True, alpha=0.20)

ax4.legend(
    fontsize=8,
    ncol=2,
    frameon=False
)


# ============================================================
# Add panel labels BELOW each subplot
# ============================================================

panel_labels = ["(a)", "(b)", "(c)", "(d)"]

for ax, label in zip(axes.flatten(), panel_labels):
    ax.text(
        0.5,
        -0.24,
        label,
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=12,
        fontweight="bold"
    )


# ============================================================
# Final layout
# ============================================================

plt.subplots_adjust(
    left=0.08,
    right=0.98,
    bottom=0.12,
    top=0.98,
    wspace=0.28,
    hspace=0.42
)


# ============================================================
# Save
# ============================================================

plt.savefig(
    OUTPUT_FILE_PNG,
    dpi=600,
    bbox_inches="tight"
)

plt.savefig(
    OUTPUT_FILE_PDF,
    bbox_inches="tight"
)

plt.close()


print("=" * 60)
print("Combined AIM figure generated successfully.")
print("=" * 60)
print(f"Records used : {len(records)}")
print(f"Output PNG   : {OUTPUT_FILE_PNG}")
print(f"Output PDF   : {OUTPUT_FILE_PDF}")
print("=" * 60)