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

os.makedirs(OUTPUT_DIR, exist_ok=True)

TAU = 0.3


# ============================================================
# Load real experimental data
# ============================================================

records = []

with open(LOG_FILE, "r", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if line:
            records.append(json.loads(line))

if len(records) == 0:
    raise RuntimeError("No records found in adaptive_intervention_log.jsonl")

iterations = np.array(
    [r["iteration"] for r in records],
    dtype=int
)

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


# ============================================================
# Statistics
# ============================================================

mean_stability = np.mean(stability)
min_stability = np.min(stability)

mean_uncertainty = np.mean(uncertainty)

intervention_count = int(np.sum(intervention))
intervention_rate = intervention_count / len(records)

mean_lambda = np.mean(lambda_values[lambda_values > 0]) \
    if np.any(lambda_values > 0) else 0.0

# Recovery:
# Find the first intervention and count how many subsequent
# iterations are required for S_t to return above tau.
recovery_steps = None

intervention_indices = np.where(intervention)[0]

if len(intervention_indices) > 0:
    trigger_idx = intervention_indices[0]

    for j in range(trigger_idx + 1, len(stability)):
        if stability[j] >= TAU:
            recovery_steps = j - trigger_idx
            break

if recovery_steps is None:
    recovery_steps_text = "N/A"
else:
    recovery_steps_text = str(recovery_steps)


# ============================================================
# Print statistics
# ============================================================

print("=" * 60)
print("Innovation 4 - Adaptive Intervention Module")
print("=" * 60)

print(f"Total iterations       : {len(records)}")
print(f"Intervention count     : {intervention_count}")
print(f"Intervention rate      : {intervention_rate:.4f}")
print(f"Mean stability         : {mean_stability:.4f}")
print(f"Minimum stability      : {min_stability:.4f}")
print(f"Mean uncertainty       : {mean_uncertainty:.4f}")
print(f"Mean lambda            : {mean_lambda:.4f}")
print(f"Recovery steps         : {recovery_steps_text}")

if len(intervention_indices) > 0:
    idx = intervention_indices[0]

    print()
    print("Trigger event")
    print(f"Iteration              : {iterations[idx]}")
    print(f"Stability              : {stability[idx]:.4f}")
    print(f"Lambda                 : {lambda_values[idx]:.4f}")

    if idx + 1 < len(records):
        print(f"Next stability        : {stability[idx + 1]:.4f}")

print("=" * 60)


# ============================================================
# Figure 1
# Stability S_t
# ============================================================

plt.figure(figsize=(8, 4.5))

plt.plot(
    iterations,
    stability,
    linewidth=2,
    label=r"Stability $S_t$"
)

plt.axhline(
    TAU,
    linestyle="--",
    linewidth=1.5,
    label=r"Threshold $\tau=0.3$"
)

for idx in intervention_indices:
    plt.scatter(
        iterations[idx],
        stability[idx],
        marker="o",
        s=70,
        zorder=5,
        label="AIM intervention" if idx == intervention_indices[0] else None
    )

plt.xlabel("Iteration")
plt.ylabel(r"Stability $S_t$")
plt.xlim(1, len(records))
plt.ylim(0, 1.05)

plt.grid(True, alpha=0.25)
plt.legend()

plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "fig_aim_stability.pdf"),
    bbox_inches="tight"
)

plt.savefig(
    os.path.join(OUTPUT_DIR, "fig_aim_stability.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# Figure 2
# Uncertainty U_t
# ============================================================

plt.figure(figsize=(8, 4.5))

plt.plot(
    iterations,
    uncertainty,
    linewidth=2,
    label=r"Uncertainty $U_t$"
)

for idx in intervention_indices:
    plt.scatter(
        iterations[idx],
        uncertainty[idx],
        marker="o",
        s=70,
        zorder=5,
        label="AIM intervention" if idx == intervention_indices[0] else None
    )

plt.xlabel("Iteration")
plt.ylabel(r"Uncertainty $U_t$")
plt.xlim(1, len(records))
plt.ylim(0, max(0.35, np.max(uncertainty) + 0.05))

plt.grid(True, alpha=0.25)
plt.legend()

plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "fig_aim_uncertainty.pdf"),
    bbox_inches="tight"
)

plt.savefig(
    os.path.join(OUTPUT_DIR, "fig_aim_uncertainty.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# Figure 3
# Intervention strength lambda_t
# ============================================================

plt.figure(figsize=(8, 4.5))

plt.plot(
    iterations,
    lambda_values,
    linewidth=2,
    label=r"Intervention strength $\lambda_t$"
)

for idx in intervention_indices:
    plt.scatter(
        iterations[idx],
        lambda_values[idx],
        marker="o",
        s=70,
        zorder=5
    )

plt.xlabel("Iteration")
plt.ylabel(r"$\lambda_t$")
plt.xlim(1, len(records))
plt.ylim(-0.02, max(0.4, np.max(lambda_values) + 0.05))

plt.grid(True, alpha=0.25)

plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "fig_aim_lambda.pdf"),
    bbox_inches="tight"
)

plt.savefig(
    os.path.join(OUTPUT_DIR, "fig_aim_lambda.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# Figure 4
# Policy adaptation
# ============================================================

plt.figure(figsize=(8, 4.5))

plt.plot(
    iterations,
    temperature_before,
    linewidth=1.8,
    label="Temperature before AIM"
)

plt.plot(
    iterations,
    temperature_after,
    linestyle="--",
    linewidth=1.8,
    label="Temperature after AIM"
)

plt.plot(
    iterations,
    top_p_before,
    linewidth=1.8,
    label=r"$top_p$ before AIM"
)

plt.plot(
    iterations,
    top_p_after,
    linestyle="--",
    linewidth=1.8,
    label=r"$top_p$ after AIM"
)

for idx in intervention_indices:
    plt.axvline(
        iterations[idx],
        linestyle=":",
        linewidth=1.5
    )

plt.xlabel("Iteration")
plt.ylabel("Policy value")
plt.xlim(1, len(records))

plt.grid(True, alpha=0.25)
plt.legend(ncol=2)

plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "fig_aim_policy_adaptation.pdf"),
    bbox_inches="tight"
)

plt.savefig(
    os.path.join(OUTPUT_DIR, "fig_aim_policy_adaptation.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# LaTeX quantitative table
# ============================================================

latex_table = rf"""
\begin{{table}}[t]
\centering
\caption{{Quantitative analysis of the Adaptive Intervention Module under controlled perturbations.}}
\label{{tab:aim_analysis}}
\begin{{tabular}}{{lc}}
\hline
Metric & Innovation 4 \\
\hline
Mean Stability $\uparrow$ & {mean_stability:.4f} \\
Minimum Stability $\uparrow$ & {min_stability:.4f} \\
Mean Uncertainty $\downarrow$ & {mean_uncertainty:.4f} \\
Recovery Steps $\downarrow$ & {recovery_steps_text} \\
Intervention Count & {intervention_count} \\
Intervention Rate & {intervention_rate * 100:.2f}\% \\
Mean $\lambda$ & {mean_lambda:.4f} \\
\hline
\end{{tabular}}
\end{{table}}
"""

latex_file = os.path.join(
    OUTPUT_DIR,
    "table_aim_analysis.tex"
)

with open(
    latex_file,
    "w",
    encoding="utf-8"
) as f:
    f.write(latex_table.strip() + "\n")


# ============================================================
# Save CSV summary
# ============================================================

csv_file = os.path.join(
    OUTPUT_DIR,
    "aim_statistics.txt"
)

with open(csv_file, "w", encoding="utf-8") as f:
    f.write(f"Total iterations: {len(records)}\n")
    f.write(f"Intervention count: {intervention_count}\n")
    f.write(f"Intervention rate: {intervention_rate:.4f}\n")
    f.write(f"Mean stability: {mean_stability:.4f}\n")
    f.write(f"Minimum stability: {min_stability:.4f}\n")
    f.write(f"Mean uncertainty: {mean_uncertainty:.4f}\n")
    f.write(f"Mean lambda: {mean_lambda:.4f}\n")
    f.write(f"Recovery steps: {recovery_steps_text}\n")


print()
print("Figures and LaTeX table generated successfully.")
print(f"Output directory: {OUTPUT_DIR}")