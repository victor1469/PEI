"""
Phase 1 Evaluation & Visualization.
Reads phase1_results.csv and generates paper-ready figures.
"""

import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path


def analyze(csv_path="phase1_results.csv", out_dir="figures"):
    Path(out_dir).mkdir(exist_ok=True)
    
    if not Path(csv_path).exists():
        print(f"Error: {csv_path} not found. Run experiment first.")
        return
    
    df = pd.read_csv(csv_path)
    df["success"] = df["success"].astype(bool)
    
    if len(df) == 0:
        print("No data in CSV.")
        return
    
    # Print report
    print(f"\n{'='*60}")
    print("Phase 1: Historical Compression - Report")
    print(f"{'='*60}")
    print(f"Total Steps      : {len(df)}")
    print(f"Success Rate     : {df['success'].mean():.2%}")
    print(f"Avg Baseline Len : {df['baseline_len'].mean():.1f} chars")
    print(f"Avg Compressed   : {df['compressed_len'].mean():.1f} chars")
    print(f"Avg Compression  : {df['compression_ratio'].mean():.3f}")
    print(f"Avg Char Savings : {df['token_savings'].mean():.1f} chars")
    print(f"{'='*60}\n")
    
    plt.rcParams.update({
        "font.size": 11, "figure.dpi": 150,
        "axes.grid": True, "grid.alpha": 0.3,
    })
    
    # Figure 1: 4-panel analysis
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # 1a. Prompt length over steps
    ax = axes[0, 0]
    ax.plot(df.index, df["baseline_len"], "o-", label="Baseline (No Compression)",
            alpha=0.6, markersize=3, color="#e74c3c")
    ax.plot(df.index, df["compressed_len"], "s-", label="+ Historical Compression",
            alpha=0.6, markersize=3, color="#3498db")
    ax.set_xlabel("Step Index")
    ax.set_ylabel("Prompt Length (characters)")
    ax.set_title("Prompt Length Over Interaction Steps")
    ax.legend(loc="upper left")
    
    # 1b. Compression ratio distribution
    ax = axes[0, 1]
    ax.hist(df["compression_ratio"], bins=15, color="#3498db", edgecolor="black", alpha=0.7)
    ax.axvline(df["compression_ratio"].mean(), color="#e74c3c", linestyle="--", linewidth=2,
               label=f"Mean = {df['compression_ratio'].mean():.3f}")
    ax.set_xlabel("Compression Ratio (compressed / baseline)")
    ax.set_ylabel("Frequency")
    ax.set_title("Distribution of Compression Ratios")
    ax.legend()
    
    # 1c. Token savings
    ax = axes[1, 0]
    ax.fill_between(df.index, 0, df["token_savings"], alpha=0.4, color="#2ecc71")
    ax.plot(df.index, df["token_savings"], "o-", color="#2ecc71", markersize=3)
    ax.set_xlabel("Step Index")
    ax.set_ylabel("Character Savings")
    ax.set_title("Prompt Length Reduction per Step")
    
    # 1d. Success vs compression
    ax = axes[1, 1]
    succ = df[df["success"] == True]
    fail = df[df["success"] == False]
    ax.scatter(fail.index, fail["compression_ratio"], c="#e74c3c", marker="x",
               s=60, label="Failed", alpha=0.8, linewidths=2)
    ax.scatter(succ.index, succ["compression_ratio"], c="#2ecc71", marker="o",
               s=50, label="Success", alpha=0.7, edgecolors="black", linewidths=0.5)
    ax.set_xlabel("Step Index")
    ax.set_ylabel("Compression Ratio")
    ax.set_title("Task Success vs Compression Ratio")
    ax.legend()
    
    plt.tight_layout()
    plt.savefig(f"{out_dir}/phase1_analysis.png", dpi=300, bbox_inches="tight")
    print(f"[Saved] {out_dir}/phase1_analysis.png")
    plt.close()
    
    # Figure 2: Summary metrics
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    
    ax = axes[0]
    sr = df["success"].mean()
    ax.bar(["Success Rate"], [sr], color="#2ecc71", alpha=0.85, edgecolor="black", linewidth=1.5)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Rate")
    ax.set_title(f"Task Success Rate\n({df['success'].sum()}/{len(df)})")
    ax.text(0, sr + 0.03, f"{sr:.1%}", ha="center", fontsize=14, fontweight="bold")
    
    ax = axes[1]
    cr = df["compression_ratio"].mean()
    ax.bar(["Compression\nRatio"], [cr], color="#3498db", alpha=0.85, edgecolor="black", linewidth=1.5)
    ax.set_ylabel("Ratio")
    ax.set_title(f"Avg Compression Ratio\n(Lower = Better)")
    ax.text(0, cr + 0.01, f"{cr:.3f}", ha="center", fontsize=14, fontweight="bold")
    
    ax = axes[2]
    cs = df["token_savings"].mean()
    ax.bar(["Char\nSavings"], [cs], color="#f39c12", alpha=0.85, edgecolor="black", linewidth=1.5)
    ax.set_ylabel("Characters")
    ax.set_title(f"Avg Prompt Reduction\n(per step)")
    ax.text(0, cs + max(cs*0.05, 5), f"{cs:.0f}", ha="center", fontsize=14, fontweight="bold")
    
    plt.tight_layout()
    plt.savefig(f"{out_dir}/phase1_metrics_summary.png", dpi=300, bbox_inches="tight")
    print(f"[Saved] {out_dir}/phase1_metrics_summary.png")
    plt.close()


if __name__ == "__main__":
    analyze()