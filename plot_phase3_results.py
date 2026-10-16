#!/usr/bin/env python3
"""
Phase 3 Results Plotter
自动生成论文所需的实验图表:
    - Fig 2 style: Complexity/Stability/Objective 随迭代变化曲线
    - Fig 3 style: LLM参数调节轨迹 (temperature, top_p)
    - 消融对比柱状图 (对应论文 Table 2)
    - 干预激活热力图

运行方式:
    python plot_phase3_results.py --ckpt-dir ckpt_phase3/with_regulation
    python plot_phase3_results.py --ckpt-dir ckpt_phase3 --ablation
"""

import argparse
import os
import json
import csv
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams

# 设置中文字体 (你的环境已预配置)
rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
rcParams['axes.unicode_minus'] = False


def load_complexity_csv(ckpt_dir):
    """加载复杂度调节CSV日志"""
    csv_path = os.path.join(ckpt_dir, "complexity_regulation.csv")
    if not os.path.exists(csv_path):
        print(f"Warning: {csv_path} not found")
        return None

    data = []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            data.append({k: float(v) if v.replace('.', '', 1).replace('-', '', 1).isdigit() else v 
                        for k, v in row.items()})
    return data


def plot_complexity_stability_trajectory(data, save_path):
    """
    绘制复杂度-稳定性轨迹图 (对应论文 Fig 2 风格)
    展示 C_t, U_t, S_t, J 随迭代的变化
    """
    iterations = [d["iteration"] for d in data]
    C_t = [d["C_t"] for d in data]
    U_t = [d["U_t"] for d in data]
    S_t = [d["S_t"] for d in data]
    J = [d["J"] for d in data]

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle("Complexity Regulation Trajectory (Phase 3)", fontsize=14, fontweight='bold')

    # C_t
    axes[0, 0].plot(iterations, C_t, 'b-', linewidth=1.5, label=r"$C_t = H(W_t) + \lambda I(A_t;E_t)$")
    axes[0, 0].set_title("Effective Complexity $C_t$")
    axes[0, 0].set_xlabel("Iteration")
    axes[0, 0].set_ylabel("Complexity")
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].legend()

    # U_t
    axes[0, 1].plot(iterations, U_t, 'r-', linewidth=1.5, label=r"$U_t$")
    axes[0, 1].axhline(y=0.7, color='k', linestyle='--', alpha=0.5, label=r"$\tau = 0.3$ threshold ($1-\tau=0.7$)")
    axes[0, 1].set_title("Instability $U_t$")
    axes[0, 1].set_xlabel("Iteration")
    axes[0, 1].set_ylabel("Instability")
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].legend()

    # S_t
    axes[1, 0].plot(iterations, S_t, 'g-', linewidth=1.5, label=r"$S_t = 1 - U_t$")
    axes[1, 0].axhline(y=0.3, color='k', linestyle='--', alpha=0.5, label=r"$\tau = 0.3$")
    axes[1, 0].fill_between(iterations, 0, 0.3, alpha=0.2, color='red', label="Intervention Zone")
    axes[1, 0].set_title("Stability $S_t$")
    axes[1, 0].set_xlabel("Iteration")
    axes[1, 0].set_ylabel("Stability")
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].legend()

    # J
    axes[1, 1].plot(iterations, J, 'purple', linewidth=1.5, label=r"$J = \alpha C_t - \beta U_t$")
    axes[1, 1].set_title("Objective $J$")
    axes[1, 1].set_xlabel("Iteration")
    axes[1, 1].set_ylabel("Objective Value")
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {save_path}")
    plt.close()


def plot_llm_parameter_adaptation(data, save_path):
    """
    绘制LLM参数自适应调节图 (对应论文 Fig 3 风格)
    展示 temperature, top_p 如何随复杂度动态变化
    """
    iterations = [d["iteration"] for d in data]
    temp = [d["temperature"] for d in data]
    top_p = [d["top_p"] for d in data]
    depth = [d["planning_depth"] for d in data]
    intervention = [d["intervention_active"] for d in data]

    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    fig.suptitle("LLM Parameter Adaptation under Complexity Regulation", fontsize=14, fontweight='bold')

    # Temperature
    colors = ['red' if iv else 'blue' for iv in intervention]
    axes[0].scatter(iterations, temp, c=colors, s=20, alpha=0.7)
    axes[0].plot(iterations, temp, 'b-', linewidth=0.8, alpha=0.5)
    axes[0].set_ylabel("Temperature")
    axes[0].set_title("Adaptive Temperature")
    axes[0].grid(True, alpha=0.3)
    axes[0].axhline(y=0, color='k', linestyle='--', alpha=0.3)

    # Top-p
    axes[1].scatter(iterations, top_p, c=colors, s=20, alpha=0.7)
    axes[1].plot(iterations, top_p, 'g-', linewidth=0.8, alpha=0.5)
    axes[1].set_ylabel("Top-p")
    axes[1].set_title("Adaptive Top-p")
    axes[1].grid(True, alpha=0.3)

    # Planning Depth
    axes[2].scatter(iterations, depth, c=colors, s=20, alpha=0.7)
    axes[2].plot(iterations, depth, 'purple', linewidth=0.8, alpha=0.5)
    axes[2].set_ylabel("Planning Depth")
    axes[2].set_xlabel("Iteration")
    axes[2].set_title("Adaptive Planning Depth")
    axes[2].grid(True, alpha=0.3)

    # 添加图例说明干预点
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='blue', label='Normal Evolution'),
        Patch(facecolor='red', label='Intervention Active ($S_t < \tau$)')
    ]
    fig.legend(handles=legend_elements, loc='upper right', bbox_to_anchor=(0.98, 0.98))

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {save_path}")
    plt.close()


def plot_ablation_comparison(base_ckpt_dir, save_path):
    """
    绘制消融实验对比图 (对应论文 Table 2)
    对比 Baseline / +Historical Compression / +Complexity Regulation
    """
    modes = ["baseline", "with_compression", "with_regulation"]
    labels = ["Baseline\n(Voyager)", "+Historical\nCompression", "+Complexity\nRegulation"]
    colors = ['#e74c3c', '#3498db', '#2ecc71']

    completed = []
    failed = []
    skills = []
    avg_complexity = []
    avg_stability = []

    for mode in modes:
        summary_path = os.path.join(base_ckpt_dir, mode, f"experiment_summary_{mode}.json")
        if os.path.exists(summary_path):
            with open(summary_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            completed.append(data.get("completed_count", 0))
            failed.append(data.get("failed_count", 0))
            skills.append(data.get("skills_count", 0))
            if "complexity" in data:
                avg_complexity.append(data["complexity"].get("avg_complexity", 0))
                avg_stability.append(data["complexity"].get("avg_stability", 0))
            else:
                avg_complexity.append(0)
                avg_stability.append(0)
        else:
            completed.append(0)
            failed.append(0)
            skills.append(0)
            avg_complexity.append(0)
            avg_stability.append(0)

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    fig.suptitle("Ablation Study: Progressive Component Analysis", fontsize=14, fontweight='bold')

    x = np.arange(len(labels))
    width = 0.5

    # Completed tasks
    axes[0, 0].bar(x, completed, width, color=colors, alpha=0.8, edgecolor='black')
    axes[0, 0].set_ylabel("Count")
    axes[0, 0].set_title("Completed Tasks")
    axes[0, 0].set_xticks(x)
    axes[0, 0].set_xticklabels(labels, fontsize=9)
    axes[0, 0].grid(True, alpha=0.3, axis='y')
    for i, v in enumerate(completed):
        axes[0, 0].text(i, v + 0.5, str(v), ha='center', va='bottom', fontweight='bold')

    # Failed tasks
    axes[0, 1].bar(x, failed, width, color=colors, alpha=0.8, edgecolor='black')
    axes[0, 1].set_ylabel("Count")
    axes[0, 1].set_title("Failed Tasks")
    axes[0, 1].set_xticks(x)
    axes[0, 1].set_xticklabels(labels, fontsize=9)
    axes[0, 1].grid(True, alpha=0.3, axis='y')
    for i, v in enumerate(failed):
        axes[0, 1].text(i, v + 0.5, str(v), ha='center', va='bottom', fontweight='bold')

    # Skills learned
    axes[1, 0].bar(x, skills, width, color=colors, alpha=0.8, edgecolor='black')
    axes[1, 0].set_ylabel("Count")
    axes[1, 0].set_title("Skills Learned")
    axes[1, 0].set_xticks(x)
    axes[1, 0].set_xticklabels(labels, fontsize=9)
    axes[1, 0].grid(True, alpha=0.3, axis='y')
    for i, v in enumerate(skills):
        axes[1, 0].text(i, v + 0.5, str(v), ha='center', va='bottom', fontweight='bold')

    # Complexity vs Stability (仅最后两个模式有数据)
    if avg_complexity[-1] > 0:
        x2 = np.arange(2)
        labels2 = ["+Historical\nCompression", "+Complexity\nRegulation"]
        width2 = 0.35
        axes[1, 1].bar(x2 - width2/2, avg_complexity[-2:], width2, label=r"Avg $C_t$", color='#3498db', alpha=0.8, edgecolor='black')
        axes[1, 1].bar(x2 + width2/2, avg_stability[-2:], width2, label=r"Avg $S_t$", color='#2ecc71', alpha=0.8, edgecolor='black')
        axes[1, 1].set_ylabel("Score")
        axes[1, 1].set_title("Complexity vs Stability")
        axes[1, 1].set_xticks(x2)
        axes[1, 1].set_xticklabels(labels2, fontsize=9)
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3, axis='y')
    else:
        axes[1, 1].text(0.5, 0.5, "No Complexity Data", ha='center', va='center', transform=axes[1, 1].transAxes)
        axes[1, 1].set_title("Complexity vs Stability")

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {save_path}")
    plt.close()


def plot_intervention_heatmap(data, save_path):
    """
    绘制干预激活热力图
    展示哪些迭代触发了自适应干预
    """
    iterations = [d["iteration"] for d in data]
    S_t = [d["S_t"] for d in data]
    intervention = [d["intervention_active"] for d in data]
    C_t = [d["C_t"] for d in data]

    fig, ax = plt.subplots(figsize=(12, 4))

    # 绘制稳定性曲线
    ax.plot(iterations, S_t, 'g-', linewidth=1.5, label=r"$S_t$")
    ax.axhline(y=0.3, color='r', linestyle='--', alpha=0.7, label=r"$\tau = 0.3$")
    ax.fill_between(iterations, 0, 0.3, alpha=0.1, color='red')

    # 标记干预点
    iv_iters = [it for it, iv in zip(iterations, intervention) if iv]
    iv_S = [s for s, iv in zip(S_t, intervention) if iv]
    ax.scatter(iv_iters, iv_S, color='red', s=50, zorder=5, label="Intervention Triggered")

    ax.set_xlabel("Iteration")
    ax.set_ylabel("Stability $S_t$")
    ax.set_title("Adaptive Intervention Activation Map")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 1.1)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {save_path}")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Plot Phase 3 Results")
    parser.add_argument("--ckpt-dir", type=str, required=True,
                        help="检查点目录 (如 ckpt_phase3/with_regulation)")
    parser.add_argument("--ablation", action="store_true",
                        help="生成消融对比图 (需要传入base ckpt-dir)")
    args = parser.parse_args()

    if args.ablation:
        # 消融对比模式
        save_path = os.path.join(args.ckpt_dir, "ablation_comparison.png")
        plot_ablation_comparison(args.ckpt_dir, save_path)
    else:
        # 单组实验模式
        data = load_complexity_csv(args.ckpt_dir)
        if data is None:
            print("No data to plot. Run experiment first.")
            return

        # 生成所有图表
        plot_complexity_stability_trajectory(
            data, 
            os.path.join(args.ckpt_dir, "complexity_trajectory.png")
        )
        plot_llm_parameter_adaptation(
            data,
            os.path.join(args.ckpt_dir, "llm_parameter_adaptation.png")
        )
        plot_intervention_heatmap(
            data,
            os.path.join(args.ckpt_dir, "intervention_heatmap.png")
        )

    print("\nAll plots generated successfully!")


if __name__ == "__main__":
    main()
