"""
Complexity Regulation Experiment Analysis
对应论文 §5.7 Complexity-Stability Tradeoff 和 Proposition 4

生成Nature级别的实验图表:
1. 复杂度-稳定性边界图 (验证Proposition 4)
2. 优化目标J随时间演化
3. LLM参数调节轨迹
4. 复杂度组成分解
5. 消融对比 (有/无Complexity Regulation)
6. 技能解锁速度对比

用法（在项目根目录 ~/Voyager/ 下执行）:
    cd ~/Voyager
    python complexity_experiment.py ckpt_with_reg_20260903_120000
"""

import json
import os
import matplotlib
matplotlib.use('Agg')  # 无GUI环境使用Agg后端
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
import matplotlib.patches as mpatches


def load_complexity_logs(ckpt_dir):
    """加载复杂度调节日志"""
    log_file = os.path.join(ckpt_dir, "complexity_regulation_log.jsonl")
    if not os.path.exists(log_file):
        return []

    logs = []
    with open(log_file, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                logs.append(json.loads(line))
    return logs


def plot_complexity_stability_boundary(logs, save_path):
    """
    图1: 复杂度-稳定性边界图 (验证Proposition 4)

    Proposition 4: "The maximal intelligence capacity emerges near the boundary 
    between excessive stability and excessive instability"

    散点图: x=S_t, y=C_t, 颜色=迭代步数
    标注最优操作区域
    """
    fig, ax = plt.subplots(figsize=(8, 6))

    S_t = [log['metrics']['S_t'] for log in logs]
    C_t = [log['metrics']['C_t'] for log in logs]
    iterations = list(range(len(logs)))

    # 散点图，颜色映射到迭代步数
    scatter = ax.scatter(S_t, C_t, c=iterations, cmap='viridis', 
                        alpha=0.7, s=50, edgecolors='white', linewidth=0.5)

    # 稳定性阈值线 tau=0.3
    ax.axvline(x=0.3, color='red', linestyle='--', linewidth=2, 
               label=r'Stability threshold $	au=0.3$')

    # 标注最优区域 (论文: "near a critical operating region")
    # 高复杂度 + 中等稳定性
    optimal_zone = Rectangle((0.3, 0.5), 0.4, 0.8, 
                             linewidth=2, edgecolor='red', 
                             facecolor='red', alpha=0.1, linestyle='--')
    ax.add_patch(optimal_zone)
    ax.text(0.5, 1.1, 'Optimal Operating
Region', 
            ha='center', va='center', fontsize=11, 
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    # 标注两个极端区域
    ax.text(0.85, 0.2, 'Excessive Stability
(Complexity Collapse)', 
            ha='center', fontsize=9, style='italic', color='gray')
    ax.text(0.1, 0.2, 'Excessive Instability
(No Knowledge Retention)', 
            ha='center', fontsize=9, style='italic', color='gray')

    ax.set_xlabel(r'System Stability $S_t$', fontsize=12)
    ax.set_ylabel(r'Effective Complexity $C_t$', fontsize=12)
    ax.set_title('Complexity-Stability Boundary (Proposition 4)', fontsize=14, fontweight='bold')
    ax.set_xlim(0, 1)
    ax.set_ylim(0, max(C_t) * 1.2 if C_t else 1.5)
    ax.grid(True, alpha=0.3)

    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label('Iteration', fontsize=11)

    ax.legend(loc='upper left', fontsize=10)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path}")


def plot_objective_evolution(logs, save_path):
    """
    图2: 优化目标J随时间演化

    J = alpha*C_t - beta*U_t
    展示复杂度增长和不稳定性抑制的动态平衡
    """
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    iterations = list(range(len(logs)))
    J = [log['metrics']['J'] for log in logs]
    C_t = [log['metrics']['C_t'] for log in logs]
    U_t = [log['metrics']['U_t'] for log in logs]
    S_t = [log['metrics']['S_t'] for log in logs]

    # (a) J值
    ax = axes[0, 0]
    ax.plot(iterations, J, color='#2E86AB', linewidth=2, label=r'$J = \alpha C_t - \beta U_t$')
    ax.axhline(y=0, color='black', linestyle='--', alpha=0.5)
    ax.fill_between(iterations, 0, J, where=[j > 0 for j in J], 
                    alpha=0.3, color='green', label='Positive J (Growth)')
    ax.fill_between(iterations, 0, J, where=[j <= 0 for j in J], 
                    alpha=0.3, color='red', label='Negative J (Collapse Risk)')
    ax.set_xlabel('Iteration', fontsize=11)
    ax.set_ylabel('Objective J', fontsize=11)
    ax.set_title('Optimization Objective Evolution', fontsize=12, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # (b) C_t vs U_t 双轴
    ax1 = axes[0, 1]
    ax2 = ax1.twinx()
    line1 = ax1.plot(iterations, C_t, color='#A23B72', linewidth=2, label=r'$C_t$ (Complexity)')
    line2 = ax2.plot(iterations, U_t, color='#F18F01', linewidth=2, label=r'$U_t$ (Instability)')
    ax1.set_xlabel('Iteration', fontsize=11)
    ax1.set_ylabel(r'Complexity $C_t$', fontsize=11, color='#A23B72')
    ax2.set_ylabel(r'Instability $U_t$', fontsize=11, color='#F18F01')
    ax1.set_title('Complexity vs Instability Over Time', fontsize=12, fontweight='bold')
    lines = line1 + line2
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, fontsize=9)
    ax1.grid(True, alpha=0.3)

    # (c) S_t
    ax = axes[1, 0]
    ax.plot(iterations, S_t, color='#C73E1D', linewidth=2)
    ax.axhline(y=0.3, color='red', linestyle='--', label=r'$\tau = 0.3$')
    ax.fill_between(iterations, 0, 0.3, alpha=0.2, color='red', label='Intervention Zone')
    ax.set_xlabel('Iteration', fontsize=11)
    ax.set_ylabel(r'Stability $S_t$', fontsize=11)
    ax.set_title('System Stability Trajectory', fontsize=12, fontweight='bold')
    ax.set_ylim(0, 1)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # (d) 累积复杂度增长
    ax = axes[1, 1]
    cumulative_C = np.cumsum([max(0, c) for c in C_t])
    ax.plot(iterations, cumulative_C, color='#3B1F2B', linewidth=2.5)
    ax.fill_between(iterations, 0, cumulative_C, alpha=0.3, color='#3B1F2B')
    ax.set_xlabel('Iteration', fontsize=11)
    ax.set_ylabel('Cumulative Complexity', fontsize=11)
    ax.set_title('Cumulative Complexity Growth', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path}")


def plot_llm_parameter_trajectory(logs, save_path):
    """
    图3: LLM参数调节轨迹

    展示temperature, top_p, planning_depth如何随复杂度动态变化
    验证调节机制的有效性
    """
    fig, axes = plt.subplots(3, 1, figsize=(10, 10), sharex=True)

    iterations = list(range(len(logs)))
    temps = [log['temperature'] for log in logs]
    top_ps = [log['top_p'] for log in logs]
    depths = [log['planning_depth'] for log in logs]
    interventions = [log['intervention_active'] for log in logs]

    # (a) Temperature
    ax = axes[0]
    ax.plot(iterations, temps, color='#E63946', linewidth=2, marker='o', markersize=3)
    # 标注干预区域
    for i, (inter, temp) in enumerate(zip(interventions, temps)):
        if inter:
            ax.scatter([i], [temp], color='red', s=100, zorder=5, marker='x')
    ax.set_ylabel('Temperature', fontsize=11)
    ax.set_title('LLM Temperature Regulation', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3)

    # (b) Top-p
    ax = axes[1]
    ax.plot(iterations, top_ps, color='#457B9D', linewidth=2, marker='s', markersize=3)
    for i, (inter, tp) in enumerate(zip(interventions, top_ps)):
        if inter:
            ax.scatter([i], [tp], color='red', s=100, zorder=5, marker='x')
    ax.set_ylabel('Top-p', fontsize=11)
    ax.set_title('Nucleus Sampling Parameter (Top-p)', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3)

    # (c) Planning Depth
    ax = axes[2]
    ax.step(iterations, depths, color='#2A9D8F', linewidth=2, where='mid')
    for i, (inter, d) in enumerate(zip(interventions, depths)):
        if inter:
            ax.scatter([i], [d], color='red', s=100, zorder=5, marker='x')
    ax.set_ylabel('Planning Depth', fontsize=11)
    ax.set_xlabel('Iteration', fontsize=11)
    ax.set_title('Task Planning Depth', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3)

    # 添加图例说明干预标记
    red_x = mpatches.Patch(color='red', label='Intervention Active ($S_t < \tau$)')
    fig.legend(handles=[red_x], loc='upper right', fontsize=10)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path}")


def plot_complexity_decomposition(logs, save_path):
    """
    图4: 复杂度组成分解

    展示 C_t = H(W_t) + lambda*I(A_t;E_t) 的两个组成部分
    以及 H(W_t) 的子组件
    """
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    iterations = list(range(len(logs)))
    C_t = [log['metrics']['C_t'] for log in logs]
    H_W = [log['metrics'].get('H_W', 0) for log in logs]
    I_AE = [log['metrics'].get('I_AE', 0) for log in logs]

    # (a) C_t 分解
    ax = axes[0, 0]
    ax.plot(iterations, C_t, color='black', linewidth=2.5, label=r'$C_t$ (Total)')
    ax.plot(iterations, H_W, color='#6A4C93', linewidth=2, alpha=0.8, label=r'$H(W_t)$')
    ax.plot(iterations, I_AE, color='#F4A261', linewidth=2, alpha=0.8, label=r'$I(A_t;E_t)$')
    ax.set_xlabel('Iteration', fontsize=11)
    ax.set_ylabel('Complexity Component', fontsize=11)
    ax.set_title(r'Complexity Decomposition: $C_t = H(W_t) + \lambda I(A_t;E_t)$', 
                 fontsize=12, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # (b) H(W_t) 子组件
    skill_ent = [log['metrics'].get('skill_entropy', 0) for log in logs]
    simpson = [log['metrics'].get('simpson_diversity', 0) for log in logs]
    biome = [log['metrics'].get('biome_score', 0) for log in logs]

    ax = axes[0, 1]
    ax.stackplot(iterations, skill_ent, simpson, biome,
                 labels=['Skill Tree Entropy', 'Item Diversity', 'Biome Coverage'],
                 colors=['#264653', '#2A9D8F', '#E9C46A'], alpha=0.8)
    ax.set_xlabel('Iteration', fontsize=11)
    ax.set_ylabel('Entropy Component', fontsize=11)
    ax.set_title(r'$H(W_t)$ Sub-components', fontsize=12, fontweight='bold')
    ax.legend(fontsize=9, loc='upper left')

    # (c) U_t 子组件
    fail_rate = [log['metrics'].get('failure_rate', 0) for log in logs]
    health_inst = [log['metrics'].get('health_instability', 0) for log in logs]
    state_jump = [log['metrics'].get('state_jump', 0) for log in logs]

    ax = axes[1, 0]
    ax.stackplot(iterations, fail_rate, health_inst, state_jump,
                 labels=['Failure Rate', 'Health Instability', 'State Jump'],
                 colors=['#E76F51', '#F4A261', '#E9C46A'], alpha=0.8)
    ax.set_xlabel('Iteration', fontsize=11)
    ax.set_ylabel('Instability Component', fontsize=11)
    ax.set_title(r'$U_t$ Sub-components', fontsize=12, fontweight='bold')
    ax.legend(fontsize=9, loc='upper left')

    # (d) 复杂度 vs 稳定性 时间序列
    ax = axes[1, 1]
    ax.plot(iterations, C_t, color='#A23B72', linewidth=2, label=r'$C_t$')
    ax2 = ax.twinx()
    ax2.plot(iterations, [log['metrics']['S_t'] for log in logs], 
             color='#C73E1D', linewidth=2, linestyle='--', label=r'$S_t$')
    ax.set_xlabel('Iteration', fontsize=11)
    ax.set_ylabel(r'Complexity $C_t$', fontsize=11, color='#A23B72')
    ax2.set_ylabel(r'Stability $S_t$', fontsize=11, color='#C73E1D')
    ax.set_title('Complexity-Stability Co-evolution', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path}")


def plot_ablation_comparison(with_reg_dir, without_reg_dir, save_path):
    """
    图5: 消融对比 (有/无Complexity Regulation)

    对比指标:
    - 任务成功率
    - 技能解锁速度
    - 平均迭代步数
    - 复杂度增长曲线
    """
    # 加载两组数据
    with_logs = load_complexity_logs(with_reg_dir)
    without_logs = load_complexity_logs(without_reg_dir)

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    # (a) 复杂度增长对比
    ax = axes[0, 0]
    if with_logs:
        with_C = [log['metrics']['C_t'] for log in with_logs]
        ax.plot(range(len(with_C)), with_C, color='#2A9D8F', linewidth=2.5, 
                label='With Complexity Regulation')
    if without_logs:
        without_C = [log['metrics']['C_t'] for log in without_logs]
        ax.plot(range(len(without_C)), without_C, color='#E76F51', linewidth=2.5, 
                linestyle='--', label='Without Complexity Regulation')
    ax.set_xlabel('Iteration', fontsize=11)
    ax.set_ylabel(r'Complexity $C_t$', fontsize=11)
    ax.set_title('Complexity Growth Comparison', fontsize=12, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    # (b) 稳定性对比
    ax = axes[0, 1]
    if with_logs:
        with_S = [log['metrics']['S_t'] for log in with_logs]
        ax.plot(range(len(with_S)), with_S, color='#2A9D8F', linewidth=2.5, 
                label='With Regulation')
    if without_logs:
        without_S = [log['metrics']['S_t'] for log in without_logs]
        ax.plot(range(len(without_S)), without_S, color='#E76F51', linewidth=2.5, 
                linestyle='--', label='Without Regulation')
    ax.axhline(y=0.3, color='red', linestyle=':', alpha=0.7, label=r'$\tau=0.3$')
    ax.set_xlabel('Iteration', fontsize=11)
    ax.set_ylabel(r'Stability $S_t$', fontsize=11)
    ax.set_title('Stability Maintenance Comparison', fontsize=12, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # (c) 平均Temperature对比
    ax = axes[1, 0]
    if with_logs:
        with_T = [log['temperature'] for log in with_logs]
        ax.plot(range(len(with_T)), with_T, color='#2A9D8F', linewidth=2, 
                label='With Regulation')
    ax.set_xlabel('Iteration', fontsize=11)
    ax.set_ylabel('Temperature', fontsize=11)
    ax.set_title('Temperature Adaptation', fontsize=12, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    # (d) 干预频率统计
    ax = axes[1, 1]
    if with_logs:
        interventions = [1 if log['intervention_active'] else 0 for log in with_logs]
        cumulative_interventions = np.cumsum(interventions)
        ax.plot(range(len(cumulative_interventions)), cumulative_interventions, 
                color='#E63946', linewidth=2.5)
        ax.fill_between(range(len(cumulative_interventions)), 0, 
                        cumulative_interventions, alpha=0.3, color='#E63946')
        ax.set_xlabel('Iteration', fontsize=11)
        ax.set_ylabel('Cumulative Interventions', fontsize=11)
        ax.set_title('Adaptive Intervention Frequency', fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path}")


def generate_all_figures(ckpt_dir, output_dir="figures"):
    """生成所有实验图表"""
    os.makedirs(output_dir, exist_ok=True)

    logs = load_complexity_logs(ckpt_dir)
    if not logs:
        print(f"No logs found in {ckpt_dir}")
        return

    print(f"Loaded {len(logs)} complexity regulation records")

    # 图1: 复杂度-稳定性边界
    plot_complexity_stability_boundary(
        logs, os.path.join(output_dir, "fig1_complexity_stability_boundary.png")
    )

    # 图2: 优化目标演化
    plot_objective_evolution(
        logs, os.path.join(output_dir, "fig2_objective_evolution.png")
    )

    # 图3: LLM参数轨迹
    plot_llm_parameter_trajectory(
        logs, os.path.join(output_dir, "fig3_llm_parameter_trajectory.png")
    )

    # 图4: 复杂度分解
    plot_complexity_decomposition(
        logs, os.path.join(output_dir, "fig4_complexity_decomposition.png")
    )

    print(f"\nAll figures saved to {output_dir}/")


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        ckpt_dir = sys.argv[1]
    else:
        ckpt_dir = "ckpt"

    generate_all_figures(ckpt_dir)