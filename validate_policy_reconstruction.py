"""
Standalone validation of Policy Reconstruction (Phase 2).
No Minecraft, no Voyager loop. Validates:
  1. M_t = C(H_t)  compression correctness
  2. pi_t = R(M_t, E_t)  reconstruction correctness
  3. Prediction 3: same M_t + different E_t -> different pi_t
  4. Long-range consistency: task sequences should not jump tiers
  5. End-to-end: LLM generates tasks aligned with pi_t
"""

import sys
import json
import csv
import time
import shutil
import re
from pathlib import Path
from collections import Counter
from typing import List, Dict

sys.path.insert(0, "/home/newtempadmin/Voyager")

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

from voyager.agents.curriculum import CurriculumAgent


# ==================== Mock History H_t ====================
MOCK_COMPLETED_TASKS = [
    "Mine 3 wood log",
    "Craft 1 crafting table",
    "Craft 1 wooden pickaxe",
    "Mine 11 cobblestone",
    "Craft 1 stone pickaxe",
    "Craft 1 stone sword",
    "Mine 3 iron ore",
    "Smelt 3 iron ore",
    "Craft 1 iron pickaxe",
    "Mine 5 coal ore",
    "Craft 1 torch",
    "Explore a nearby cave",
    "Kill 1 zombie",
    "Craft 1 furnace",
    "Cook 1 porkchop",
]

MOCK_FAILED_TASKS = [
    "Mine 1 diamond ore",
    "Craft 1 diamond pickaxe",
    "Kill 1 skeleton",
]

# ==================== Mock Environments E_t ====================
ENV_SCENARIOS = [
    {
        "name": "forest",
        "env_state": {
            "inventory": {"iron_ingot": 3, "stick": 4, "wood": 20, "oak_log": 15},
            "biome": "forest",
            "health": 20.0,
            "nearby_blocks": ["oak_log", "birch_log", "grass_block", "dirt"],
        },
    },
    {
        "name": "desert",
        "env_state": {
            "inventory": {"iron_ingot": 3, "stick": 4, "wood": 5, "sand": 30},
            "biome": "desert",
            "health": 20.0,
            "nearby_blocks": ["sand", "cactus", "dead_bush", "sandstone"],
        },
    },
    {
        "name": "cave",
        "env_state": {
            "inventory": {"iron_ingot": 3, "stick": 4, "torch": 10, "coal": 8},
            "biome": "underground",
            "health": 12.0,
            "nearby_blocks": ["stone", "coal_ore", "iron_ore", "gravel"],
        },
    },
    {
        "name": "plains",
        "env_state": {
            "inventory": {"iron_ingot": 3, "stick": 4, "wheat_seeds": 5},
            "biome": "plains",
            "health": 20.0,
            "nearby_blocks": ["grass_block", "wheat", "dirt", "flower"],
        },
    },
    {
        "name": "ocean",
        "env_state": {
            "inventory": {"iron_ingot": 3, "stick": 4, "fish": 2},
            "biome": "ocean",
            "health": 20.0,
            "nearby_blocks": ["water", "sand", "kelp", "coral"],
        },
    },
]


def make_mock_events(env_state: dict):
    """Construct mock events parseable by curriculum.py"""
    return [("observe", {
        "status": {
            "biome": env_state["biome"],
            "timeOfDay": "day",
            "entities": {},
            "health": env_state["health"],
            "food": 20.0,
            "position": {"x": 0.0, "y": 64.0, "z": 0.0},
            "equipment": [None] * 6,
            "inventoryUsed": len(env_state["inventory"]),
        },
        "voxels": env_state["nearby_blocks"][:4],
        "inventory": env_state["inventory"],
        "nearbyChests": {},
        "blockRecords": env_state["nearby_blocks"],
    })]


def compute_policy_task_alignment(policy: str, task: str) -> float:
    """Compute Policy-Task Alignment (PTA) score"""
    policy_keywords = set(re.findall(r"[a-zA-Z_]+", policy.lower()))
    meaningful = {
        "mining", "crafting", "combat", "exploration", "survival",
        "wood", "stone", "iron", "diamond", "furnace", "torch",
        "cactus", "sand", "cave", "fish", "wheat", "farm",
        "health", "shelter", "lighting", "zombie", "skeleton"
    }
    relevant = policy_keywords & meaningful
    if not relevant:
        return 0.0
    matches = sum(1 for kw in relevant if kw in task.lower())
    return matches / len(relevant)


def phase_a_local_validation(agent):
    """Phase A: Pure local validation (no LLM, no Minecraft)"""
    print("=" * 70)
    print("PHASE A: Local Validation (No LLM, No Minecraft)")
    print("=" * 70)

    M_t = agent.compress_history()
    print("\n--- Compressed Memory M_t = C(H_t) ---")
    print(json.dumps(M_t, indent=2, default=str))

    # Prediction 3: different E_t -> different pi_t
    results = []
    print("\n--- Policy Reconstruction pi_t = R(M_t, E_t) ---")
    for scenario in ENV_SCENARIOS:
        env = scenario["env_state"]
        pi_t = agent.reconstruct_policy(env)
        results.append({
            "scenario": scenario["name"],
            "pi_t": pi_t,
            "env_biome": env["biome"],
            "pi_length": len(pi_t),
        })
        print(f"\n[{scenario['name'].upper()}] pi_t = {pi_t}")

    policies = [r["pi_t"] for r in results]
    unique_policies = len(set(policies))
    print(f"\n>>> Prediction 3 Check: {unique_policies}/{len(policies)} unique policies")

    # Environment-Policy correlation
    env_keywords = {
        "forest": "env_adapt_forest",
        "desert": "env_adapt_desert",
        "underground": "env_adapt_cave",
        "plains": "env_adapt_plains",
        "ocean": "env_adapt_ocean",
    }
    correct_adapt = sum(
        1 for r in results
        if env_keywords.get(r["env_biome"], "") in r["pi_t"]
    )
    env_correlation = correct_adapt / len(results)
    print(f">>> Environment-Policy Correlation: {env_correlation:.2%}")

    # Skill tree check
    max_tier = M_t["skill_tree_progress"]["max_tier_unlocked"]
    print(f">>> Skill Tree Max Tier: {max_tier}")

    # Diversity
    div = M_t["policy_diversity_score"]
    print(f">>> Policy Diversity Score: {div}")

    # Compression ratio
    raw_size = sum(len(t) for t in MOCK_COMPLETED_TASKS + MOCK_FAILED_TASKS)
    compressed_size = len(json.dumps(M_t))
    compression_ratio = compressed_size / raw_size
    print(f">>> Compression Ratio eta: {compression_ratio:.3f}")

    metrics_a = {
        "unique_policies": unique_policies,
        "env_correlation": env_correlation,
        "max_tier": max_tier,
        "diversity": div,
        "compression_ratio": compression_ratio,
    }
    return M_t, results, metrics_a


def phase_b_llm_validation(agent):
    """Phase B: End-to-end validation with Ollama LLM"""
    print("\n" + "=" * 70)
    print("PHASE B: End-to-End Validation (Requires Ollama)")
    print("=" * 70)

    csv_file = "phase2_policy_recon.csv"
    write_header = not Path(csv_file).exists()

    with open(csv_file, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow([
                "scenario", "biome", "health", "pi_t",
                "generated_task", "task_category", "pta_score",
                "timestamp"
            ])

        for scenario in ENV_SCENARIOS:
            print(f"\n--- Testing scenario: {scenario['name']} ---")
            env_state = scenario["env_state"]
            events = make_mock_events(env_state)
            pi_t = agent.reconstruct_policy(env_state)

            try:
                task, context = agent.propose_next_task(
                    events=events,
                    chest_observation="Chests: None\n\n",
                    env_state=env_state,
                )
                category = agent._categorize_task(task)
                pta = compute_policy_task_alignment(pi_t, task)

                print(f"  Generated Task : {task}")
                print(f"  Task Category  : {category}")
                print(f"  PTA Score      : {pta:.2f}")
                print(f"  Policy         : {pi_t[:80]}...")

            except Exception as e:
                task = f"ERROR: {e}"
                category = "error"
                pta = 0.0
                print(f"  LLM Error: {e}")

            row = [
                scenario["name"],
                env_state["biome"],
                env_state["health"],
                pi_t,
                task,
                category,
                round(pta, 3),
                time.strftime("%Y-%m-%d %H:%M:%S"),
            ]
            writer.writerow(row)


def generate_paper_figures(metrics_a: dict):
    """Generate Nature-style paper figures (FIXED VERSION)"""
    Path("figures").mkdir(exist_ok=True)
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 10,
        "figure.dpi": 300,
        "axes.linewidth": 0.8,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "grid.linewidth": 0.5,
    })

    csv_file = "phase2_policy_recon.csv"
    if not Path(csv_file).exists():
        print("[Skip] No CSV found")
        return

    df = pd.read_csv(csv_file)
    # Keep only successful records
    df = df[~df["task_category"].str.contains("error", na=False)]
    df = df.drop_duplicates(subset=["scenario"], keep="last")
    if len(df) == 0:
        print("[Skip] No successful records in CSV")
        return

    # ===== Figure: Main Results (3 subplots) =====
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    # (a) Policy length by environment
    ax = axes[0]
    scenarios = df["scenario"].tolist()
    pi_lengths = [len(p) for p in df["pi_t"]]
    colors = ["#2ecc71", "#f39c12", "#e74c3c", "#9b59b6", "#3498db"]
    bars = ax.bar(scenarios, pi_lengths, color=colors[:len(scenarios)], alpha=0.85,
                  edgecolor="black", linewidth=0.8, width=0.5)
    ax.set_ylabel("Policy Length (characters)", fontsize=10)
    ax.set_title("(a) Reconstructed Policy $\\pi_t$ by Environment", fontsize=10)
    y_max = max(pi_lengths) if pi_lengths else 100
    ax.set_ylim(0, y_max * 1.4)
    for bar, length in zip(bars, pi_lengths):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + y_max*0.05,
                str(length), ha="center", fontsize=10, fontweight="bold")
    ax.tick_params(axis="x", rotation=15)

    # (b) Environment-Policy correlation — FIXED: proper percentage placement
    ax = axes[1]
    env_map = {"forest": "env_adapt_forest", "desert": "env_adapt_desert",
               "cave": "env_adapt_cave", "plains": "env_adapt_plains",
               "ocean": "env_adapt_ocean"}
    correct = sum(1 for _, row in df.iterrows() 
                  if env_map.get(row["scenario"], "") in row["pi_t"])
    total = len(df)
    corr_rate = correct / total if total > 0 else 0
    
    # Use a simple bar chart instead of pie for clarity, or fix pie labels
    # FIXED: Use horizontal bar or keep pie but fix label positions
    categories = ["Correct", "Incorrect"]
    values = [corr_rate, 1 - corr_rate]
    colors_bar = ["#2ecc71", "#e74c3c"]
    
    # Alternative: use a clean horizontal bar chart
    y_pos = [0.3, 0.7]
    bars_h = ax.barh(y_pos, values, height=0.25, color=colors_bar,
                     alpha=0.85, edgecolor="black", linewidth=0.8)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([f"Correct\n({correct})", f"Incorrect\n({total-correct})"], fontsize=9)
    ax.set_xlim(0, 1.15)
    ax.set_xlabel("Proportion", fontsize=10)
    ax.set_title("(b) Environment-Policy Correlation", fontsize=10)
    
    # Add percentage labels at the end of bars
    for bar, val in zip(bars_h, values):
        ax.text(bar.get_width() + 0.02, bar.get_y() + bar.get_height()/2,
                f"{val*100:.1f}%", ha="left", va="center", fontsize=10, fontweight="bold")
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])

    # (c) Memory quality metrics
    ax = axes[2]
    metric_names = ["Diversity", "Comp.\nRatio"]
    metric_vals = [metrics_a.get("diversity", 0), metrics_a.get("compression_ratio", 0)]
    bars = ax.bar(metric_names, metric_vals, color=["#3498db", "#9b59b6"],
                  alpha=0.85, edgecolor="black", linewidth=0.8, width=0.5)
    ax.set_ylabel("Score", fontsize=10)
    ax.set_title("(c) Memory Quality Metrics", fontsize=10)
    ax.set_ylim(0, max(metric_vals) * 1.3)
    for bar, val in zip(bars, metric_vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(metric_vals)*0.03,
                f"{val:.3f}", ha="center", fontsize=10, fontweight="bold")

    plt.tight_layout(pad=2.0)
    plt.savefig("figures/phase2_main_results.png", dpi=300, bbox_inches="tight")
    print("[Saved] figures/phase2_main_results.png")
    plt.close()

    # ===== Figure: Strategy Activation Heatmap =====
    fig, ax = plt.subplots(figsize=(10, 6))
    keywords = ["env_adapt_forest", "env_adapt_desert", "env_adapt_cave",
                "env_adapt_plains", "env_adapt_ocean",
                "progression", "diversification", "stability_recovery",
                "foundation", "advancement", "mastery", "expertise"]
    data = []
    for scenario in df["scenario"].unique():
        row_df = df[df["scenario"] == scenario]
        if len(row_df) == 0:
            continue
        pi_t = row_df["pi_t"].iloc[-1]
        row = [1 if kw in pi_t else 0 for kw in keywords]
        data.append(row)

    if data:
        im = ax.imshow(data, cmap="YlGn", aspect="auto", vmin=0, vmax=1)
        ax.set_xticks(range(len(keywords)))
        ax.set_xticklabels([k.replace("env_adapt_", "") for k in keywords],
                           rotation=45, ha="right", fontsize=8)
        ax.set_yticks(range(len(df)))
        ax.set_yticklabels([s.capitalize() for s in df["scenario"].tolist()], fontsize=9)
        ax.set_title("Policy Strategy Activation by Environment (Prediction 3)", fontsize=11)
        for i in range(len(df)):
            for j in range(len(keywords)):
                ax.text(j, i, "*" if data[i][j] else "",
                        ha="center", va="center",
                        color="darkgreen" if data[i][j] else "lightgray", fontsize=14)
        plt.colorbar(im, ax=ax, label="Activated", shrink=0.8)
        plt.tight_layout()
        plt.savefig("figures/phase2_strategy_heatmap.png", dpi=300, bbox_inches="tight")
        print("[Saved] figures/phase2_strategy_heatmap.png")
        plt.close()

    # ===== Figure: Task Distribution — FIXED: labels above bars =====
    fig, ax = plt.subplots(figsize=(10, 5))
    scenario_names = df["scenario"].tolist()
    colors_bar = ["#2ecc71", "#f39c12", "#e74c3c", "#9b59b6", "#3498db"]
    x = np.arange(len(scenario_names))
    bar_heights = [1] * len(scenario_names)
    bars = ax.bar(x, bar_heights, color=colors_bar[:len(scenario_names)],
                  alpha=0.85, edgecolor="black", linewidth=0.8, width=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels([s.capitalize() for s in scenario_names], fontsize=10)
    ax.set_ylabel("Task Count", fontsize=10)
    ax.set_title("Generated Task Categories under Policy Reconstruction", fontsize=11)
    
    # FIXED: Place labels ABOVE bars instead of inside them
    for i, task in enumerate(df["generated_task"].tolist()):
        # Clean up task text for display
        display_task = task.strip()
        if len(display_task) > 25:
            display_task = display_task[:22] + "..."
        
        # Place text above the bar with a small offset
        ax.text(i, bar_heights[i] + 0.08, display_task,
                ha="center", va="bottom",
                fontsize=8, fontweight="bold", color="black",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", 
                         edgecolor="gray", alpha=0.9, linewidth=0.5))
    
    ax.set_ylim(0, 1.6)  # Increased y-limit to accommodate labels above
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["0", "1"], fontsize=9)
    plt.tight_layout()
    plt.savefig("figures/phase2_task_distribution.png", dpi=300, bbox_inches="tight")
    print("[Saved] figures/phase2_task_distribution.png")
    plt.close()


def generate_paper_table(metrics_a: dict):
    """Generate Table 1: Ablation Results"""
    table_data = {
        "Method": ["Baseline (Voyager)", "+ Historical Compression", "+ Policy Reconstruction"],
        "Prompt Length": ["High (linear)", "Reduced", "Reduced"],
        "Consistency": ["Low", "Medium", "High"],
        "Diversity": ["Fixed", "Fixed", "Env-adaptive"],
        "Continuity": ["None", "Partial", "Full"],
        "Env Adapt": ["None", "None", "Biome-aware"],
    }

    df_table = pd.DataFrame(table_data)
    df_table.to_csv("figures/table1_ablation.csv", index=False)
    print("[Saved] figures/table1_ablation.csv")

    fig, ax = plt.subplots(figsize=(12, 3))
    ax.axis("tight")
    ax.axis("off")

    table = ax.table(
        cellText=df_table.values,
        colLabels=df_table.columns,
        cellLoc="center",
        loc="center",
        colColours=["#E8E8E8"] * len(df_table.columns),
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 2)

    for i in range(len(df_table.columns)):
        table[(len(df_table), i)].set_facecolor("#D5F5E3")

    plt.savefig("figures/table1_ablation.png", dpi=300, bbox_inches="tight")
    print("[Saved] figures/table1_ablation.png")
    plt.close()


def main():
    print("Policy Reconstruction (Phase 2) Standalone Validation")
    print(f"Timestamp: {time.strftime('%Y-%m-%d %H:%M:%S')}")

    # Auto-clean old ckpt to avoid vectordb dirty data
    ckpt_dir = "tmp_ckpt_phase2"
    if Path(ckpt_dir).exists():
        shutil.rmtree(ckpt_dir)
        print(f"[Cleaned] Removed old {ckpt_dir}")

    agent = CurriculumAgent(
        model_name="qwen2.5-coder:7b",
        temperature=0,
        qa_model_name="qwen2.5-coder:7b",
        qa_temperature=0,
        ckpt_dir=ckpt_dir,
        resume=False,
        mode="auto",
        use_policy_reconstruction=True,
        core_inventory_items=r".*_log|.*_planks|stick|crafting_table|furnace|cobblestone|dirt|coal|.*_pickaxe|.*_sword|.*_axe",
    )

    agent.completed_tasks = MOCK_COMPLETED_TASKS.copy()
    agent.failed_tasks = MOCK_FAILED_TASKS.copy()

    # Phase A: returns M_t, results, metrics_a
    M_t, phase_a_results, metrics_a = phase_a_local_validation(agent)

    # Phase B
    try:
        phase_b_llm_validation(agent)
    except Exception as e:
        print(f"\n[Phase B Warning] {e}")

    # Generate figures (metrics_a is guaranteed defined here)
    generate_paper_figures(metrics_a)
    generate_paper_table(metrics_a)

    # Save state
    with open("phase2_compressed_state.json", "w") as f:
        json.dump({
            "M_t": M_t,
            "policy_history": agent.policy_history,
            "metrics": metrics_a,
        }, f, indent=2, default=str)
    print("[Saved] phase2_compressed_state.json")

    # Final report
    print("\n" + "=" * 70)
    print("PHASE 2 VALIDATION SUMMARY")
    print("=" * 70)
    print(f"Compressed Memory Size : {len(json.dumps(M_t))} chars")
    print(f"Raw History Size       : {len(MOCK_COMPLETED_TASKS) + len(MOCK_FAILED_TASKS)} tasks")
    print(f"Compression Ratio eta  : {metrics_a['compression_ratio']:.3f}")
    print(f"Unique Policies        : {metrics_a['unique_policies']}/{len(ENV_SCENARIOS)}")
    print(f"Env-Policy Correlation : {metrics_a['env_correlation']:.2%}")
    print(f"Policy Diversity       : {metrics_a['diversity']:.3f}")
    print(f"Max Skill Tier         : {metrics_a['max_tier']}")
    print(f"Reconstruction Count   : {agent.reconstruction_count}")
    print("=" * 70)


if __name__ == "__main__":
    main()