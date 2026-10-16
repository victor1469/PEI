"""
Mock Reflexion 对比实验入口。
与 PEI / ReAct 使用完全相同的 Mock 环境、Curriculum、Critic、8 个指标。
运行方式：
    python run_mock_reflexion_comparison.py --max_iterations 60
"""

import os
import csv
import time
import argparse
import json
from datetime import datetime

from voyager.env.mock_env import MockVoyagerEnv
from voyager.agents.curriculum import CurriculumAgent
from voyager.agents.critic import CriticAgent
from voyager.agents.mock_reflexion_agent import MockReflexionAgent
import voyager.utils as U


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max_iterations", type=int, default=60)
    parser.add_argument("--ckpt_dir", type=str, default="ckpt_reflexion_comparison")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.makedirs(args.ckpt_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_csv = os.path.join(args.ckpt_dir, f"reflexion_metrics_{timestamp}.csv")

    # 1. 初始化（与 ReAct / PEI 完全对齐）
    env = MockVoyagerEnv(success_rate=0.72, max_steps_per_task=4, aim_test_mode=False)
    curriculum = CurriculumAgent(
        model_name="qwen2.5-coder:7b",
        temperature=0.1,
        ckpt_dir=args.ckpt_dir,
        resume=False,
        mode="auto",
        core_inventory_items=r".*_log|.*_planks|stick|crafting_table|.*_pickaxe|.*_sword|.*_axe|furnace|iron_ingot|gold_ingot|diamond",
    )
    critic = CriticAgent(
        model_name="qwen2.5-coder:7b",
        temperature=0.0,
        mode="auto",
    )
    reflexion_agent = MockReflexionAgent(
        model_name="qwen2.5-coder:7b",
        temperature=0.0,
        memory_size=3,
        ckpt_dir=args.ckpt_dir,
    )

    metrics = {
        "completed_tasks": [],
        "failed_tasks": [],
        "success_count": 0,
        "total_steps": 0,
        "stability_list": [],
        "compression_ratios": [],
        "skill_tiers": [],
        "intervention_count": 0,
    }

    with open(log_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "iteration", "task", "success", "steps",
            "S_t", "compression_ratio", "skill_tier",
            "completed_count", "failed_count", "timestamp"
        ])

    print(f"\n[Reflexion Comparison] Start | max_iterations={args.max_iterations}")
    print(f"[Reflexion Comparison] Log → {log_csv}\n")

    events = env.reset()
    last_events = events

    for it in range(1, args.max_iterations + 1):
        task, context = curriculum.propose_next_task(
            events=last_events,
            chest_observation="Chests: None\n\n",
        )
        print(f"\n{'='*60}")
        print(f"[Iter {it}] Task: {task}")
        print(f"{'='*60}")

        trajectory = ""
        success = False
        steps = 0
        max_retries = 4
        last_critique = ""

        for step in range(max_retries):
            steps += 1
            metrics["total_steps"] += 1

            result = reflexion_agent.generate_action(
                task=task,
                context=context,
                events=last_events,
                trajectory=trajectory,
            )
            print(f"[Thought] {result['thought'][:120]}...")
            print(f"[Action ] {result['exec_code'][:100]}...")

            try:
                events = env.step(result["exec_code"])
                last_events = events
            except Exception as e:
                print(f"[ENV ERROR] {e}")
                events = last_events

            success, critique = critic.check_task_success(
                events=events,
                task=task,
                context=context,
                chest_observation="Chests: None\n\n",
            )
            last_critique = critique
            print(f"[Critic] success={success} | {critique[:80]}")

            trajectory += (
                f"Thought {step+1}: {result['thought']}\n"
                f"Action {step+1}: {result['exec_code']}\n"
                f"Observation {step+1}: (env feedback)\n"
            )

            if success:
                break

            # ===== 原 Reflexion 核心：失败后生成 Self-Reflection 并写入 Memory =====
            if step < max_retries - 1:  # 最后一次失败不再反思
                reflection = reflexion_agent.generate_self_reflection(
                    task=task,
                    trajectory=trajectory,
                    critique=critique,
                )
                reflexion_agent.add_reflection(reflection)

        if success:
            metrics["success_count"] += 1
            metrics["completed_tasks"].append(task)
            curriculum.update_exploration_progress({"task": task, "success": True})
        else:
            metrics["failed_tasks"].append(task)
            curriculum.update_exploration_progress({"task": task, "success": False})

        S_t = 0.55 if success else 0.35
        metrics["stability_list"].append(S_t)
        metrics["compression_ratios"].append(1.0)

        tier = 0
        t_lower = task.lower()
        if any(x in t_lower for x in ["iron", "diamond"]):
            tier = 2 if "diamond" in t_lower else 1
        elif any(x in t_lower for x in ["stone", "cobble"]):
            tier = 1
        metrics["skill_tiers"].append(tier)

        with open(log_csv, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                it, task, int(success), steps,
                round(S_t, 4), 1.0, tier,
                len(metrics["completed_tasks"]),
                len(metrics["failed_tasks"]),
                time.strftime("%Y-%m-%d %H:%M:%S")
            ])

        print(f"[Summary] success={success} | completed={len(metrics['completed_tasks'])} | failed={len(metrics['failed_tasks'])}")

    summary = {
        "method": "Reflexion (Mock)",
        "task_success_rate": metrics["success_count"] / args.max_iterations,
        "completed_tasks": len(metrics["completed_tasks"]),
        "unique_skills": len(set(metrics["completed_tasks"])),
        "max_skill_tier": max(metrics["skill_tiers"]) if metrics["skill_tiers"] else 0,
        "avg_steps_per_task": metrics["total_steps"] / args.max_iterations,
        "avg_stability_S_t": sum(metrics["stability_list"]) / len(metrics["stability_list"]),
        "avg_compression_ratio": 1.0,
        "aim_intervention_rate": 0.0,
        "total_iterations": args.max_iterations,
    }

    summary_path = os.path.join(args.ckpt_dir, f"reflexion_summary_{timestamp}.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n" + "="*60)
    print("Reflexion Comparison Finished")
    print("="*60)
    for k, v in summary.items():
        print(f"  {k}: {v}")
    print(f"\nDetailed log: {log_csv}")
    print(f"Summary:     {summary_path}")


if __name__ == "__main__":
    main()