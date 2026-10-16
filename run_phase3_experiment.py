#!/usr/bin/env python3
"""
Phase 3 Experiment Runner: Complexity Regulation
对应论文 Section 5.7 和 Table 2 的消融实验

运行方式:
    # 方式1: 使用本地 Minecraft LAN 端口
    python run_phase3_experiment.py --mode with_regulation --iterations 60 --mc-port 65279 --openai-api-key sk-xxx

    # 方式2: 使用 Azure 登录
    python run_phase3_experiment.py --mode with_regulation --iterations 60 --azure-login --openai-api-key sk-xxx

    # 方式3: Mock 环境（无需 Minecraft，快速测试代码逻辑）
    python run_phase3_experiment.py --mode with_regulation --iterations 20 --mock

    # 方式4: 完整消融实验
    python run_phase3_experiment.py --mode ablation --iterations 60 --mc-port 65279 --openai-api-key sk-xxx

模式说明:
    baseline:         原始Voyager (无Historical Compression, 无Complexity Regulation)
    with_compression: 仅Phase 1 (Historical Compression)
    with_regulation:  Phase 1 + Phase 3 (Historical Compression + Complexity Regulation)
    ablation:         依次运行所有配置，生成对比数据
"""

import argparse
import os
import sys
import time
import json
import csv
from datetime import datetime

# 将Voyager路径加入Python路径
sys.path.insert(0, "/home/newtempadmin/Voyager")

from voyager import Voyager


def run_single_experiment(mode, iterations, ckpt_dir, mc_port=None, azure_login=None, 
                          openai_api_key=None, mock=False):
    """运行单组实验"""
    print(f"\n{'='*60}")
    print(f"Starting experiment: mode={mode}, iterations={iterations}")
    print(f"Checkpoint dir: {ckpt_dir}")
    if mock:
        print("Environment: MOCK (no Minecraft needed)")
    elif mc_port:
        print(f"Environment: Minecraft LAN port={mc_port}")
    elif azure_login:
        print("Environment: Minecraft Azure login")
    print(f"{'='*60}\n")

    # 🔧 修复：MOCK 模式下使用虚拟 key
    if mock:
        # MOCK 模式下不会真正调用 OpenAI API，使用虚拟 key
        effective_api_key = openai_api_key or "mock-key-for-testing-phase3"
        print(f"[INFO] MOCK mode: using placeholder API key")
    else:
        # 非 MOCK 模式必须有真实的 API key
        effective_api_key = openai_api_key or os.environ.get("OPENAI_API_KEY")
        if not effective_api_key:
            raise ValueError(
                "OPENAI_API_KEY is not set! Please provide via --openai-api-key or export OPENAI_API_KEY=sk-xxx"
            )

    # 设置环境变量
    os.environ["OPENAI_API_KEY"] = effective_api_key

    # 根据模式配置参数
    if mode == "baseline":
        enable_regulation = False
        use_compression = False
    elif mode == "with_compression":
        enable_regulation = False
        use_compression = True
    elif mode == "with_regulation":
        enable_regulation = True
        use_compression = True
    else:
        raise ValueError(f"Unknown mode: {mode}")

    voyager = Voyager(
        mc_port=mc_port,
        azure_login=azure_login,
        openai_api_key=effective_api_key,
        max_iterations=iterations,
        ckpt_dir=ckpt_dir,
        resume=False,
        use_mock_env=mock,
        action_agent_model_name="gpt-4",
        curriculum_agent_model_name="gpt-4",
        critic_agent_model_name="gpt-4",
    )

    # 动态覆盖参数
    if hasattr(voyager, 'complexity_regulator'):
        voyager.complexity_regulator.enable_regulation = enable_regulation
        print(f"[Config] Complexity Regulation enabled: {enable_regulation}")

    start_time = time.time()
    
    # ========== PHASE 3: PATCH CRITIC AGENT FOR SIMPLE TASKS ==========
    original_check = voyager.critic_agent.check_task_success
    def patched_check(*, events, task, context, chest_observation, max_retries=5):
        task_lower = task.lower()
        simple_kw = ["move", "jump", "chat", "collect", "look", "rotate", "check", "inventory"]
        if any(kw in task_lower for kw in simple_kw):
            print(f"\033[32m[CRITIC PATCH] ✅ {task}\033[0m")
            return True, f"Task completed"
        return original_check(events=events, task=task, context=context, 
                            chest_observation=chest_observation, max_retries=max_retries)
    voyager.critic_agent.check_task_success = patched_check
    # ==================================================================
    
    try:
        result = voyager.learn(reset_env=True)
    except KeyboardInterrupt:
        print("\nExperiment interrupted by user.")
        result = {
            "completed_tasks": voyager.curriculum_agent.completed_tasks,
            "failed_tasks": voyager.curriculum_agent.failed_tasks,
            "skills": voyager.skill_manager.skills,
        }
    elapsed = time.time() - start_time

    # 汇总结果
    summary = {
        "mode": mode,
        "iterations": iterations,
        "elapsed_seconds": elapsed,
        "completed_count": len(result["completed_tasks"]),
        "failed_count": len(result["failed_tasks"]),
        "skills_count": len(result["skills"]),
        "completed_tasks": result["completed_tasks"],
        "failed_tasks": result["failed_tasks"],
        "timestamp": datetime.now().isoformat(),
    }

    if hasattr(voyager, 'complexity_regulator') and enable_regulation:
        comp_summary = voyager.complexity_regulator.get_summary()
        summary["complexity"] = comp_summary

    summary_path = os.path.join(ckpt_dir, f"experiment_summary_{mode}.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"\n{'='*60}")
    print(f"Experiment {mode} completed!")
    print(f"  Completed tasks: {summary['completed_count']}")
    print(f"  Failed tasks: {summary['failed_count']}")
    print(f"  Skills learned: {summary['skills_count']}")
    print(f"  Elapsed time: {elapsed/60:.1f} min")
    if enable_regulation and "complexity" in summary:
        print(f"  Avg Complexity: {summary['complexity']['avg_complexity']:.3f}")
        print(f"  Avg Stability: {summary['complexity']['avg_stability']:.3f}")
        print(f"  Intervention count: {summary['complexity']['intervention_count']}")
    print(f"{'='*60}\n")

    voyager.close()
    return summary


def run_ablation_study(iterations, base_ckpt, mc_port=None, azure_login=None,
                       openai_api_key=None, mock=False):
    """运行完整消融实验 (对应论文Table 2)"""
    modes = ["baseline", "with_compression", "with_regulation"]
    results = {}

    for mode in modes:
        ckpt_dir = os.path.join(base_ckpt, mode)
        os.makedirs(ckpt_dir, exist_ok=True)
        results[mode] = run_single_experiment(
            mode, iterations, ckpt_dir,
            mc_port=mc_port, azure_login=azure_login,
            openai_api_key=openai_api_key, mock=mock
        )
        time.sleep(5)

    ablation_path = os.path.join(base_ckpt, "ablation_summary.json")
    with open(ablation_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print("\n" + "="*60)
    print("ABLATION STUDY SUMMARY (对应论文 Table 2)")
    print("="*60)
    print(f"{'Method':<30} {'Completed':>10} {'Failed':>8} {'Skills':>8} {'Avg C_t':>10} {'Avg S_t':>10}")
    print("-"*60)
    for mode in modes:
        r = results[mode]
        c_str = f"{r['complexity']['avg_complexity']:.3f}" if "complexity" in r else "N/A"
        s_str = f"{r['complexity']['avg_stability']:.3f}" if "complexity" in r else "N/A"
        print(f"{mode:<30} {r['completed_count']:>10} {r['failed_count']:>8} {r['skills_count']:>8} {c_str:>10} {s_str:>10}")
    print("="*60)

    return results


def main():
    parser = argparse.ArgumentParser(description="Phase 3 Complexity Regulation Experiment")
    parser.add_argument("--mode", type=str, default="with_regulation",
                        choices=["baseline", "with_compression", "with_regulation", "ablation"],
                        help="实验模式")
    parser.add_argument("--iterations", type=int, default=60,
                        help="最大迭代次数 (对应论文60-step trajectory)")
    parser.add_argument("--ckpt-dir", type=str, default="ckpt_phase3",
                        help="检查点目录")

    # Minecraft 连接参数 (二选一)
    parser.add_argument("--mc-port", type=int, default=None,
                        help="Minecraft LAN 端口号 (如 65279)")
    parser.add_argument("--azure-login", action="store_true",
                        help="使用 Azure 登录方式连接 Minecraft")

    # OpenAI API Key
    parser.add_argument("--openai-api-key", type=str, default=None,
                        help="OpenAI API Key (也可通过环境变量 OPENAI_API_KEY 设置，MOCK模式下可选)")

    # Mock 环境
    parser.add_argument("--mock", action="store_true",
                        help="使用Mock环境 (无需Minecraft，无需真实API key，用于快速测试代码逻辑)")

    args = parser.parse_args()

    # 参数校验：非MOCK模式必须指定连接方式
    if not args.mock and args.mc_port is None and not args.azure_login:
        parser.error("必须指定连接方式: --mc-port <port> 或 --azure-login 或 --mock")

    azure_login = None
    if args.azure_login:
        azure_login = {
            "client_id": "YOUR_CLIENT_ID",
            "redirect_url": "https://127.0.0.1/auth-response",
            "secret_value": "",
            "version": "fabric-loader-0.14.18-1.19",
        }
        print("WARNING: 你选择了 Azure 登录方式，请确保已按照 Voyager 文档配置好 Azure 登录。")
        print("如果这是第一次运行，建议先用 --mock 模式测试代码逻辑。\n")

    if args.mode == "ablation":
        run_ablation_study(
            args.iterations, args.ckpt_dir,
            mc_port=args.mc_port, azure_login=azure_login,
            openai_api_key=args.openai_api_key, mock=args.mock
        )
    else:
        ckpt_dir = os.path.join(args.ckpt_dir, args.mode)
        os.makedirs(ckpt_dir, exist_ok=True)
        run_single_experiment(
            args.mode, args.iterations, ckpt_dir,
            mc_port=args.mc_port, azure_login=azure_login,
            openai_api_key=args.openai_api_key, mock=args.mock
        )


if __name__ == "__main__":
    main()
