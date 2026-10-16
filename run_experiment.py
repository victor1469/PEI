#!/usr/bin/env python3
"""
PEI Phase 3 Experiment Runner
运行第三个创新点（Complexity Regulation）的消融实验

用法（在项目根目录 ~/Voyager/ 下执行）:
    cd ~/Voyager
    python run_experiment.py --mode with_reg --iterations 60 --model qwen
    python run_experiment.py --mode without_reg --iterations 60 --model qwen
    python run_experiment.py --mode both --iterations 60 --model qwen
    python run_experiment.py --analyze --ckpt_dir ckpt_with_reg
"""

import argparse
import os
import sys
import time
import json
from datetime import datetime

# 确保项目根目录在路径中（当前在 ~/Voyager/ 下执行）
# 不需要手动加路径，因为当前目录已经在 sys.path 中
# 但如果从其他目录执行，需要确保 Voyager 包可导入
project_root = os.path.dirname(os.path.abspath(__file__))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from voyager import Voyager


def run_with_regulation(args):
    """
    实验组: Baseline + Historical Compression + Policy Reconstruction + Complexity Regulation
    """
    print("=" * 70)
    print("EXPERIMENT: With Complexity Regulation (Phase 3)")
    print("=" * 70)

    ckpt_dir = args.ckpt_dir or f"ckpt_with_reg_{datetime.now().strftime('%Y%m%d_%H%M%S')}" 

    # 创建实验配置记录
    config = {
        "experiment": "with_complexity_regulation",
        "timestamp": datetime.now().isoformat(),
        "model": args.model,
        "max_iterations": args.iterations,
        "complexity_regulation": {
            "enabled": True,
            "alpha": 1.0,
            "beta": 0.5,
            "tau": 0.3,
            "lambda_mi": 0.5,
        }
    }
    os.makedirs(ckpt_dir, exist_ok=True)
    with open(f"{ckpt_dir}/experiment_config.json", "w") as f:
        json.dump(config, f, indent=2)

    # 初始化Voyager (使用mock环境，无需Minecraft)
    voyager = Voyager(
        openai_api_key="dummy_key_for_mock",  # mock环境不需要真实API key
        ckpt_dir=ckpt_dir,
        max_iterations=args.iterations,
        use_mock_env=True,  # 使用mock环境
        action_agent_model_name=args.model,
        curriculum_agent_model_name=args.model,
        critic_agent_model_name=args.model,
        action_agent_temperature=0,  # 初始值，会被ComplexityRegulator覆盖
    )

    # 确保ComplexityRegulation启用
    voyager.complexity_regulator.enable_regulation = True
    print(f"\033[36m[Config] Complexity Regulation: ENABLED\033[0m")
    print(f"\033[36m[Config] alpha={voyager.complexity_regulator.alpha}, "
          f"beta={voyager.complexity_regulator.beta}, "
          f"tau={voyager.complexity_regulator.tau}\033[0m")

    # 运行学习循环
    print(f"\n\033[32mStarting experiment: {args.iterations} iterations\033[0m\n")
    start_time = time.time()

    try:
        result = voyager.learn(reset_env=True)
    except KeyboardInterrupt:
        print("\n\033[33mExperiment interrupted by user\033[0m")
        result = {
            "completed_tasks": voyager.curriculum_agent.completed_tasks,
            "failed_tasks": voyager.curriculum_agent.failed_tasks,
            "skills": voyager.skill_manager.skills,
        }
    except Exception as e:
        print(f"\n\033[41mExperiment error: {e}\033[0m")
        raise

    elapsed = time.time() - start_time

    # 保存最终结果
    result["experiment_time_seconds"] = elapsed
    result["total_iterations"] = voyager.recorder.iteration

    # 添加复杂度调节摘要
    complexity_summary = voyager.complexity_regulator.get_summary()
    result["complexity_regulation_summary"] = complexity_summary

    with open(f"{ckpt_dir}/experiment_result.json", "w") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    # 打印摘要
    print("\n" + "=" * 70)
    print("EXPERIMENT COMPLETE")
    print("=" * 70)
    print(f"Checkpoint dir: {ckpt_dir}")
    print(f"Total time: {elapsed:.1f}s")
    print(f"Completed tasks: {len(result['completed_tasks'])}")
    print(f"Failed tasks: {len(result['failed_tasks'])}")
    print(f"Skills learned: {len(result['skills'])}")
    print(f"Final complexity: {complexity_summary['final_complexity']:.3f}")
    print(f"Final stability: {complexity_summary['final_stability']:.3f}")
    print(f"Unique biomes visited: {complexity_summary['unique_biomes']}")
    print(f"Unique items discovered: {complexity_summary['unique_items']}")
    print("=" * 70)

    return ckpt_dir


def run_without_regulation(args):
    """
    对照组: Baseline + Historical Compression + Policy Reconstruction (无Complexity Regulation)
    """
    print("=" * 70)
    print("EXPERIMENT: Without Complexity Regulation (Control Group)")
    print("=" * 70)

    ckpt_dir = args.ckpt_dir or f"ckpt_without_reg_{datetime.now().strftime('%Y%m%d_%H%M%S')}" 

    config = {
        "experiment": "without_complexity_regulation",
        "timestamp": datetime.now().isoformat(),
        "model": args.model,
        "max_iterations": args.iterations,
        "complexity_regulation": {"enabled": False}
    }
    os.makedirs(ckpt_dir, exist_ok=True)
    with open(f"{ckpt_dir}/experiment_config.json", "w") as f:
        json.dump(config, f, indent=2)

    voyager = Voyager(
        openai_api_key="dummy_key_for_mock",
        ckpt_dir=ckpt_dir,
        max_iterations=args.iterations,
        use_mock_env=True,
        action_agent_model_name=args.model,
        curriculum_agent_model_name=args.model,
        critic_agent_model_name=args.model,
        action_agent_temperature=0,
    )

    # 禁用ComplexityRegulation
    voyager.complexity_regulator.enable_regulation = False
    print(f"\033[36m[Config] Complexity Regulation: DISABLED\033[0m")

    print(f"\n\033[32mStarting control experiment: {args.iterations} iterations\033[0m\n")
    start_time = time.time()

    try:
        result = voyager.learn(reset_env=True)
    except KeyboardInterrupt:
        print("\n\033[33mExperiment interrupted by user\033[0m")
        result = {
            "completed_tasks": voyager.curriculum_agent.completed_tasks,
            "failed_tasks": voyager.curriculum_agent.failed_tasks,
            "skills": voyager.skill_manager.skills,
        }

    elapsed = time.time() - start_time
    result["experiment_time_seconds"] = elapsed
    result["total_iterations"] = voyager.recorder.iteration

    with open(f"{ckpt_dir}/experiment_result.json", "w") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 70)
    print("CONTROL EXPERIMENT COMPLETE")
    print("=" * 70)
    print(f"Checkpoint dir: {ckpt_dir}")
    print(f"Total time: {elapsed:.1f}s")
    print(f"Completed tasks: {len(result['completed_tasks'])}")
    print(f"Failed tasks: {len(result['failed_tasks'])}")
    print(f"Skills learned: {len(result['skills'])}")
    print("=" * 70)

    return ckpt_dir


def run_both_experiments(args):
    """自动运行两组实验并生成对比图表"""
    print("\n" + "=" * 70)
    print("RUNNING BOTH EXPERIMENTS (Full Ablation Study)")
    print("=" * 70 + "\n")

    # 运行实验组
    args.mode = "with_reg"
    with_reg_dir = run_with_regulation(args)

    print("\n" + "-" * 70)
    print("Waiting 2 seconds before control experiment...")
    print("-" * 70 + "\n")
    time.sleep(2)

    # 运行对照组
    args.mode = "without_reg"
    without_reg_dir = run_without_regulation(args)

    # 生成对比图表
    print("\n" + "=" * 70)
    print("GENERATING COMPARISON FIGURES")
    print("=" * 70)

    from complexity_experiment import plot_ablation_comparison
    comparison_dir = f"comparison_{datetime.now().strftime('%Y%m%d_%H%M%S')}" 
    os.makedirs(comparison_dir, exist_ok=True)

    plot_ablation_comparison(
        with_reg_dir=with_reg_dir,
        without_reg_dir=without_reg_dir,
        save_path=f"{comparison_dir}/fig5_ablation_comparison.png"
    )

    # 同时生成实验组的详细图表
    from complexity_experiment import generate_all_figures
    generate_all_figures(with_reg_dir, output_dir=f"{comparison_dir}/with_reg_figures")

    print(f"\n\033[32mAll comparison figures saved to: {comparison_dir}/\033[0m")
    print(f"  - {comparison_dir}/fig5_ablation_comparison.png")
    print(f"  - {comparison_dir}/with_reg_figures/")

    return with_reg_dir, without_reg_dir


def analyze_existing(args):
    """分析已有的实验数据"""
    ckpt_dir = args.ckpt_dir
    if not ckpt_dir or not os.path.exists(ckpt_dir):
        print(f"\033[41mError: Checkpoint directory not found: {ckpt_dir}\033[0m")
        sys.exit(1)

    print(f"\nAnalyzing: {ckpt_dir}")

    from complexity_experiment import generate_all_figures
    output_dir = args.output_dir or f"figures_{os.path.basename(ckpt_dir)}"
    generate_all_figures(ckpt_dir, output_dir=output_dir)

    # 打印摘要
    result_file = f"{ckpt_dir}/experiment_result.json"
    if os.path.exists(result_file):
        with open(result_file, "r") as f:
            result = json.load(f)
        print("\n" + "=" * 50)
        print("EXPERIMENT SUMMARY")
        print("=" * 50)
        print(f"Completed: {len(result.get('completed_tasks', []))}")
        print(f"Failed: {len(result.get('failed_tasks', []))}")
        print(f"Skills: {len(result.get('skills', {}))}")
        if 'complexity_regulation_summary' in result:
            summary = result['complexity_regulation_summary']
            print(f"Avg Complexity: {summary.get('avg_complexity', 0):.3f}")
            print(f"Avg Stability: {summary.get('avg_stability', 0):.3f}")
            print(f"Final Complexity: {summary.get('final_complexity', 0):.3f}")
            print(f"Final Stability: {summary.get('final_stability', 0):.3f}")


def main():
    parser = argparse.ArgumentParser(
        description="PEI Phase 3: Complexity Regulation Experiment Runner",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例（在项目根目录 ~/Voyager/ 下执行）:
  cd ~/Voyager

  # 运行实验组 (启用Complexity Regulation)
  python run_experiment.py --mode with_reg --iterations 60 --model qwen

  # 运行对照组 (禁用Complexity Regulation)
  python run_experiment.py --mode without_reg --iterations 60 --model qwen

  # 自动运行两组实验并对比
  python run_experiment.py --mode both --iterations 60 --model qwen

  # 分析已有实验数据
  python run_experiment.py --analyze --ckpt_dir ckpt_with_reg_20260903_120000

  # 使用自定义checkpoint目录
  python run_experiment.py --mode with_reg --ckpt_dir my_experiment --iterations 100
        """
    )

    parser.add_argument("--mode", choices=["with_reg", "without_reg", "both"], 
                       default="with_reg",
                       help="实验模式: with_reg=启用调节, without_reg=禁用调节, both=两组都跑")
    parser.add_argument("--iterations", type=int, default=60,
                       help="最大迭代次数 (默认60)")
    parser.add_argument("--model", type=str, default="qwen",
                       help="模型名称 (默认qwen)")
    parser.add_argument("--ckpt_dir", type=str, default=None,
                       help="自定义checkpoint目录 (默认自动生成)")
    parser.add_argument("--analyze", action="store_true",
                       help="分析已有实验数据而非运行新实验")
    parser.add_argument("--output_dir", type=str, default=None,
                       help="图表输出目录")

    args = parser.parse_args()

    if args.analyze:
        analyze_existing(args)
    elif args.mode == "with_reg":
        run_with_regulation(args)
    elif args.mode == "without_reg":
        run_without_regulation(args)
    elif args.mode == "both":
        run_both_experiments(args)


if __name__ == "__main__":
    main()