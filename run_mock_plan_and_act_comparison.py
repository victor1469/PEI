#!/usr/bin/env python
"""
运行 Mock Plan-and-Act 对比实验
用法：
    python run_mock_plan_and_act_comparison.py --max_iterations 60
"""

import argparse
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from voyager.env.mock_env import MockVoyagerEnv
from voyager.agents.mock_plan_and_act_agent import MockPlanAndAct


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max_iterations", type=int, default=60)
    parser.add_argument("--ckpt_dir", type=str, default="ckpt_plan_and_act_comparison")
    args = parser.parse_args()

    print("=" * 60)
    print("Starting Mock Plan-and-Act Comparison")
    print(f"max_iterations = {args.max_iterations}")
    print("=" * 60)

    env = MockVoyagerEnv()
    agent = MockPlanAndAct(
        env=env,
        max_iterations=args.max_iterations,
        ckpt_dir=args.ckpt_dir,
    )
    agent.learn(max_iterations=args.max_iterations)


if __name__ == "__main__":
    main()