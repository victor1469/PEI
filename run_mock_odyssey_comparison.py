#!/usr/bin/env python
"""
运行 Mock Odyssey 对比实验
用法：
    python run_mock_odyssey_comparison.py --max_iterations 60
"""

import argparse
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from voyager.env.mock_env import MockVoyagerEnv
from voyager.agents.mock_odyssey_agent import MockOdyssey


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max_iterations", type=int, default=60)
    parser.add_argument("--ckpt_dir", type=str, default="ckpt_odyssey_comparison")
    args = parser.parse_args()

    print("=" * 60)
    print("Starting Mock Odyssey Comparison")
    print(f"max_iterations = {args.max_iterations}")
    print("=" * 60)

    env = MockVoyagerEnv()
    agent = MockOdyssey(
        env=env,
        max_iterations=args.max_iterations,
        ckpt_dir=args.ckpt_dir,
    )
    agent.learn(max_iterations=args.max_iterations)


if __name__ == "__main__":
    main()