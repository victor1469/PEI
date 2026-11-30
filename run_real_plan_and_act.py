import os
import argparse
import sys

# 1. 注入图形环境与代理清理（针对 ToDesk 环境）
os.environ["LD_PRELOAD"] = "/usr/lib/x86_64-linux-gnu/libGL.so.1"
os.environ["LIBGL_ALWAYS_SOFTWARE"] = "1"
os.environ["MESA_GL_VERSION_OVERRIDE"] = "3.3"
os.environ["DISPLAY"] = ":1"

for key in list(os.environ.keys()):
    if "proxy" in key.lower():
        del os.environ[key]

# 2. 导入组件
from voyager.env import VoyagerEnv
from voyager.agents.mock_plan_and_act_agent import MockPlanAndAct

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max_iterations", type=int, default=60)
    parser.add_argument("--ckpt_dir", type=str, default="ckpt_plan_and_act_real")
    args = parser.parse_args()

    # 3. 初始化真实环境 (端口 40793)
    env = VoyagerEnv(
        mc_port=35471, 
        server_port=3000,
        request_timeout=600
    )

    # 4. 实例化代理
    agent = MockPlanAndAct(
        env=env,
        max_iterations=args.max_iterations,
        ckpt_dir=args.ckpt_dir,
    )

    # 5. 关键修复：真实环境必须先 reset
    print("🚀 正在连接 Minecraft 并重置机器人位置...")
    # 这一步会让机器人出现在游戏中并返回初始观察
    agent.last_events = env.reset() 

    print("🚀 Plan-and-Act Agent 已就绪！开始生成结构化计划...")
    
    # 6. 开始实验循环
    # 注意：由于我们在外部手动 reset 了，需要确保 learn 内部不会再次报错
    # 我们直接调用 agent.learn()，但需要确保它内部的 learn 第一行被我们跳过或兼容
    agent.learn(max_iterations=args.max_iterations)

if __name__ == "__main__":
    main()
