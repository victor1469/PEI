import os
import argparse
import sys
import time

# 1. 注入图形环境与代理清理（针对 ToDesk/llvmpipe 环境）
os.environ["LD_PRELOAD"] = "/usr/lib/x86_64-linux-gnu/libGL.so.1"
os.environ["LIBGL_ALWAYS_SOFTWARE"] = "1"
os.environ["MESA_GL_VERSION_OVERRIDE"] = "3.3"
os.environ["DISPLAY"] = ":1"

for key in list(os.environ.keys()):
    if "proxy" in key.lower():
        del os.environ[key]

# 2. 导入组件
from voyager.env import VoyagerEnv
from voyager.agents.mock_voyager_baseline_agent import MockVoyagerBaseline

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max_iterations", type=int, default=60)
    parser.add_argument("--ckpt_dir", type=str, default="ckpt_voyager_baseline_real")
    args = parser.parse_args()

    # 3. 初始化真实环境 (使用你最新的端口)
    env = VoyagerEnv(
        mc_port=41131, 
        server_port=3000,
        request_timeout=600
    )

    # 4. 实例化代理
    agent = MockVoyagerBaseline(
        env=env,
        max_iterations=args.max_iterations,
        ckpt_dir=args.ckpt_dir,
    )

    # 5. 关键修复：真实环境必须先 reset 建立握手
    print(f"🚀 正在连接 Minecraft (端口: 44559) 并重置机器人...")
    try:
        # 显式调用 reset 获取初始观察
        agent.last_events = env.reset()
        print("✅ 机器人已成功进入世界！")
    except Exception as e:
        print(f"❌ 连接失败: {e}")
        print("请确保游戏内 LAN 端口已开启，且没有停留在 Esc 菜单。")
        return

    # 6. 开始实验
    print("🚀 Voyager Baseline 开始执行任务循环...")
    agent.learn(max_iterations=args.max_iterations)

if __name__ == "__main__":
    main()
