#!/usr/bin/env python
"""
Odyssey 真实 Minecraft 可视化（少迭代，只为出图）
用法：
  1) HMCL 进世界 → Open to LAN → 记下端口
  2) 改下面 MC_PORT
  3) python run_real_odyssey.py
"""
import os
import sys
import time

os.environ["LD_PRELOAD"] = "/usr/lib/x86_64-linux-gnu/libGL.so.1"
os.environ["LIBGL_ALWAYS_SOFTWARE"] = "1"
os.environ["MESA_GL_VERSION_OVERRIDE"] = "3.3"
os.environ["DISPLAY"] = ":1"

for key in list(os.environ.keys()):
    if "proxy" in key.lower():
        del os.environ[key]

from voyager.env import VoyagerEnv
from voyager.agents.mock_odyssey_agent import MockOdyssey

# ====== 每次 Open to LAN 后只改这里 ======
MC_PORT = 41131          # ← 改成当前端口
SERVER_PORT = 3000
MAX_ITERS = 5            # 出图够用，不必 60
CKPT_DIR = "ckpt_odyssey_real_visual"


def main():
    print("=" * 60)
    print("Odyssey Real Minecraft Visual")
    print(f"mc_port = {MC_PORT}")
    print("=" * 60)

    env = VoyagerEnv(
        mc_port=MC_PORT,
        server_port=SERVER_PORT,
        request_timeout=180,
    )

    print("重置环境...")
    try:
        events = env.reset(options={"mode": "hard", "wait_ticks": 40})
        print("reset OK, events type:", type(events))
    except Exception as e:
        print("reset 失败:", type(e).__name__, e)
        print("检查：1) 游戏是否 Open to LAN  2) 端口是否正确  3) Mineflayer 日志")
        raise

    agent = MockOdyssey(
        env=env,
        max_iterations=MAX_ITERS,
        ckpt_dir=CKPT_DIR,
        action_agent_task_max_retries=3,
    )

    # 避免 learn() 内部再 step("") 时事件为空：先塞一份
    agent.last_events = events if events is not None else agent.last_events

    print("开始 Odyssey.learn() — 请在游戏里 /spectate bot 准备截图")
    print("出现 Move 成功或坐标变化时按 F2 / gnome-screenshot")
    try:
        agent.learn(max_iterations=MAX_ITERS)
    except Exception as e:
        print("运行中出错:", type(e).__name__, e)
        raise
    finally:
        try:
            env.close()
        except Exception:
            pass

    print("结束。截图保存在游戏 screenshots 或你指定的目录即可。")


if __name__ == "__main__":
    main()