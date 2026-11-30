import os
import argparse
import sys
import time
import csv
import json
from datetime import datetime

# 1. 注入图形环境修复变量 (针对你的远程 ToDesk 环境)
os.environ["LD_PRELOAD"] = "/usr/lib/x86_64-linux-gnu/libGL.so.1"
os.environ["LIBGL_ALWAYS_SOFTWARE"] = "1"
os.environ["MESA_GL_VERSION_OVERRIDE"] = "3.3"
os.environ["DISPLAY"] = ":1"

# 清理代理
for key in list(os.environ.keys()):
    if "proxy" in key.lower():
        del os.environ[key]

# 导入真实环境和你的 ReAct 组件
from voyager.env import VoyagerEnv
from voyager.agents.curriculum import CurriculumAgent
from voyager.agents.critic import CriticAgent
from voyager.agents.mock_react_agent import MockReActAgent

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max_iterations", type=int, default=60)
    parser.add_argument("--ckpt_dir", type=str, default="ckpt_react_real_visual")
    args = parser.parse_args()

    os.makedirs(args.ckpt_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_csv = os.path.join(args.ckpt_dir, f"react_real_metrics_{timestamp}.csv")

    # 2. 初始化真实环境 (端口匹配你 HMCL 启动的 40793)
    env = VoyagerEnv(
        mc_port=35471, 
        server_port=3000,
        request_timeout=600
    )

    # 找到这一段并修改
    curriculum = CurriculumAgent(
        model_name="qwen2.5-coder:7b",
        ckpt_dir=args.ckpt_dir,
        mode="auto",
        # 【关键修复】添加核心物品正则表达式
        core_inventory_items=r".*_log|.*_planks|stick|crafting_table|.*_pickaxe|.*_sword|.*_axe|furnace|iron_ingot|gold_ingot|diamond",
    )

    critic = CriticAgent(
        model_name="qwen2.5-coder:7b",
        mode="auto",
    )

    react_agent = MockReActAgent(
        model_name="qwen2.5-coder:7b",
        ckpt_dir=args.ckpt_dir,
    )

    # 3. 核心修复：必须先 reset 才能 step
    print("🚀 正在重置 Minecraft 环境...")
    last_events = env.reset() 

    # 写 CSV 头
    with open(log_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["iteration", "task", "success", "steps", "timestamp"])

    print(f"🚀 ReAct Agent 已连接！开始在真实场景中执行任务...")

    for it in range(1, args.max_iterations + 1):
        task, context = curriculum.propose_next_task(
            events=last_events,
            chest_observation="Chests: None\n",
        )
        print(f"\n[Iter {it}] 目标任务: {task}")

        trajectory = ""
        success = False
        
        # ReAct 尝试循环
        for step in range(4): # max_retries
            result = react_agent.generate_action(
                task=task,
                context=context,
                events=last_events,
                trajectory=trajectory,
            )
            
            # 执行真实动作
            try:
                last_events = env.step(result["exec_code"])
            except Exception as e:
                err = str(e)
                print(f"执行出错: {e}")
                if "Connection refused" in err or "Max retries" in err or "timed out" in err.lower():
                    print("检测到 Mineflayer 断线，尝试 hard reset 重连...")
                    try:
                        last_events = env.reset(
                            options={"mode": "hard", "wait_ticks": 40}
                        )
                        print("重连成功，本步跳过，进入下一步重试")
                    except Exception as re:
                        print(f"重连失败: {re}")
                        time.sleep(3)
                continue

            # 验证结果
            success, critique = critic.check_task_success(
                            events=last_events,
                            task=task,
                            context=context,
                            chest_observation="Chests: None\n",
                            max_retries=5,
                        )
            
            trajectory += f"Thought: {result['thought']}\nAction: {result['exec_code']}\n"
            
            if success:
                print(f"✅ 任务完成！")
                break
        
        # 记录数据
        with open(log_csv, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([it, task, int(success), step+1, time.strftime("%Y-%m-%d %H:%M:%S")])
        
        curriculum.update_exploration_progress({"task": task, "success": success})

if __name__ == "__main__":
    main()
