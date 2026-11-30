#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Reflexion 真实 Minecraft 可视化入口
- 方案 B：LLM 假 API 时强制使用有效 Mineflayer 代码（保证画面能动）
- 方案 A：Move 任务按位移阈值判定，避免“没动也成功”
"""
import os
import argparse
import time
import csv
from datetime import datetime

# 1. 图形环境与代理清理（ToDesk / 远程）
os.environ["LD_PRELOAD"] = "/usr/lib/x86_64-linux-gnu/libGL.so.1"
os.environ["LIBGL_ALWAYS_SOFTWARE"] = "1"
os.environ["MESA_GL_VERSION_OVERRIDE"] = "3.3"
os.environ["DISPLAY"] = ":1"

for key in list(os.environ.keys()):
    if "proxy" in key.lower():
        del os.environ[key]

from voyager.env import VoyagerEnv
from voyager.agents.curriculum import CurriculumAgent
from voyager.agents.critic import CriticAgent
from voyager.agents.mock_reflexion_agent import MockReflexionAgent


def build_forced_exec_code(task: str, raw_exec: str) -> str:
    """方案 B：按任务生成可执行的 Mineflayer 代码。"""
    task_lower = (task or "").lower()
    raw = raw_exec or ""

    if "move" in task_lower:
        return """
async function forceMove(bot) {
  bot.chat("demo: moving");
  const x = bot.entity.position.x + 8;
  const z = bot.entity.position.z;
  await bot.pathfinder.goto(new GoalXZ(x, z));
}
await forceMove(bot);
"""
    if "jump" in task_lower:
        return """
async function forceJump(bot) {
  bot.chat("demo: jumping");
  for (let i = 0; i < 5; i++) {
    bot.setControlState("jump", true);
    await bot.waitForTicks(5);
    bot.setControlState("jump", false);
    await bot.waitForTicks(10);
  }
}
await forceJump(bot);
"""
    if "chat" in task_lower or "hello" in task_lower:
        return 'bot.chat("Hello World"); await bot.waitForTicks(20);'
    if "look" in task_lower:
        return """
async function forceLook(bot) {
  bot.chat("demo: look");
  await bot.look(bot.entity.yaw + 1.0, 0);
  await bot.waitForTicks(10);
  await bot.look(bot.entity.yaw - 1.0, 0);
}
await forceLook(bot);
"""
    if "collect" in task_lower or "dirt" in task_lower:
        return """
async function forceDigDirt(bot) {
  bot.chat("demo: dig or move");
  const block = bot.findBlock({
    matching: b => b && b.name === "dirt",
    maxDistance: 4
  });
  if (block) {
    await bot.dig(block);
  } else {
    await bot.pathfinder.goto(new GoalXZ(bot.entity.position.x + 3, bot.entity.position.z));
  }
}
await forceDigDirt(bot);
"""

    # 其它任务：若模型代码明显是假 API / 太短，则强制走一段
    bad_markers = (
        "moveForward",
        "moveTowards",
        "lookAtNearbyEntity",
        "bot.jump()",
    )
    if len(raw.strip()) < 20 or any(m in raw for m in bad_markers):
        return """
async function forceMove(bot) {
  bot.chat("demo: fallback move");
  await bot.pathfinder.goto(new GoalXZ(bot.entity.position.x + 6, bot.entity.position.z));
}
await forceMove(bot);
"""
    return raw


def get_pos(events):
    try:
        return events[-1][1]["status"]["position"]
    except Exception:
        return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max_iterations", type=int, default=20)
    parser.add_argument("--ckpt_dir", type=str, default="ckpt_reflexion_real_visual")
    # 每次 Open to LAN 后改端口，或命令行传入
    parser.add_argument("--mc_port", type=int, default=35471)
    args = parser.parse_args()

    os.makedirs(args.ckpt_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_csv = os.path.join(args.ckpt_dir, f"reflexion_real_metrics_{timestamp}.csv")

    env = VoyagerEnv(
        mc_port=args.mc_port,
        server_port=3000,
        request_timeout=600,
    )

    curriculum = CurriculumAgent(
        model_name="qwen2.5-coder:7b",
        ckpt_dir=args.ckpt_dir,
        mode="auto",
        core_inventory_items=r".*_log|.*_planks|stick|crafting_table|.*_pickaxe|.*_sword|.*_axe|furnace|iron_ingot|gold_ingot|diamond",
    )

    critic = CriticAgent(
        model_name="qwen2.5-coder:7b",
        mode="auto",
    )

    reflexion_agent = MockReflexionAgent(
        model_name="qwen2.5-coder:7b",
        ckpt_dir=args.ckpt_dir,
        memory_size=3,
    )

    print("正在连接 Minecraft 并重置...")
    print(f"mc_port = {args.mc_port}")
    try:
        last_events = env.reset()
    except Exception as e:
        print(f"连接失败，请确认 Open to LAN 端口为 {args.mc_port}: {e}")
        return

    with open(log_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["iteration", "task", "success", "steps", "delta_xz", "timestamp"])

    print("Reflexion Agent 就绪（强制有效动作 + 位移校验）")
    print("请在游戏中: /gamemode spectator 然后 /spectate bot")

    for it in range(1, args.max_iterations + 1):
        task, context = curriculum.propose_next_task(
            events=last_events,
            chest_observation="Chests: None\n",
        )
        print(f"\n{'=' * 40}\n[Iter {it}] 任务: {task}\n{'=' * 40}")

        trajectory = ""
        success = False
        max_retries = 4
        last_delta = 0.0

        for step in range(max_retries):
            result = reflexion_agent.generate_action(
                task=task,
                context=context,
                events=last_events,
                trajectory=trajectory,
            )
            print(f"[Thought] {result.get('thought', '')}")
            print(f"[EXEC_CODE raw]\n{result.get('exec_code', '')}\n")

            # ----- 方案 B -----
            exec_code = build_forced_exec_code(task, result.get("exec_code", ""))
            print(f"[EXEC_CODE used]\n{exec_code}\n")

            pos_before = get_pos(last_events)

            try:
                last_events = env.step(exec_code)
                time.sleep(3)  # 给你截图时间
            except Exception as e:
                print(f"执行出错: {e}")
                continue

            pos_after = get_pos(last_events)
            if pos_after:
                print(
                    f"[POS] x={pos_after['x']:.2f}, y={pos_after['y']:.2f}, z={pos_after['z']:.2f}"
                )
            else:
                print("[POS] 无法解析 position")

            last_delta = 0.0
            if pos_before and pos_after:
                last_delta = (
                    (pos_after["x"] - pos_before["x"]) ** 2
                    + (pos_after["z"] - pos_before["z"]) ** 2
                ) ** 0.5
                print(f"[POS] delta_xz ≈ {last_delta:.2f}")

            success, critique = critic.check_task_success(
                events=last_events,
                task=task,
                context=context,
                chest_observation="Chests: None\n",
                max_retries=5,
            )
            print(f"[Critic] 成功: {success} | 反馈: {critique}")

            # ----- 方案 A：Move 必须有足够位移 -----
            if "move" in task.lower():
                if last_delta < 3.0:
                    success = False
                    critique = f"Insufficient movement: delta_xz={last_delta:.2f}"
                    print(f"[Override] Move 未达位移阈值: {last_delta:.2f}")

            trajectory += (
                f"Step {step + 1} Thought: {result.get('thought', '')}\n"
                f"Action: {exec_code}\n"
            )

            if success:
                break

            if step < max_retries - 1:
                print("任务失败，Self-Reflection...")
                reflection = reflexion_agent.generate_self_reflection(
                    task=task,
                    trajectory=trajectory,
                    critique=critique,
                )
                reflexion_agent.add_reflection(reflection)

        with open(log_csv, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    it,
                    task,
                    int(success),
                    step + 1,
                    round(last_delta, 3),
                    time.strftime("%Y-%m-%d %H:%M:%S"),
                ]
            )

        curriculum.update_exploration_progress({"task": task, "success": success})

    try:
        env.close()
    except Exception:
        pass
    print(f"完成。日志: {log_csv}")


if __name__ == "__main__":
    main()