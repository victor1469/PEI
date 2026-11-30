import os
import json
import time
from datetime import datetime
from pathlib import Path

# 清除代理
for key in list(os.environ.keys()):
    if "proxy" in key.lower():
        del os.environ[key]

from voyager import Voyager

# ====================== 配置 ======================
MC_PORT = 37751
SERVER_PORT = 3000
CKPT_DIR = "ckpt/complex_action_qwen_run"
LOG_DIR = Path("action_logs") / datetime.now().strftime("%Y%m%d_%H%M%S")
LOG_DIR.mkdir(parents=True, exist_ok=True)

SKILL_LIBRARY_DIR = None          # 方案A
OPENAI_API_KEY = "local_test"
ENV_REQUEST_TIMEOUT = 600

# 更合理的起始任务（空背包也能开始）
COMPLEX_TASKS = [
    "Mine 5 oak_log or any wood log",
    "Craft a wooden pickaxe",
    "Mine 8 cobblestone",
    "Craft a stone pickaxe",
    "Equip the stone pickaxe",
    "Mine 5 coal ores",
    "Craft a furnace",
    "Place a furnace",
    "Smelt 3 iron ores into iron ingots",
    "Craft an iron pickaxe",
    "Equip the iron pickaxe",
    "Mine 3 iron ores",
    "Craft a chest",
    "Place a chest",
]

# ==================================================

def save_json(data, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

def record_trajectory(task_name, start_time, events, success, extra=None):
    traj = {
        "task": task_name,
        "timestamp": datetime.now().isoformat(),
        "duration_sec": round(time.time() - start_time, 2),
        "success": success,
        "position_history": [],
        "inventory_snapshots": [],
        "chat_log": [],
        "execution_errors": [],
        "extra": extra or {},
    }
    for ev in (events or []):
        if isinstance(ev, dict):
            if "position" in ev:
                traj["position_history"].append({
                    "t": ev.get("time"),
                    "x": ev["position"].get("x"),
                    "y": ev["position"].get("y"),
                    "z": ev["position"].get("z"),
                })
            if "inventory" in ev:
                traj["inventory_snapshots"].append(ev["inventory"])
            if "chat" in ev or "message" in ev:
                traj["chat_log"].append(ev.get("chat") or ev.get("message"))
            if "error" in ev:
                traj["execution_errors"].append(str(ev["error"]))
    fname = LOG_DIR / f"{task_name.replace(' ', '_')[:40]}_{int(time.time())}.json"
    save_json(traj, fname)
    print(f"[LOG] 已保存 → {fname}")
    return traj

def main():
    print("=" * 60)
    print("复杂动作演示（方案A + 分解失败自动降级）")
    print("=" * 60)
    print("请确保：1. Ollama 已启动  2. Minecraft 已 Open to LAN")
    print()

    voyager = Voyager(
        mc_port=MC_PORT,
        azure_login=None,
        server_port=SERVER_PORT,
        openai_api_key=OPENAI_API_KEY,
        env_request_timeout=ENV_REQUEST_TIMEOUT,
        ckpt_dir=CKPT_DIR,
        skill_library_dir=SKILL_LIBRARY_DIR,
        resume=False,
    )
    print("Voyager 初始化完成\n")

    # 尝试让 bot 发旁观相关提示（不一定成功，但值得一试）
    try:
        if hasattr(voyager, "env") and hasattr(voyager.env, "bot"):
            voyager.env.bot.chat("Ready for complex actions. Please spectate me.")
    except Exception:
        pass

    all_results = []

    for i, task in enumerate(COMPLEX_TASKS, 1):
        print(f"\n[{i}/{len(COMPLEX_TASKS)}] ===== 任务: {task} =====")
        start_t = time.time()
        sub_goals = None
        success = False
        events = []
        error_msg = None

        try:
            # ---------- 任务分解（带降级） ----------
            try:
                sub_goals = voyager.decompose_task(task=task)
                print(f"  分解成功: {sub_goals}")
            except Exception as decomp_e:
                print(f"  [分解失败] {decomp_e}")
                print("  → 自动降级：把整个任务当作单一目标执行")
                sub_goals = [task]          # 关键降级

            # ---------- 执行 ----------
            print(f"  开始执行 sub_goals: {sub_goals}")
            result = voyager.inference(sub_goals=sub_goals)

            # 兼容不同返回值
            if isinstance(result, tuple):
                if len(result) >= 4:
                    _, _, done, info = result
                else:
                    done = result[-2] if len(result) >= 2 else False
                    info = result[-1] if len(result) >= 1 else {}
            else:
                done, info = True, {}

            success = info.get("success", done) if isinstance(info, dict) else bool(done)
            events = info.get("events", []) if isinstance(info, dict) else []
            print(f"  执行结果: success={success}")

        except Exception as e:
            error_msg = str(e)
            print(f"  [执行ERROR] {e}")
            import traceback
            traceback.print_exc()

        # 记录
        traj = record_trajectory(
            task, start_t, events, success,
            extra={"sub_goals": sub_goals, "error": error_msg}
        )
        all_results.append(traj)

        print(f"  耗时 {traj['duration_sec']}s | 暂停 12 秒方便你截图/切视角...")
        time.sleep(12)

    # 汇总
    summary = {
        "model": "qwen2.5-coder:7b (local ollama)",
        "skill_library": str(SKILL_LIBRARY_DIR),
        "run_time": datetime.now().isoformat(),
        "tasks": all_results,
        "success_rate": sum(1 for r in all_results if r["success"]) / max(len(all_results), 1),
        "avg_duration": sum(r["duration_sec"] for r in all_results) / max(len(all_results), 1) if all_results else 0,
    }
    save_json(summary, LOG_DIR / "summary.json")
    print("\n全部完成！")
    print(f"汇总: {LOG_DIR / 'summary.json'}")
    print("详细轨迹已保存在同一目录。")

if __name__ == "__main__":
    main()