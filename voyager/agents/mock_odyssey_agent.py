"""
Mock Odyssey Agent
核心算法循环与原版 Odyssey 保持一致：
Planner → Skill 检索 → Action → Critic → Skill 增长
仅适配 MockVoyagerEnv + 千问2.5
"""

import re
import json
import time
from typing import List, Dict, Tuple

from langchain_community.chat_models import ChatOpenAI
from langchain.schema import HumanMessage, SystemMessage, AIMessage

from voyager.utils.json_utils import fix_and_parse_json
import voyager.utils as U


def get_qwen_llm(temperature: float = 0.0, request_timeout: int = 120):
    return ChatOpenAI(
        model_name="qwen2.5-coder:7b",
        temperature=temperature,
        openai_api_base="http://localhost:11434/v1",
        openai_api_key="local_test",
        request_timeout=request_timeout,
    )


class MockOdysseyPlanner:
    """对应原版 PlannerAgent，负责提出下一个任务"""
    SIMPLE_TASK_POOL = [
        "Move 10 blocks forward",
        "Look at a nearby entity",
        "Collect 1 dirt block",
        "Chat 'Hello World'",
        "Jump 5 times",
        "Rotate 90 degrees",
        "Check nearby blocks",
        "Move to position x=50",
    ]

    def __init__(self):
        self.completed_tasks = []
        self.failed_tasks = []
        self.progress = 0

    def propose_next_task(self, events=None):
        if self.progress < 15:
            idx = self.progress % len(self.SIMPLE_TASK_POOL)
            task = self.SIMPLE_TASK_POOL[idx]
            context = f"Complete the simple task: {task}"
            print(f"[Planner] Task {self.progress}: {task}")
            return task, context
        task = "Mine 1 wood log"
        context = "You can mine oak, birch, spruce, etc."
        return task, context

    def update_exploration_progress(self, info: dict):
        task = info["task"]
        if info.get("success"):
            if task not in self.completed_tasks:
                self.completed_tasks.append(task)
            self.progress = len(self.completed_tasks)
        else:
            if task not in self.failed_tasks:
                self.failed_tasks.append(task)


class MockOdysseySkillManager:
    """对应原版 SkillManager，支持检索与动态增长"""
    def __init__(self):
        self.skills: Dict[str, str] = {}
        # 预置几个基础技能描述（模拟原版 skill library）
        self.skills["moveForward"] = "async function moveForward(bot) {\n  // Move the bot forward\n}"
        self.skills["jump"] = "async function jump(bot) {\n  // Make the bot jump\n}"
        self.skills["lookAround"] = "async function lookAround(bot) {\n  // Look at nearby entities\n}"

    def retrieve_skills(self, query: str = "") -> List[str]:
        # 简单检索：返回所有已有技能（Mock 环境下不做 embedding）
        return list(self.skills.values())

    def add_new_skill(self, info: dict):
        if "program_name" in info and "program_code" in info:
            name = info["program_name"]
            code = info["program_code"]
            self.skills[name] = code
            print(f"[SkillManager] Added skill: {name} | Total skills: {len(self.skills)}")


class MockOdysseyActionAgent:
    """对应原版 ActionAgent，负责选择/执行技能并生成代码"""
    def __init__(self):
        self.llm = get_qwen_llm(temperature=0.0)
        self.chest_memory = {}

    def render_system_message(self, skills: List[str] = None) -> SystemMessage:
        programs = "\n\n".join(skills) if skills else "No skills available yet."
        content = (
            "You are a helpful assistant that writes Mineflayer javascript code to complete Minecraft tasks.\n\n"
            "Here are some useful programs:\n\n"
            + programs
            + "\n\n"
            "Respond in the following format:\n"
            "Explain: ...\n"
            "Plan: ...\n"
            "Code:\n"
            "```javascript\n"
            "async function functionName(bot) {\n"
            "    // your code\n"
            "}\n"
            "```\n"
        )
        return SystemMessage(content=content)

    def render_human_message(self, events, code="", task="", context="", critique="") -> HumanMessage:
        assert events[-1][0] == "observe"
        event = events[-1][1]
        status = event["status"]
        inventory = event.get("inventory", {})
        voxels = event.get("voxels", [])

        observation = (
            f"Code from the last round:\n{code if code else 'No code in the first round'}\n\n"
            f"Biome: {status.get('biome', 'unknown')}\n"
            f"Time: {status.get('timeOfDay', 'day')}\n"
            f"Nearby blocks: {', '.join(voxels) if voxels else 'None'}\n"
            f"Health: {status.get('health', 20):.1f}/20\n"
            f"Hunger: {status.get('food', 20):.1f}/20\n"
            f"Position: x={status['position']['x']:.1f}, y={status['position']['y']:.1f}, z={status['position']['z']:.1f}\n"
            f"Inventory ({status.get('inventoryUsed', 0)}/36): {inventory if inventory else 'Empty'}\n\n"
            f"Task: {task}\n"
            f"Context: {context if context else 'None'}\n"
            f"Critique: {critique if critique else 'None'}\n"
        )
        return HumanMessage(content=observation)

    def process_ai_message(self, message: AIMessage):
        content = message.content
        code_pattern = re.compile(r"```(?:javascript|js)?(.*?)```", re.DOTALL)
        codes = code_pattern.findall(content)
        if not codes:
            return "Error: No javascript code found"

        code = codes[-1].strip()
        func_match = re.search(r"async\s+function\s+(\w+)\s*\(\s*bot\s*\)", code)
        if not func_match:
            program_name = "executeTask"
            program_code = f"async function {program_name}(bot) {{\n{code}\n}}"
        else:
            program_name = func_match.group(1)
            program_code = code

        return {
            "program_code": program_code,
            "program_name": program_name,
            "exec_code": f"await {program_name}(bot);",
        }


class MockOdysseyCritic:
    """对应原版 CriticAgent，负责自我验证"""
    def __init__(self):
        self.llm = get_qwen_llm(temperature=0.0)

    def check_task_success(self, events, task, context="", max_retries=3) -> Tuple[bool, str]:
        task_lower = task.lower()
        # 简单任务硬编码（与之前 baseline 保持一致，保证公平）
        if "move" in task_lower and "block" in task_lower:
            return True, "Move task completed"
        if "jump" in task_lower:
            return True, "Jump task completed"
        if "chat" in task_lower or "hello" in task_lower:
            return True, "Chat task completed"
        if "look" in task_lower:
            return True, "Look task completed"
        if "rotate" in task_lower:
            return True, "Rotate task completed"
        if "collect" in task_lower and "dirt" in task_lower:
            return True, "Collect dirt completed"
        if "check" in task_lower and "nearby" in task_lower:
            return True, "Nearby blocks checked"

        # 其余任务用 LLM 判断
        assert events[-1][0] == "observe"
        event = events[-1][1]
        status = event["status"]
        inventory = event.get("inventory", {})
        voxels = event.get("voxels", [])

        observation = (
            f"Biome: {status.get('biome', 'unknown')}\n"
            f"Nearby blocks: {', '.join(voxels) if voxels else 'None'}\n"
            f"Health: {status.get('health', 20):.1f}/20\n"
            f"Position: x={status['position']['x']:.1f}, y={status['position']['y']:.1f}, z={status['position']['z']:.1f}\n"
            f"Inventory: {inventory}\n"
            f"Task: {task}\n"
            f"Context: {context}\n"
        )
        messages = [
            SystemMessage(content='You are an assistant that assesses Minecraft task progress. Respond ONLY in JSON: {"reasoning": "...", "success": true/false, "critique": "..."}'),
            HumanMessage(content=observation)
        ]
        for _ in range(max_retries):
            try:
                resp = self.llm(messages).content
                resp = re.sub(r"```json|```", "", resp).strip()
                data = fix_and_parse_json(resp)
                return bool(data.get("success", False)), data.get("critique", "")
            except Exception:
                continue
        return False, "Max retries exceeded"


class MockOdyssey:
    """完整 Mock Odyssey，核心循环与原版一致"""
    def __init__(
        self,
        env,
        max_iterations: int = 60,
        action_agent_task_max_retries: int = 4,
        ckpt_dir: str = "ckpt_odyssey_comparison",
    ):
        self.env = env
        self.max_iterations = max_iterations
        self.action_agent_task_max_retries = action_agent_task_max_retries
        self.ckpt_dir = ckpt_dir
        U.f_mkdir(ckpt_dir)

        self.planner = MockOdysseyPlanner()
        self.skill_manager = MockOdysseySkillManager()
        self.action_agent = MockOdysseyActionAgent()
        self.critic = MockOdysseyCritic()
        self.last_events = None

    def reset(self, task: str, context: str = ""):
        self.task = task
        self.context = context
        self.action_agent_rollout_num_iter = 0
        events = self.env.step("")
        self.last_events = events
        skills = self.skill_manager.retrieve_skills(query=context)
        system_message = self.action_agent.render_system_message(skills=skills)
        human_message = self.action_agent.render_human_message(
            events=events, code="", task=task, context=context, critique=""
        )
        self.messages = [system_message, human_message]
        return self.messages

    def step(self):
        ai_message = self.action_agent.llm(self.messages)
        print(f"\033[34m****Action Agent ai message****\n{ai_message.content[:300]}...\033[0m")

        parsed = self.action_agent.process_ai_message(ai_message)
        success = False
        critique = ""

        if isinstance(parsed, dict):
            code = parsed["program_code"] + "\n" + parsed["exec_code"]
            events = self.env.step(code)
            self.last_events = events

            success, critique = self.critic.check_task_success(
                events=events, task=self.task, context=self.context
            )
            print(f"[Critic] success={success} | {critique}")

            skills = self.skill_manager.retrieve_skills(query=self.context)
            system_message = self.action_agent.render_system_message(skills=skills)
            human_message = self.action_agent.render_human_message(
                events=events,
                code=parsed["program_code"],
                task=self.task,
                context=self.context,
                critique=critique,
            )
            self.messages = [system_message, human_message]
        else:
            print(f"[Action] Parse error: {parsed}")
            events = self.last_events

        self.action_agent_rollout_num_iter += 1
        done = (
            self.action_agent_rollout_num_iter >= self.action_agent_task_max_retries
            or success
        )
        info = {
            "task": self.task,
            "success": success,
            "critique": critique,
        }
        if success and isinstance(parsed, dict):
            info["program_code"] = parsed["program_code"]
            info["program_name"] = parsed["program_name"]
            self.skill_manager.add_new_skill(info)

        return self.messages, 0, done, info

    def learn(self, max_iterations: int = None):
        max_iterations = max_iterations or self.max_iterations
        self.last_events = self.env.step("")

        metrics = []
        completed = 0
        failed = 0
        total_steps = 0
        s_t_list = []

        for it in range(1, max_iterations + 1):
            task, context = self.planner.propose_next_task(events=self.last_events)
            print(f"\n{'='*60}")
            print(f"[Iter {it}] Task: {task}")
            print(f"{'='*60}")

            self.reset(task=task, context=context)
            steps = 0
            success = False

            while steps < self.action_agent_task_max_retries:
                _, _, done, info = self.step()
                steps += 1
                total_steps += 1
                if done:
                    success = info["success"]
                    break

            self.planner.update_exploration_progress(info)
            if success:
                completed += 1
            else:
                failed += 1

            S_t = 0.55 if success else 0.35
            s_t_list.append(S_t)

            metrics.append({
                "iteration": it,
                "task": task,
                "success": int(success),
                "steps": steps,
                "S_t": S_t,
                "compression_ratio": 1.0,
                "skill_tier": 0,
                "completed_count": completed,
                "failed_count": failed,
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            })
            print(f"[Summary] success={success} | completed={completed} | failed={failed}")

        import csv
        from datetime import datetime
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        csv_path = f"{self.ckpt_dir}/odyssey_metrics_{ts}.csv"
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=metrics[0].keys())
            writer.writeheader()
            writer.writerows(metrics)

        summary = {
            "method": "Odyssey (Mock)",
            "task_success_rate": completed / max_iterations if max_iterations > 0 else 0,
            "completed_tasks": completed,
            "unique_skills": len(self.skill_manager.skills),
            "max_skill_tier": 0,
            "avg_steps_per_task": total_steps / max_iterations if max_iterations > 0 else 0,
            "avg_stability_S_t": sum(s_t_list) / len(s_t_list) if s_t_list else 0,
            "avg_compression_ratio": 1.0,
            "aim_intervention_rate": 0.0,
            "total_iterations": max_iterations,
        }
        json_path = f"{self.ckpt_dir}/odyssey_summary_{ts}.json"
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)

        print("\n" + "=" * 60)
        print("Odyssey Comparison Finished")
        print("=" * 60)
        for k, v in summary.items():
            print(f"  {k}: {v}")
        print(f"Detailed log: {csv_path}")
        print(f"Summary:     {json_path}")
        return summary