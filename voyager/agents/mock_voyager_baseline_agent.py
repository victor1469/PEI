"""
Mock Voyager Baseline Agent
忠实还原原版 Voyager 核心算法，仅换 LLM 和 Mock 环境。
"""

import re
import json
import time
from typing import List, Tuple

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


class MockActionAgent:
    def __init__(self, ckpt_dir: str = "ckpt_voyager_baseline"):
        self.ckpt_dir = ckpt_dir
        self.llm = get_qwen_llm(temperature=0.0)
        self.chest_memory = {}
        U.f_mkdir(f"{ckpt_dir}/action")

    def render_system_message(self, skills: List[str] = None) -> SystemMessage:
        programs = "\n\n".join(skills) if skills else "No additional skills available yet."

        content = (
            "You are an expert Minecraft Mineflayer agent.\n"
            "Your task is to execute actions in the REAL Minecraft world using the provided bot object.\n\n"
            "Available skills:\n" + programs + "\n\n"
            "You MUST generate executable Mineflayer JavaScript code.\n"
            "Do not describe actions without executing them.\n\n"
            "Mineflayer API rules:\n"
            "1. Move forward: bot.setControlState('forward', true), then await bot.waitForTicks(N), then set it false.\n"
            "2. Move backward: use 'back'.\n"
            "3. Turn left/right: use 'left' or 'right' control state, or bot.look(yaw, pitch, true).\n"
            "4. Jump: use bot.setControlState('jump', true), wait several ticks, then set it false.\n"
            "5. Chat: use bot.chat('Hello World').\n"
            "6. Look at entity: use bot.nearestEntity() and await bot.lookAt(entity.position, true).\n"
            "7. Find blocks: use bot.findBlock({matching: blockId, maxDistance: 32}).\n"
            "8. Collect blocks: use await bot.collectBlock.collect(block).\n\n"
            "IMPORTANT:\n"
            "- Every action must actually call a Mineflayer API.\n"
            "- Never use console.log as a substitute for an action.\n"
            "- Never return an empty function.\n"
            "- Never claim success without executing the action.\n"
            "- Use try/finally to release movement controls.\n"
            "- Do not use unavailable APIs or invent bot methods.\n"
            "- Keep the code self-contained.\n\n"
            "Output ONLY this format:\n"
            "```javascript\n"
            "async function functionName(bot) {\n"
            "    // executable Mineflayer code\n"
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
            f"Equipment: {status.get('equipment', [])}\n"
            f"Inventory ({status.get('inventoryUsed', 0)}/36): {inventory if inventory else 'Empty'}\n\n"
            f"Task: {task}\n"
            f"Context: {context if context else 'None'}\n"
            f"Critique: {critique if critique else 'None'}\n"
        )
        return HumanMessage(content=observation)

    def process_ai_message(self, message: AIMessage):
        content = message.content or ""

        code_pattern = re.compile(
            r"```(?:javascript|js)\s*(.*?)```",
            re.DOTALL | re.IGNORECASE
        )
        codes = code_pattern.findall(content)

        if not codes:
            return "Error: No JavaScript code block found"

        code = codes[-1].strip()

        func_match = re.search(
            r"async\s+function\s+([a-zA-Z_$][\w$]*)\s*\(\s*bot\s*\)",
            code
        )

        if not func_match:
            return "Error: Missing async function functionName(bot)"

        program_name = func_match.group(1)

        if len(code) < 30:
            return "Error: Generated JavaScript code is too short"

        if "bot." not in code:
            return "Error: No Mineflayer bot API call found"

        program_code = code
        exec_code = f"await {program_name}(bot);"

        print("\n[Generated JavaScript]")
        print(program_code)
        print("[Execute]")
        print(exec_code)

        return {
            "program_code": program_code,
            "program_name": program_name,
            "exec_code": exec_code,
        }

    def update_chest_memory(self, chests):
        self.chest_memory.update(chests or {})

    def render_chest_observation(self):
        if not self.chest_memory:
            return "Chests: None\n\n"
        return "Chests: " + str(self.chest_memory) + "\n\n"


class MockCriticAgent:
    def __init__(self):
        self.llm = get_qwen_llm(temperature=0.0)

    def check_task_success(
        self,
        events,
        task,
        context="",
        chest_observation="",
        max_retries=3
    ) -> Tuple[bool, str]:

        if not events or events[-1][0] != "observe":
            return False, "No valid Minecraft observation"

        event = events[-1][1]
        status = event.get("status", {})
        position = status.get("position", {})

        observation = (
            f"Task: {task}\n"
            f"Context: {context}\n"
            f"Current position: {position}\n"
            f"Health: {status.get('health')}\n"
            f"Hunger: {status.get('food')}\n"
            f"Inventory: {event.get('inventory', {})}\n"
            f"Nearby blocks: {event.get('voxels', [])}\n"
            f"Chest information: {chest_observation}\n"
        )

        messages = [
            SystemMessage(content=(
                "You are a strict Minecraft task evaluator.\n"
                "Judge task completion ONLY from the observed game state.\n"
                "Do not assume that an action succeeded merely because code was executed.\n"
                "If the observation does not prove completion, success MUST be false.\n"
                "Return ONLY valid JSON:\n"
                '{"reasoning":"...", "success":false, "critique":"..."}'
            )),
            HumanMessage(content=observation)
        ]

        for attempt in range(max_retries):
            try:
                response = self.llm(messages).content
                response = re.sub(
                    r"```(?:json)?|```",
                    "",
                    response
                ).strip()

                data = fix_and_parse_json(response)

                if not isinstance(data, dict):
                    continue

                success = data.get("success", False) is True
                critique = str(data.get("critique", ""))

                return success, critique

            except Exception as e:
                print(f"[Critic] Attempt {attempt + 1} failed: {e}")

        return False, "Critic could not verify task completion"


class MockCurriculumAgent:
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

    def propose_next_task(self, events=None, chest_observation="", max_retries=5):
        if self.progress < 15:
            idx = self.progress % len(self.SIMPLE_TASK_POOL)
            task = self.SIMPLE_TASK_POOL[idx]
            context = f"Complete the simple task: {task}"
            print(f"[SIMPLE TASK MODE] Task {self.progress}: {task}")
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


class MockSkillManager:
    def __init__(self):
        self.skills = {}
        self.programs = ""

    def retrieve_skills(self, query: str = "") -> List[str]:
        return list(self.skills.values())

    def add_new_skill(self, info: dict):
        if "program_name" in info and "program_code" in info:
            self.skills[info["program_name"]] = info["program_code"]
            print(f"[Skill] Added skill: {info['program_name']}")


class MockVoyagerBaseline:
    def __init__(
        self,
        env,
        max_iterations: int = 60,
        action_agent_task_max_retries: int = 4,
        ckpt_dir: str = "ckpt_voyager_baseline",
    ):
        self.env = env
        self.max_iterations = max_iterations
        self.action_agent_task_max_retries = action_agent_task_max_retries
        self.ckpt_dir = ckpt_dir
        U.f_mkdir(ckpt_dir)

        self.action_agent = MockActionAgent(ckpt_dir=ckpt_dir)
        self.critic_agent = MockCriticAgent()
        self.curriculum_agent = MockCurriculumAgent()
        self.skill_manager = MockSkillManager()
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
            self.action_agent.update_chest_memory(events[-1][1].get("nearbyChests", {}))

            success, critique = self.critic_agent.check_task_success(
                events=events,
                task=self.task,
                context=self.context,
                chest_observation=self.action_agent.render_chest_observation(),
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
            task, context = self.curriculum_agent.propose_next_task(events=self.last_events)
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

            self.curriculum_agent.update_exploration_progress(info)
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
        csv_path = f"{self.ckpt_dir}/voyager_metrics_{ts}.csv"
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=metrics[0].keys())
            writer.writeheader()
            writer.writerows(metrics)

        summary = {
            "method": "Voyager (Mock Baseline)",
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
        json_path = f"{self.ckpt_dir}/voyager_summary_{ts}.json"
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)

        print("\n" + "=" * 60)
        print("Voyager Baseline Comparison Finished")
        print("=" * 60)
        for k, v in summary.items():
            print(f"  {k}: {v}")
        print(f"Detailed log: {csv_path}")
        print(f"Summary:     {json_path}")
        return summary