"""
Mock Reflexion Agent for fair comparison with PEI.
核心逻辑严格遵循原 Reflexion：
  Attempt → Feedback → Self-Reflection → Episodic Memory → 下次注入 Reflection
使用与项目完全相同的 MockVoyagerEnv + 千问2.5。
"""

import re
from typing import List, Dict, Optional, Tuple
from collections import deque

from langchain_openai import ChatOpenAI
from langchain.schema import HumanMessage, SystemMessage

import voyager.utils as U


class MockReflexionAgent:
    """
    纯 Reflexion 风格 Agent（无 Historical Compression、无 Complexity Regulation、无 AIM）。
    保留原论文的 Self-Reflection + Episodic Memory 机制。
    """

    def __init__(
        self,
        model_name: str = "qwen2.5-coder:7b",
        temperature: float = 0.0,
        openai_api_base: str = "http://localhost:11434/v1",
        openai_api_key: str = "local_test",
        max_reflexion_steps: int = 4,
        memory_size: int = 3,          # 原论文常用 1~3
        ckpt_dir: str = "ckpt_reflexion",
    ):
        self.llm = ChatOpenAI(
            model_name=model_name,
            temperature=temperature,
            openai_api_base=openai_api_base,
            openai_api_key=openai_api_key,
        )
        self.max_reflexion_steps = max_reflexion_steps
        self.memory_size = memory_size
        self.ckpt_dir = ckpt_dir
        U.f_mkdir(ckpt_dir)

        # Episodic Memory（原 Reflexion 核心）
        self.episodic_memory: deque = deque(maxlen=memory_size)

        self.system_prompt = """You are a Minecraft agent that solves tasks by interleaving Thought and Action.
You also perform Self-Reflection after failures to improve future attempts.

Format for action generation (strictly follow):
Thought: <reasoning>
Action: <javascript code using the bot object>

When asked for Self-Reflection, output only a concise paragraph analyzing why the previous attempt failed and what to do differently next time.
"""

    def render_system_message(self) -> SystemMessage:
        return SystemMessage(content=self.system_prompt)

    def _build_memory_block(self) -> str:
        if not self.episodic_memory:
            return ""
        block = "\n=== PAST SELF-REFLECTIONS (Episodic Memory) ===\n"
        for i, ref in enumerate(self.episodic_memory, 1):
            block += f"Reflection {i}: {ref}\n"
        block += "=== END MEMORY ===\n\n"
        return block

    def render_human_message(
        self,
        task: str,
        context: str,
        events: List,
        previous_trajectory: str = "",
    ) -> HumanMessage:
        assert events and events[-1][0] == "observe"
        obs = events[-1][1]

        observation = (
            f"Biome: {obs['status']['biome']}\n"
            f"Time: {obs['status']['timeOfDay']}\n"
            f"Health: {obs['status']['health']:.1f}/20\n"
            f"Hunger: {obs['status']['food']:.1f}/20\n"
            f"Position: x={obs['status']['position']['x']:.1f}, "
            f"y={obs['status']['position']['y']:.1f}, "
            f"z={obs['status']['position']['z']:.1f}\n"
            f"Inventory: {obs.get('inventory', {})}\n"
            f"Nearby blocks: {', '.join(obs.get('voxels', [])) or 'None'}\n\n"
            f"Task: {task}\n"
            f"Context: {context}\n"
        )

        memory_block = self._build_memory_block()
        content = memory_block + previous_trajectory + "\n" + observation
        return HumanMessage(content=content)

    def parse_action_response(self, text: str) -> Tuple[str, str]:
        thought_match = re.findall(r"Thought\s*:?\s*(.*?)(?=\nAction|\Z)", text, re.DOTALL | re.IGNORECASE)
        action_match = re.findall(r"Action\s*:?\s*(.*?)(?=\nThought|\nObservation|\Z)", text, re.DOTALL | re.IGNORECASE)

        thought = thought_match[-1].strip() if thought_match else "No explicit thought."
        action = action_match[-1].strip() if action_match else ""

        action = re.sub(r"^```(?:javascript|js)?\s*", "", action)
        action = re.sub(r"\s*```$", "", action).strip()
        return thought, action

    def generate_action(
        self,
        task: str,
        context: str,
        events: List,
        trajectory: str = "",
    ) -> Dict:
        messages = [
            self.render_system_message(),
            self.render_human_message(task, context, events, trajectory),
        ]
        response = self.llm(messages)
        content = response.content if hasattr(response, "content") else str(response)

        thought, action_code = self.parse_action_response(content)

        program_name = "reflexion_action"
        if "async function" not in action_code and "await" in action_code:
            program_code = f"async function {program_name}(bot) {{\n{action_code}\n}}"
            exec_code = f"await {program_name}(bot);"
        else:
            program_code = action_code
            exec_code = action_code

        return {
            "thought": thought,
            "program_code": program_code,
            "program_name": program_name,
            "exec_code": exec_code,
            "raw_response": content,
        }

    def generate_self_reflection(
        self,
        task: str,
        trajectory: str,
        critique: str,
    ) -> str:
        """
        原 Reflexion 的 Self-Reflection 步骤。
        输入：失败轨迹 + Critic 反馈 → 输出自然语言反思
        """
        prompt = f"""You just failed the following Minecraft task.

Task: {task}

Previous trajectory:
{trajectory}

Critic feedback: {critique}

Write a concise self-reflection (2-4 sentences) that:
1. Identifies the key mistake
2. Explains why it failed
3. Suggests a concrete different strategy for the next attempt

Self-Reflection:"""

        messages = [
            SystemMessage(content="You are an expert at analyzing failures and improving strategies."),
            HumanMessage(content=prompt),
        ]
        response = self.llm(messages)
        reflection = response.content if hasattr(response, "content") else str(response)
        reflection = reflection.strip()
        print(f"\033[36m[Reflexion] Self-Reflection: {reflection[:200]}...\033[0m")
        return reflection

    def add_reflection(self, reflection: str):
        """写入 Episodic Memory（原论文机制）"""
        self.episodic_memory.append(reflection)
        print(f"[Reflexion] Memory size now: {len(self.episodic_memory)}")

    def update_llm_parameters(self, temperature=None, top_p=None):
        if temperature is not None:
            self.llm.temperature = temperature
        if top_p is not None:
            if not hasattr(self.llm, "model_kwargs") or self.llm.model_kwargs is None:
                self.llm.model_kwargs = {}
            self.llm.model_kwargs["top_p"] = top_p