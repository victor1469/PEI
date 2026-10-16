"""
Mock ReAct Agent for fair comparison with PEI (Voyager + Historical Compression + ACR + AIM).
核心逻辑严格遵循原 ReAct (Thought → Action → Observation) 循环。
使用与项目完全相同的 MockVoyagerEnv + 千问2.5 (Ollama)。
"""

import re
import time
from typing import List, Dict, Optional, Tuple

from langchain_openai import ChatOpenAI
from langchain.schema import HumanMessage, SystemMessage, AIMessage

import voyager.utils as U


class MockReActAgent:
    """
    纯 ReAct 风格 Agent（无 Historical Compression、无 Complexity Regulation、无 AIM）。
    用于与 PEI 进行公平对比。
    """

    def __init__(
        self,
        model_name: str = "qwen2.5-coder:7b",
        temperature: float = 0.0,
        openai_api_base: str = "http://localhost:11434/v1",
        openai_api_key: str = "local_test",
        max_react_steps: int = 6,
        ckpt_dir: str = "ckpt_react",
    ):
        self.llm = ChatOpenAI(
            model_name=model_name,
            temperature=temperature,
            openai_api_base=openai_api_base,
            openai_api_key=openai_api_key,
        )
        self.max_react_steps = max_react_steps
        self.ckpt_dir = ckpt_dir
        U.f_mkdir(ckpt_dir)

        # 原 ReAct 风格的 few-shot 示例（适配 Minecraft 代码生成）
        self.react_examples = """
You are a Minecraft agent that solves tasks by interleaving Thought and Action.

Format (strictly follow):
Thought 1: <your reasoning>
Action 1: <javascript code that uses the bot object>
Observation 1: <will be filled by environment>
Thought 2: ...
Action 2: ...
...

Available control primitives (examples):
- bot.chat("message")
- await bot.pathfinder.goto(new GoalNear(x, y, z, range))
- await digBlock(bot, "dirt")
- await craftItem(bot, "stick", 1)
- bot.lookAt(entity.position)
- bot.setControlState("jump", true)

Always end your response with an Action that is valid JavaScript using the bot object.
When the task is completed, still output a valid Action (even if it is just bot.chat("done")).
"""

    def render_system_message(self) -> SystemMessage:
        return SystemMessage(content=self.react_examples)

    def render_human_message(
        self,
        task: str,
        context: str,
        events: List,
        previous_trajectory: str = "",
    ) -> HumanMessage:
        """构建当前轮的 observation + 历史 trajectory。"""
        assert events and events[-1][0] == "observe", "Last event must be observe"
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
            f"Nearby blocks: {', '.join(obs.get('voxels', [])) or 'None'}\n"
            f"Nearby entities: {obs['status'].get('entities', {})}\n\n"
            f"Task: {task}\n"
            f"Context: {context}\n"
        )

        content = previous_trajectory + "\n" + observation if previous_trajectory else observation
        return HumanMessage(content=content)

    def parse_react_response(self, text: str) -> Tuple[str, str]:
        """
        解析 LLM 输出，提取最新的 Thought 和 Action。
        返回 (thought, action_code)
        """
        # 找最后一个 Thought / Action
        thought_match = re.findall(r"Thought\s*\d*:\s*(.*?)(?=\nAction|\Z)", text, re.DOTALL | re.IGNORECASE)
        action_match = re.findall(r"Action\s*\d*:\s*(.*?)(?=\nThought|\nObservation|\Z)", text, re.DOTALL | re.IGNORECASE)

        thought = thought_match[-1].strip() if thought_match else "No explicit thought."
        action = action_match[-1].strip() if action_match else ""

        # 清理可能的 markdown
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
        """
        执行一轮 ReAct：生成 Thought + Action。
        返回与原 ActionAgent 兼容的 dict。
        """
        messages = [
            self.render_system_message(),
            self.render_human_message(task, context, events, trajectory),
        ]

        response = self.llm(messages)
        content = response.content if hasattr(response, "content") else str(response)

        thought, action_code = self.parse_react_response(content)

        # 包装成与原 ActionAgent 兼容的格式
        program_name = "react_action"
        # 保证有一个 async 主函数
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

    def update_llm_parameters(self, temperature=None, top_p=None):
        """兼容接口（ReAct 本身不调节，但保持接口一致）"""
        if temperature is not None:
            self.llm.temperature = temperature
        if top_p is not None:
            if not hasattr(self.llm, "model_kwargs") or self.llm.model_kwargs is None:
                self.llm.model_kwargs = {}