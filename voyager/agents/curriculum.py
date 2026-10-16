from __future__ import annotations

import random
import re

import voyager.utils as U
from voyager.prompts import load_prompt
from voyager.utils.json_utils import fix_and_parse_json
from langchain_openai import ChatOpenAI
from langchain_community.embeddings import OllamaEmbeddings
from langchain.schema import HumanMessage, SystemMessage
from langchain_community.vectorstores import Chroma


class CurriculumAgent:
    def __init__(
        self,
        model_name="gpt-3.5-turbo",
        temperature=0,
        qa_model_name="gpt-3.5-turbo",
        qa_temperature=0,
        request_timout=120,
        ckpt_dir="ckpt",
        resume=False,
        mode="auto",
        warm_up=None,
        core_inventory_items: str | None = None,
        use_policy_reconstruction=False,
    ):

        self.llm = ChatOpenAI(
            model_name="qwen2.5-coder:7b",
            temperature=temperature,
            openai_api_base="http://localhost:11434/v1",
            openai_api_key="local_test"
        )
        
        self.qa_llm = ChatOpenAI(
            model_name=qa_model_name,
            temperature=qa_temperature,
            openai_api_base="http://localhost:11434/v1",  # ← 必须指向 Ollama
            openai_api_key="local_test"                   # ← 必须加
        )

        assert mode in [
            "auto",
            "manual",
        ], f"mode {mode} not supported"
        self.mode = mode
        self.use_policy_reconstruction = use_policy_reconstruction

        self.planning_depth = 1 

        # ========== Policy Reconstruction State (M_t) ==========
        self.compressed_policy_state = {
            "skill_tree_progress": {"max_tier_unlocked": -1, "tier_distribution": {}},
            "exploration_gradient": {"dominant_transitions": [], "exploration_momentum": "initial"},
            "failure_patterns": {"failure_rate": 0.0, "repeated_failures": [], "failure_distribution": {}},
            "capability_frontier": {},
            "policy_diversity_score": 0.0,
            "compression_ratio": 0,
        }
        self.policy_history = []
        self.reconstruction_count = 0
        # =======================================================
        self.ckpt_dir = ckpt_dir
        U.f_mkdir(f"{ckpt_dir}/curriculum/vectordb")
        if resume:
            print(f"\033[35mLoading Curriculum Agent from {ckpt_dir}/curriculum\033[0m")
            self.completed_tasks = U.load_json(
                f"{ckpt_dir}/curriculum/completed_tasks.json"
            )
            self.failed_tasks = U.load_json(f"{ckpt_dir}/curriculum/failed_tasks.json")
            self.qa_cache = U.load_json(f"{ckpt_dir}/curriculum/qa_cache.json")
        else:
            self.completed_tasks = []
            self.failed_tasks = []
            self.qa_cache = {}
            
        local_embeddings = OllamaEmbeddings(
            base_url="http://localhost:11434",
            model="bge-large"
        )
        
        # 3. 将原本的 OpenAIEmbeddings() 替换为刚才定义的 local_embeddings
        self.qa_cache_questions_vectordb = Chroma(
            collection_name="qa_cache_questions_vectordb",
            embedding_function=local_embeddings,
            persist_directory=f"{ckpt_dir}/curriculum/vectordb",
        )

        assert self.qa_cache_questions_vectordb._collection.count() == len(
            self.qa_cache
        ), (
            f"Curriculum Agent's qa cache question vectordb is not synced with qa_cache.json.\n"
            f"There are {self.qa_cache_questions_vectordb._collection.count()} questions in vectordb "
            f"but {len(self.qa_cache)} questions in qa_cache.json.\n"
            f"Did you set resume=False when initializing the agent?\n"
            f"You may need to manually delete the qa cache question vectordb directory for running from scratch.\n"
        )
        # if warm up not defined, initialize it as a dict, else, initialize all the missing value as a default value
        if not warm_up:
            warm_up = self.default_warmup
        self.warm_up = {}
        if "optional_inventory_items" in warm_up:
            assert core_inventory_items is not None
            self._core_inv_items_regex = re.compile(core_inventory_items)
            self.warm_up["optional_inventory_items"] = warm_up[
                "optional_inventory_items"
            ]
        else:
            self.warm_up["optional_inventory_items"] = 0
        for key in self.curriculum_observations:
            self.warm_up[key] = warm_up.get(key, self.default_warmup[key])
        self.warm_up["nearby_blocks"] = 0
        self.warm_up["inventory"] = 0
        self.warm_up["completed_tasks"] = 0
        self.warm_up["failed_tasks"] = 0

    @property
    def default_warmup(self):
        return {
            "context": 15,
            "biome": 10,
            "time": 15,
            "nearby_blocks": 0,
            "other_blocks": 10,
            "nearby_entities": 5,
            "health": 15,
            "hunger": 15,
            "position": 0,
            "equipment": 0,
            "inventory": 0,
            "optional_inventory_items": 7,
            "chests": 0,
            "completed_tasks": 0,
            "failed_tasks": 0,
        }

    @property
    def curriculum_observations(self):
        return [
            "context",
            "biome",
            "time",
            "nearby_blocks",
            "other_blocks",
            "nearby_entities",
            "health",
            "hunger",
            "position",
            "equipment",
            "inventory",
            "chests",
            "completed_tasks",
            "failed_tasks",
        ]

    @property
    def progress(self):
        return len(self.completed_tasks)

    def render_system_message(self):
        system_message = SystemMessage(content=load_prompt("curriculum"))
        assert isinstance(system_message, SystemMessage)
        return system_message

    def render_observation(self, *, events, chest_observation):
        assert events[-1][0] == "observe", "Last event must be observe"
        event = events[-1][1]
        biome = event["status"]["biome"]
        time_of_day = event["status"]["timeOfDay"]
        voxels = event["voxels"]
        block_records = event["blockRecords"]
        entities = event["status"]["entities"]
        health = event["status"]["health"]
        hunger = event["status"]["food"]
        position = event["status"]["position"]
        equipment = event["status"]["equipment"]
        inventory_used = event["status"]["inventoryUsed"]
        inventory = event["inventory"]

        if not any(
            "dirt" in block
            or "log" in block
            or "grass" in block
            or "sand" in block
            or "snow" in block
            for block in voxels
        ):
            biome = "underground"

        other_blocks = ", ".join(
            list(
                set(block_records).difference(set(voxels).union(set(inventory.keys())))
            )
        )

        other_blocks = other_blocks if other_blocks else "None"

        nearby_entities = (
            ", ".join([k for k, v in sorted(entities.items(), key=lambda x: x[1])])
            if entities
            else "None"
        )

        completed_tasks = (
            ", ".join(self.completed_tasks) if self.completed_tasks else "None"
        )
        failed_tasks = ", ".join(self.failed_tasks) if self.failed_tasks else "None"

        # filter out optional inventory items if required
        if self.progress < self.warm_up["optional_inventory_items"]:
            inventory = {
                k: v
                for k, v in inventory.items()
                if self._core_inv_items_regex.search(k) is not None
            }

        observation = {
            "context": "",
            "biome": f"Biome: {biome}\n\n",
            "time": f"Time: {time_of_day}\n\n",
            "nearby_blocks": f"Nearby blocks: {', '.join(voxels) if voxels else 'None'}\n\n",
            "other_blocks": f"Other blocks that are recently seen: {other_blocks}\n\n",
            "nearby_entities": f"Nearby entities: {nearby_entities}\n\n",
            "health": f"Health: {health:.1f}/20\n\n",
            "hunger": f"Hunger: {hunger:.1f}/20\n\n",
            "position": f"Position: x={position['x']:.1f}, y={position['y']:.1f}, z={position['z']:.1f}\n\n",
            "equipment": f"Equipment: {equipment}\n\n",
            "inventory": f"Inventory ({inventory_used}/36): {inventory if inventory else 'Empty'}\n\n",
            "chests": chest_observation,
            "completed_tasks": f"Completed tasks so far: {completed_tasks}\n\n",
            "failed_tasks": f"Failed tasks that are too hard: {failed_tasks}\n\n",
        }
        return observation

    def render_human_message(self, *, events, chest_observation, env_state=None):
        content = ""
        observation = self.render_observation(
            events=events, chest_observation=chest_observation
        )
        if self.progress >= self.warm_up["context"]:
            questions, answers = self.run_qa(
                events=events, chest_observation=chest_observation
            )
            i = 1
            for question, answer in zip(questions, answers):
                if "Answer: Unknown" in answer or "language model" in answer:
                    continue
                observation["context"] += f"Question {i}: {question}\n"
                observation["context"] += f"{answer}\n\n"
                i += 1
                if i > 5:
                    break

        for key in self.curriculum_observations:
            if self.progress >= self.warm_up[key]:
                if self.warm_up[key] != 0:
                    should_include = random.random() < 0.8
                else:
                    should_include = True
                if should_include:
                    content += observation[key]
        
        # ========== 新增：Policy Reconstruction 注入 ==========
        if self.use_policy_reconstruction and env_state is not None:
            pi_t = self.reconstruct_policy(env_state)
            policy_block = f"""

=== RECONSTRUCTED POLICY π_t ===
[Reconstructed from compressed memory M_t and environment E_t]

{pi_t}

CONSTRAINT: Propose the next task that DIRECTLY implements this policy.
The task must:
1. Continue the historical evolution trajectory (long-range consistency)
2. Adapt to the current biome/environment (adaptive specialization)
3. Respect the capability frontier (bounded exploration)
=== END POLICY ===
"""
            content += policy_block
        # =====================================================

        print(f"\033[35m****Curriculum Agent human message****\n{content}\033[0m")
        return HumanMessage(content=content)

    def propose_next_task(self, *, events, chest_observation, max_retries=5, env_state=None):
        # ========== PHASE 3: SIMPLE TASK MODE ==========
        SIMPLE_TASK_POOL = [
            {
                "task": "Move 10 blocks forward",
                "context": "Walk forward 10 blocks. Your position should increase by ~10 in one axis."
            },
            {
                "task": "Look at a nearby entity",
                "context": "Find and look at a nearby entity (spider, zombie, bat, or creeper)."
            },
            {
                "task": "Collect 1 dirt block",
                "context": "Find and collect 1 dirt block by mining it with bare hands."
            },
            {
                "task": "Chat 'Hello World'",
                "context": "Send a chat message: 'Hello World' using bot.chat()."
            },
            {
                "task": "Jump 5 times",
                "context": "Jump 5 times in succession."
            },
            {
                "task": "Rotate 90 degrees",
                "context": "Rotate your view 90 degrees clockwise."
            },
            {
                "task": "Check nearby blocks",
                "context": "Identify and list all nearby blocks within 5 blocks distance."
            },
            {
                "task": "Move to position x=50",
                "context": "Navigate to x-coordinate 50. Walk in the positive x direction."
            },
        ]
        
        # 前15个任务使用简单任务池
        if self.mode == "auto" and self.progress < 15:
            task_idx = self.progress % len(SIMPLE_TASK_POOL)
            task_data = SIMPLE_TASK_POOL[task_idx]
            print(f"\033[36m[SIMPLE TASK MODE] Task {self.progress + 1}: {task_data['task']}\033[0m")
            return task_data["task"], task_data["context"]

        # hard code task when inventory is almost full
        inventoryUsed = events[-1][1]["status"]["inventoryUsed"]
        if inventoryUsed >= 33:
            if chest_observation != "Chests: None\n\n":
                chests = chest_observation[8:-2].split("\n")
                for chest in chests:
                    content = chest.split(":")[1]
                    if content == " Unknown items inside" or content == " Empty":
                        position = chest.split(":")[0]
                        task = f"Deposit useless items into the chest at {position}"
                        context = (
                            f"Your inventory have {inventoryUsed} occupied slots before depositing. "
                            "After depositing, your inventory should only have 20 occupied slots. "
                            "You should deposit useless items such as andesite, dirt, cobblestone, etc. "
                            "Also, you can deposit low-level tools, "
                            "For example, if you have a stone pickaxe, you can deposit a wooden pickaxe. "
                            "Make sure the list of useless items are in your inventory "
                            "(do not list items already in the chest), "
                            "You can use bot.inventoryUsed() to check how many inventory slots are used."
                        )
                        return task, context
            if "chest" in events[-1][1]["inventory"]:
                task = "Place a chest"
                context = (
                    f"You have a chest in inventory, place it around you. "
                    f"If chests is not None, or nearby blocks contains chest, this task is success."
                )
            else:
                task = "Craft 1 chest"
                context = "Craft 1 chest with 8 planks of any kind of wood."
            return task, context

        messages = [
            self.render_system_message(),
            self.render_human_message(
                events=events, chest_observation=chest_observation, env_state=env_state
            ),
        ]

        if self.mode == "auto":
            return self.propose_next_ai_task(messages=messages, max_retries=max_retries)
        elif self.mode == "manual":
            return self.propose_next_manual_task()
        else:
            raise ValueError(f"Invalid curriculum agent mode: {self.mode}")


    def propose_next_ai_task(self, *, messages, max_retries=5):
        if max_retries == 0:
            raise RuntimeError("Max retries reached, failed to propose ai task.")
        curriculum = self.llm(messages).content
        print(f"\033[31m****Curriculum Agent ai message****\n{curriculum}\033[0m")
        try:
            response = self.parse_ai_message(curriculum)
            assert "next_task" in response
            context = self.get_task_context(response["next_task"])
            return response["next_task"], context
        except Exception as e:
            print(
                f"\033[35mError parsing curriculum response: {e}. Trying again!\033[0m"
            )
            return self.propose_next_ai_task(
                messages=messages,
                max_retries=max_retries - 1,
            )

    def parse_ai_message(self, message):
        task = ""
        for line in message.split("\n"):
            if line.startswith("Task:"):
                task = line[5:].replace(".", "").strip()
        assert task, "Task not found in Curriculum Agent response"
        return {"next_task": task}

    def propose_next_manual_task(self):
        confirmed = False
        task, context = "", ""
        while not confirmed:
            task = input("Enter task: ")
            context = input("Enter context: ")
            print(f"Task: {task}\nContext: {context}")
            confirmed = input("Confirm? (y/n)").lower() in ["y", ""]
        return task, context

    def update_exploration_progress(self, info):
        task = info["task"]
        if task.startswith("Deposit useless items into the chest at"):
            return
        
        success = info.get("success", False)
        
        if success:
            print(f"\033[35m✅ Completed task: {task}\033[0m")
            self.completed_tasks.append(task)
        else:
            print(f"\033[35m❌ Failed task: {task}\033[0m")
            self.failed_tasks.append(task)

        self.clean_up_tasks()


    def clean_up_tasks(self):
        updated_completed_tasks = []
        # record repeated failed tasks
        updated_failed_tasks = self.failed_tasks
        # dedup but keep order
        for task in self.completed_tasks:
            if task not in updated_completed_tasks:
                updated_completed_tasks.append(task)

        # remove completed tasks from failed tasks
        for task in updated_completed_tasks:
            while task in updated_failed_tasks:
                updated_failed_tasks.remove(task)

        self.completed_tasks = updated_completed_tasks
        self.failed_tasks = updated_failed_tasks

        # dump to json
        U.dump_json(
            self.completed_tasks, f"{self.ckpt_dir}/curriculum/completed_tasks.json"
        )
        U.dump_json(self.failed_tasks, f"{self.ckpt_dir}/curriculum/failed_tasks.json")

    # ============================================================
    #  HISTORICAL COMPRESSION  C(H_t) → M_t  (复用/扩展第一阶段)
    # ============================================================

    def compress_history(self) -> dict:
        """M_t = C(H_t)  将任务历史压缩为紧凑策略状态"""
        if not self.completed_tasks and not self.failed_tasks:
            return self.compressed_policy_state
        
        self.compressed_policy_state = {
            "skill_tree_progress": self._compress_skill_tree(),
            "exploration_gradient": self._compress_exploration_gradient(),
            "failure_patterns": self._compress_failure_patterns(),
            "capability_frontier": self._compress_capability_frontier(),
            "policy_diversity_score": self._compute_policy_diversity(),
            "compression_ratio": len(self.completed_tasks) + len(self.failed_tasks),
        }
        return self.compressed_policy_state

    def _compress_skill_tree(self) -> dict:
        tiers = {
            "wood": 0, "plank": 0, "stick": 0, "crafting table": 0,
            "stone": 1, "cobblestone": 1, "furnace": 1,
            "iron": 2, "iron ingot": 2, "gold": 2,
            "diamond": 3, "obsidian": 3, "netherite": 4,
        }
        tier_counts = {i: 0 for i in range(5)}
        max_tier = -1
        for task in self.completed_tasks:
            t = task.lower()
            for material, tier in tiers.items():
                if material in t:
                    tier_counts[tier] += 1
                    max_tier = max(max_tier, tier)
        return {
            "max_tier_unlocked": max_tier,
            "tier_distribution": tier_counts,
            "progression_vector": [tier_counts[i] for i in range(5)],
        }

    def _compress_exploration_gradient(self) -> dict:
        window = min(15, len(self.completed_tasks))
        recent = self.completed_tasks[-window:]
        gradients = []
        for i in range(len(recent) - 1):
            gradients.append({
                "from": self._categorize_task(recent[i]),
                "to": self._categorize_task(recent[i+1]),
            })
        from collections import Counter
        transitions = Counter([f"{g['from']}→{g['to']}" for g in gradients])
        return {
            "dominant_transitions": transitions.most_common(5),
            "exploration_momentum": self._compute_momentum(gradients),
        }

    def _compress_failure_patterns(self) -> dict:
        total = len(self.completed_tasks) + len(self.failed_tasks)
        fr = len(self.failed_tasks) / (total + 1e-6)
        from collections import Counter
        fail_dist = Counter([self._categorize_task(t) for t in self.failed_tasks])
        repeated = [t for t in set(self.failed_tasks) if self.failed_tasks.count(t) > 1]
        return {
            "failure_rate": round(fr, 3),
            "failure_distribution": dict(fail_dist),
            "repeated_failures": repeated[:5],
        }

    def _compress_capability_frontier(self) -> dict:
        from collections import Counter
        succ = Counter([self._categorize_task(t) for t in self.completed_tasks])
        fail = Counter([self._categorize_task(t) for t in self.failed_tasks])
        frontier = {}
        for cat in set(list(succ.keys()) + list(fail.keys())):
            s, f = succ.get(cat, 0), fail.get(cat, 0)
            tot = s + f
            sr = s / tot if tot > 0 else 0
            frontier[cat] = {
                "success_rate": round(sr, 2),
                "mastery_level": (
                    "mastered" if sr > 0.75 and s >= 3 else
                    "learning" if sr > 0.3 else
                    "struggling" if tot > 0 else "untouched"
                ),
                "attempts": tot,
            }
        return frontier

    def _compute_policy_diversity(self) -> float:
        if len(self.completed_tasks) < 2:
            return 0.0
        from collections import Counter
        import numpy as np
        cats = [self._categorize_task(t) for t in self.completed_tasks]
        counts = Counter(cats)
        total = len(cats)
        entropy = sum(-(c/total) * np.log2(c/total) for c in counts.values())
        max_e = np.log2(len(counts)) if len(counts) > 1 else 1
        return float(round(entropy / max_e, 3)) if max_e > 0 else 0.0

    def _categorize_task(self, task: str) -> str:
        t = task.lower()
        if any(w in t for w in ["mine", "ore", "log", "stone", "diamond", "iron", "coal", "gold", "dig"]):
            return "mining"
        elif any(w in t for w in ["craft", "make", "build", "table", "pickaxe", "sword", "axe", "shovel", "hoe", "armor", "chest", "smelt"]):
            return "crafting"
        elif any(w in t for w in ["kill", "defeat", "combat", "zombie", "skeleton", "creeper", "spider", "fight"]):
            return "combat"
        elif any(w in t for w in ["explore", "find", "discover", "biome", "cave", "village"]):
            return "exploration"
        elif any(w in t for w in ["farm", "cook", "food", "eat", "fish", "wheat", "bread"]):
            return "survival"
        return "other"

    def _compute_momentum(self, gradients: list) -> str:
        if not gradients:
            return "initial"
        recent = gradients[-5:] if len(gradients) >= 5 else gradients
        to_cats = [g["to"] for g in recent]
        unique = len(set(to_cats))
        if unique == 1 and len(to_cats) >= 3:
            return f"focused_{to_cats[0]}"
        elif unique >= len(to_cats) * 0.8:
            return "diverse"
        return "mixed"

    # ============================================================
    #  POLICY RECONSTRUCTION  R(M_t, E_t) → π_t
    # ============================================================

    def reconstruct_policy(self, env_state: dict) -> str:
        """π_t = R(M_t, E_t)  重构适应性策略"""
        if not self.use_policy_reconstruction:
            return ""
        
        M_t = self.compress_history()  # 确保 M_t 最新
        E_t = env_state
        
        inventory = E_t.get("inventory", {})
        biome = E_t.get("biome", "unknown")
        health = E_t.get("health", 20)
        nearby_blocks = E_t.get("nearby_blocks", [])
        
        strategies = []

        # Rule 1: 失败率调节（稳定性）
        fr = M_t["failure_patterns"]["failure_rate"]
        if fr > 0.5:
            strategies.append("stability_recovery: return to mastered skills")
        elif fr > 0.3:
            strategies.append("scaffolding: reduce difficulty, consolidate")

        # Rule 2: 多样性调节（复杂度增长）
        div = M_t["policy_diversity_score"]
        if div < 0.25 and len(self.completed_tasks) > 8:
            strategies.append("diversification: explore underrepresented categories")

        # Rule 3: 能力边界驱动
        frontier = M_t["capability_frontier"]
        learning = [c for c, info in frontier.items() if info["mastery_level"] == "learning"]
        struggling = [c for c, info in frontier.items() if info["mastery_level"] == "struggling"]
        mastered = [c for c, info in frontier.items() if info["mastery_level"] == "mastered"]
        if learning:
            strategies.append(f"progression: advance {learning[:2]}")
        if struggling and mastered:
            strategies.append(f"bridge: use {mastered[:2]} to approach {struggling[:2]}")

        # Rule 4: 技能树驱动
        max_tier = M_t["skill_tree_progress"]["max_tier_unlocked"]
        if max_tier < 0:
            strategies.append("foundation: acquire wood tools")
        elif max_tier < 1:
            strategies.append("advancement: progress to stone tier")
        elif max_tier < 2:
            strategies.append("mastery: develop iron-tier capabilities")
        elif max_tier < 3:
            strategies.append("expertise: aim for diamond-tier")

        # Rule 5: 环境特化 —— Prediction 3 核心！
        b = biome.lower()
        if "desert" in b:
            strategies.append("env_adapt_desert: exploit sand/cactus, seek underground")
        elif "forest" in b:
            strategies.append("env_adapt_forest: leverage wood abundance")
        elif "plains" in b:
            strategies.append("env_adapt_plains: farming & exploration")
        elif "cave" in b or any(x in str(nearby_blocks).lower() for x in ["coal_ore", "iron_ore"]):
            strategies.append("env_adapt_cave: prioritize mining & lighting")
        elif "ocean" in b:
            strategies.append("env_adapt_ocean: fishing & coastal resources")

        # Rule 6: 生存状态
        if health < 10:
            strategies.append("survival_priority: restore health first")

        # Rule 7: 动量继承（长程一致性）
        momentum = M_t["exploration_gradient"]["exploration_momentum"]
        if "focused" in momentum:
            cat = momentum.replace("focused_", "")
            strategies.append(f"momentum: maintain depth in {cat}")

        policy_text = " | ".join(strategies) if strategies else "open_exploration: balanced discovery"
        
        self.reconstruction_count += 1
        self.policy_history.append({
            "step": self.reconstruction_count,
            "M_t": M_t,
            "E_t_summary": {"biome": biome, "items": len(inventory), "health": health},
            "pi_t": policy_text,
        })
        if len(self.policy_history) > 100:
            self.policy_history = self.policy_history[-50:]
        
        return policy_text

    def decompose_task(self, task, events):
        messages = [
            SystemMessage(
                content=load_prompt("curriculum_task_decomposition"),
            ),
            self.render_human_message(events=events, chest_observation=""),
            HumanMessage(content=f"Final task: {task}"),
        ]
        print(
            f"\033[31m****Curriculum Agent task decomposition****\nFinal task: {task}\033[0m"
        )
        response = self.llm(messages).content
        print(f"\033[31m****Curriculum Agent task decomposition****\n{response}\033[0m")
        return fix_and_parse_json(response)

    def run_qa(self, *, events, chest_observation):
        questions_new, _ = self.run_qa_step1_ask_questions(
            events=events, chest_observation=chest_observation
        )
        questions = []
        answers = []
        for question in questions_new:
            if self.qa_cache_questions_vectordb._collection.count() > 0:
                docs_and_scores = (
                    self.qa_cache_questions_vectordb.similarity_search_with_score(
                        question, k=1
                    )
                )
                if docs_and_scores and docs_and_scores[0][1] < 0.05:
                    question_cached = docs_and_scores[0][0].page_content
                    assert question_cached in self.qa_cache
                    answer_cached = self.qa_cache[question_cached]
                    questions.append(question_cached)
                    answers.append(answer_cached)
                    continue
            answer = self.run_qa_step2_answer_questions(question=question)
            assert question not in self.qa_cache
            self.qa_cache[question] = answer
            self.qa_cache_questions_vectordb.add_texts(
                texts=[question],
            )
            U.dump_json(self.qa_cache, f"{self.ckpt_dir}/curriculum/qa_cache.json")
            self.qa_cache_questions_vectordb.persist()
            questions.append(question)
            answers.append(answer)
        assert len(questions_new) == len(questions) == len(answers)
        return questions, answers

    def get_task_context(self, task):
        # if include ore in question, gpt will try to use tool with skill touch enhancement to mine
        question = (
            f"How to {task.replace('_', ' ').replace(' ore', '').replace(' ores', '').replace('.', '').strip().lower()}"
            f" in Minecraft?"
        )
        if question in self.qa_cache:
            answer = self.qa_cache[question]
        else:
            answer = self.run_qa_step2_answer_questions(question=question)
            self.qa_cache[question] = answer
            self.qa_cache_questions_vectordb.add_texts(
                texts=[question],
            )
            U.dump_json(self.qa_cache, f"{self.ckpt_dir}/curriculum/qa_cache.json")
            self.qa_cache_questions_vectordb.persist()
        context = f"Question: {question}\n{answer}"
        return context

    def render_system_message_qa_step1_ask_questions(self):
        return SystemMessage(content=load_prompt("curriculum_qa_step1_ask_questions"))

    def render_human_message_qa_step1_ask_questions(self, *, events, chest_observation):
        observation = self.render_observation(
            events=events, chest_observation=chest_observation
        )
        content = ""
        for key in self.curriculum_observations:
            content += observation[key]
        return HumanMessage(content=content)

    def run_qa_step1_ask_questions(self, *, events, chest_observation):
        biome = events[-1][1]["status"]["biome"].replace("_", " ")
        questions = [
            f"What are the blocks that I can find in the {biome} in Minecraft?",
            f"What are the items that I can find in the {biome} in Minecraft?",
            f"What are the mobs that I can find in the {biome} in Minecraft?",
        ]
        concepts = [biome, biome, biome]
        messages = [
            self.render_system_message_qa_step1_ask_questions(),
            self.render_human_message_qa_step1_ask_questions(
                events=events, chest_observation=chest_observation
            ),
        ]
        qa_response = self.qa_llm(messages).content
        try:
            # Regex pattern to extract question and concept pairs
            pattern = r"Question \d+: (.+)\nConcept \d+: (.+)"
            # Extracting all question and concept pairs from the text
            pairs = re.findall(pattern, qa_response)
            # Storing each question and concept in separate lists
            questions_new = [pair[0] for pair in pairs]
            concepts_new = [pair[1] for pair in pairs]
            assert len(questions_new) == len(concepts_new)
            questions.extend(questions_new)
            concepts.extend(concepts_new)
        except Exception as e:
            print(
                f"\033[35mError parsing curriculum response for "
                f"QA step 1 ask questions: {e}.\033[0m"
            )
        return questions, concepts

    def render_system_message_qa_step2_answer_questions(self):
        return SystemMessage(
            content=load_prompt("curriculum_qa_step2_answer_questions")
        )

    def render_human_message_qa_step2_answer_questions(self, question):
        content = f"Question: {question}"
        return HumanMessage(content=content)

    def run_qa_step2_answer_questions(self, question):
        messages = [
            self.render_system_message_qa_step2_answer_questions(),
            self.render_human_message_qa_step2_answer_questions(question=question),
        ]
        print(f"\033[35mCurriculum Agent Question: {question}\033[0m")
        qa_answer = self.qa_llm(messages).content
        print(f"\033[31mCurriculum Agent {qa_answer}\033[0m")
        return qa_answer
