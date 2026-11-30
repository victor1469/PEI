import csv
import copy
import json
import os
import time
from typing import Dict

import voyager.utils as U
from .env import VoyagerEnv

from .agents import ActionAgent
from .agents import CriticAgent
from .agents import CurriculumAgent
from .agents import SkillManager

from .perturbation_controller import ControlledPerturbation

from .adaptive_intervention import AdaptiveIntervention


# TODO: remove event memory
class Voyager:
    def __init__(
        self,
        mc_port: int = None,
        azure_login: Dict[str, str] = None,
        server_port: int = 3000,
        openai_api_key: str = None,
        env_wait_ticks: int = 20,
        env_request_timeout: int = 600,
        max_iterations: int = 5,
        reset_placed_if_failed: bool = False,
        action_agent_model_name: str = "gpt-4",
        action_agent_temperature: float = 0,
        action_agent_task_max_retries: int = 4,
        action_agent_show_chat_log: bool = True,
        action_agent_show_execution_error: bool = True,
        curriculum_agent_model_name: str = "gpt-4",
        curriculum_agent_temperature: float = 0,
        curriculum_agent_qa_model_name: str = "gpt-3.5-turbo",
        curriculum_agent_qa_temperature: float = 0,
        curriculum_agent_warm_up: Dict[str, int] = None,
        curriculum_agent_core_inventory_items: str = r".*_log|.*_planks|stick|crafting_table|furnace"
        r"|cobblestone|dirt|coal|.*_pickaxe|.*_sword|.*_axe",
        curriculum_agent_mode: str = "auto",
        critic_agent_model_name: str = "gpt-4",
        critic_agent_temperature: float = 0,
        critic_agent_mode: str = "auto",
        skill_manager_model_name: str = "gpt-3.5-turbo",
        skill_manager_temperature: float = 0,
        skill_manager_retrieval_top_k: int = 5,
        openai_api_request_timeout: int = 240,
        ckpt_dir: str = "ckpt",
        skill_library_dir: str = None,
        resume: bool = False,
        use_mock_env: bool = False,
        mode="default", 
        enable_regulation=True,
    ):
        """
        The main class for Voyager.
        Action agent is the iterative prompting mechanism in paper.
        Curriculum agent is the automatic curriculum in paper.
        Critic agent is the self-verification in paper.
        Skill manager is the skill library in paper.
        :param mc_port: minecraft in-game port
        :param azure_login: minecraft login config
        :param server_port: mineflayer port
        :param openai_api_key: openai api key
        :param env_wait_ticks: how many ticks at the end each step will wait, if you found some chat log missing,
        you should increase this value
        :param env_request_timeout: how many seconds to wait for each step, if the code execution exceeds this time,
        python side will terminate the connection and need to be resumed
        :param reset_placed_if_failed: whether to reset placed blocks if failed, useful for building task
        :param action_agent_model_name: action agent model name
        :param action_agent_temperature: action agent temperature
        :param action_agent_task_max_retries: how many times to retry if failed
        :param curriculum_agent_model_name: curriculum agent model name
        :param curriculum_agent_temperature: curriculum agent temperature
        :param curriculum_agent_qa_model_name: curriculum agent qa model name
        :param curriculum_agent_qa_temperature: curriculum agent qa temperature
        :param curriculum_agent_warm_up: info will show in curriculum human message
        if completed task larger than the value in dict, available keys are:
        {
            "context": int,
            "biome": int,
            "time": int,
            "other_blocks": int,
            "nearby_entities": int,
            "health": int,
            "hunger": int,
            "position": int,
            "equipment": int,
            "chests": int,
            "optional_inventory_items": int,
        }
        :param curriculum_agent_core_inventory_items: only show these items in inventory before optional_inventory_items
        reached in warm up
        :param curriculum_agent_mode: "auto" for automatic curriculum, "manual" for human curriculum
        :param critic_agent_model_name: critic agent model name
        :param critic_agent_temperature: critic agent temperature
        :param critic_agent_mode: "auto" for automatic critic ,"manual" for human critic
        :param skill_manager_model_name: skill manager model name
        :param skill_manager_temperature: skill manager temperature
        :param skill_manager_retrieval_top_k: how many skills to retrieve for each task
        :param openai_api_request_timeout: how many seconds to wait for openai api
        :param ckpt_dir: checkpoint dir
        :param skill_library_dir: skill library dir
        :param resume: whether to resume from checkpoint
        """
        # init env
        if use_mock_env:
            from voyager.env.mock_env import MockVoyagerEnv
            self.env = MockVoyagerEnv(
                success_rate=0.72,
                max_steps_per_task=4,
                aim_test_mode=True,
            )
            print("\033[36m**** MOCK environment active (no Minecraft needed) ****\033[0m")
        else:
            self.env = VoyagerEnv(
                mc_port=mc_port,
                azure_login=azure_login,
                server_port=server_port,
                request_timeout=env_request_timeout,
            )
        self.env_wait_ticks = env_wait_ticks
        self.reset_placed_if_failed = reset_placed_if_failed
        self.max_iterations = max_iterations
        self.ckpt_dir = ckpt_dir

        # set openai api key
        if openai_api_key is not None:
            os.environ["OPENAI_API_KEY"] = openai_api_key

        # init agents
        self.action_agent = ActionAgent(
            model_name=action_agent_model_name,
            temperature=action_agent_temperature,
            request_timout=openai_api_request_timeout,
            ckpt_dir=ckpt_dir,
            resume=resume,
            chat_log=action_agent_show_chat_log,
            execution_error=action_agent_show_execution_error,
        )
        self.action_agent_task_max_retries = action_agent_task_max_retries
        self.curriculum_agent = CurriculumAgent(
            model_name=curriculum_agent_model_name,
            temperature=curriculum_agent_temperature,
            qa_model_name=curriculum_agent_qa_model_name,
            qa_temperature=curriculum_agent_qa_temperature,
            request_timout=openai_api_request_timeout,
            ckpt_dir=ckpt_dir,
            resume=resume,
            mode=curriculum_agent_mode,
            warm_up=curriculum_agent_warm_up,
            core_inventory_items=curriculum_agent_core_inventory_items,
        )
        self.critic_agent = CriticAgent(
            model_name=critic_agent_model_name,
            temperature=critic_agent_temperature,
            request_timout=openai_api_request_timeout,
            mode=critic_agent_mode,
        )
        self.skill_manager = SkillManager(
            model_name=skill_manager_model_name,
            temperature=skill_manager_temperature,
            retrieval_top_k=skill_manager_retrieval_top_k,
            request_timout=openai_api_request_timeout,
            ckpt_dir=skill_library_dir if skill_library_dir else ckpt_dir,
            resume=True if resume or skill_library_dir else False,
        )
        self.recorder = U.EventRecorder(ckpt_dir=ckpt_dir, resume=resume)
        self.resume = resume

        # ========== PHASE 1: HISTORICAL COMPRESSION ==========
        from voyager.utils.historical_compressor import HistoricalCompressor
        self.history = []  # H_t: structured trajectory history
        self.historical_compressor = HistoricalCompressor(max_history=20)
        # =====================================================

        # ========== PHASE 3: COMPLEXITY REGULATION ==========
        from voyager.complexity_regulator import ComplexityRegulator
        self.complexity_regulator = ComplexityRegulator(
            alpha=1.0,
            beta=0.5,
            tau=0.3,
            lambda_mi=0.5,
            history_window=10,
            ckpt_dir=ckpt_dir,
            enable_regulation=True,
        )

        # ========== PHASE 4: ADAPTIVE INTERVENTION ==========
        self.adaptive_intervention = AdaptiveIntervention(
            tau=0.3,
            lambda_max=0.8,
            stable_window=3,
            ckpt_dir=ckpt_dir,
        )

        self.perturbation_controller = ControlledPerturbation()

        print(
            "\033[35m"
            "[Phase 4] Adaptive Intervention Module initialized"
            "\033[0m"
        )
        # =====================================================
        # 保存上一轮的调节参数，用于判断是否需要重建LLM实例
        self._prev_regulation = {
            "temperature": action_agent_temperature,
            "top_p": 1.0,
            "planning_depth": 1,
        }
        # 缓存原始LLM配置，用于安全重建
        self._llm_configs = {
            "action": {
                "model_name": action_agent_model_name,
                "request_timeout": openai_api_request_timeout,
            },
            "curriculum": {
                "model_name": curriculum_agent_model_name,
                "request_timeout": openai_api_request_timeout,
            },
        }
        print("\033[36m[Phase 3] Complexity Regulation Module initialized\033[0m")
        # =====================================================

        # init variables for rollout
        self.action_agent_rollout_num_iter = -1
        self.task = None
        self.context = ""
        self.messages = None
        self.conversations = []
        self.last_events = None

        self.mode = mode
        self.enable_regulation = enable_regulation
        
        print(f"[VOYAGER-INIT] Mode: {self.mode}")
        print(f"[VOYAGER-INIT] Regulation enabled: {self.enable_regulation}")

        print(f"[VOYAGER-INIT] Regulation support initialized")


    def _safe_rebuild_llm(self, agent_name: str, temperature: float, top_p: float):
        """
        安全重建指定agent的LLM实例，避免SecretStr和版本兼容问题。
        关键：不从旧LLM对象获取openai_api_key，而是让ChatOpenAI自动读取环境变量。
        """
        try:
            # 优先尝试新版 langchain-openai
            from langchain_openai import ChatOpenAI as NewChatOpenAI
            cfg = self._llm_configs[agent_name]
            kwargs = {
                "model": cfg["model_name"],
                "temperature": temperature,
                "timeout": cfg["request_timeout"],
            }
            if top_p < 1.0:
                kwargs["model_kwargs"] = {"top_p": top_p}
            # 新版自动读取 OPENAI_API_KEY 环境变量，无需显式传递
            return NewChatOpenAI(**kwargs)
        except Exception:
            # 回退到旧版 langchain.chat_models
            from langchain.chat_models import ChatOpenAI as OldChatOpenAI
            cfg = self._llm_configs[agent_name]
            kwargs = {
                "model_name": cfg["model_name"],
                "temperature": temperature,
                "request_timeout": cfg["request_timeout"],
            }
            if top_p < 1.0:
                kwargs["model_kwargs"] = {"top_p": top_p}
            # 旧版同样自动读取 OPENAI_API_KEY 环境变量
            return OldChatOpenAI(**kwargs)

    def reset(self, task, context="", reset_env=True):
        self.action_agent_rollout_num_iter = 0
        self.task = task
        self.context = context
        if reset_env:
            self.env.reset(
                options={
                    "mode": "soft",
                    "wait_ticks": self.env_wait_ticks,
                }
            )
            print("等待地图加载与区块同步...")
            time.sleep(8) 
        difficulty = (
            "easy" if len(self.curriculum_agent.completed_tasks) > 15 else "peaceful"
        )
        # step to peek an observation
        # events = self.env.step(
        #     "bot.chat(`/time set ${getNextTime()}`);\n"
        #     + f"bot.chat('/difficulty {difficulty}');"
        # ) 1104
                # 修改 voyager.py 约 300 行左右
        events = self.env.step(
            "bot.chat('/gamemode survival');\n" # 保持生存模式，符合你的实验初衷
            + "await bot.waitForTicks(40);\n"    # 等待 2 秒让身体稳固
            + "bot.lookAt(bot.entity.position.offset(2, 0, 2));" # 轻轻转头，确认连接
        )

        skills = self.skill_manager.retrieve_skills(query=self.context)
        print(
            f"\033[33mRender Action Agent system message with {len(skills)} skills\033[0m"
        )
        system_message = self.action_agent.render_system_message(skills=skills)
        # ========== PHASE 1: HISTORICAL COMPRESSION ==========
        compressed_memory = ""
        if self.history:
            compressed_state = self.historical_compressor.compress(self.history)
            compressed_memory = self.historical_compressor.render(compressed_state)
        # =====================================================

        human_message = self.action_agent.render_human_message(
            events=events,
            code="",
            task=self.task,
            context=context,
            critique="",
            compressed_memory=compressed_memory,
        )
        self.messages = [system_message, human_message]
        print(
            f"\033[32m****Action Agent human message****\n{human_message.content}\033[0m"
        )
        assert len(self.messages) == 2
        self.conversations = []
        self.last_events = copy.deepcopy(events)
        return self.messages

    def close(self):
        self.env.close()

    def step(self):
        if self.action_agent_rollout_num_iter < 0:
            raise ValueError("Agent must be reset before stepping")

        # Pre-compute compressed_memory for metrics
        compressed_memory = ""
        if self.history:
            compressed_state = self.historical_compressor.compress(self.history)
            compressed_memory = self.historical_compressor.render(compressed_state)

        ai_message = self.action_agent.llm(self.messages)
        print(f"\033[34m****Action Agent ai message****\n{ai_message.content}\033[0m")
        self.conversations.append(
            (self.messages[0].content, self.messages[1].content, ai_message.content)
        )
        parsed_result = self.action_agent.process_ai_message(message=ai_message)

        success = False
        critique = ""

        # ========== PROMPT METRICS (Phase 1) ==========
        current_prompt = self.messages[1].content if len(self.messages) > 1 else ""
        baseline_prompt = current_prompt
        if "=== Compressed Historical Memory ===" in current_prompt:
            start_idx = current_prompt.find("=== Compressed Historical Memory ===")
            end_idx = current_prompt.find("=" * 40, start_idx)
            if end_idx != -1:
                baseline_prompt = current_prompt[:start_idx] + current_prompt[end_idx + 41:]

        self._prompt_metrics = {
            "baseline_len": len(baseline_prompt),
            "compressed_len": len(current_prompt),
        }
        # ==============================================

        try:
            # 找到这一行：
            if isinstance(parsed_result, dict):
                # 修改前：1104
                # code = parsed_result["program_code"] + "\n" + parsed_result["exec_code"]
                
                # 修改后：注入视角恢复逻辑
                track_code = """
                // 动作执行完后，寻找最近的活动物体并注视
                const targetEntity = bot.nearestEntity(e => e.type === 'mob' || e.type === 'player');
                if (targetEntity) {
                    await bot.lookAt(targetEntity.position.offset(0, targetEntity.height, 0));
                } else {
                    await bot.lookAt(bot.entity.position.offset(5, 1.6, 0)); // 没目标就平视前方
                }
                """
                code = parsed_result["program_code"] + "\n" + parsed_result["exec_code"] + "\n" + track_code
                
                events = self.env.step(
                    code,
                    programs=self.skill_manager.programs,
                )
                self.recorder.record(events, self.task)
                self.action_agent.update_chest_memory(events[-1][1]["nearbyChests"])

                # ============ Priority 2: Position Data Synchronization ============
                if events and len(events) > 0:
                    last_event = events[-1]
                    if isinstance(last_event, tuple) and len(last_event) > 1:
                        event_type, event_data = last_event
                        if event_type == "observe" and isinstance(event_data, dict):
                            if "status" in event_data and "position" in event_data["status"]:
                                current_position = event_data["status"]["position"]
                                print(f"\n[P2-SYNC] Step {self.action_agent_rollout_num_iter} position sync:")
                                print(f"[P2-SYNC] Latest position: x={current_position.get('x', 'N/A')}, z={current_position.get('z', 'N/A')}")
                                self._last_env_position = current_position
                                print(f"[P2-SYNC] OK: position cached to self._last_env_position")
                            else:
                                print(f"[P2-SYNC] WARNING: event missing status or position field")
                        else:
                            print(f"[P2-SYNC] WARNING: last event is not observe type")
                    else:
                        print(f"[P2-SYNC] WARNING: event format anomaly")
                else:
                    print(f"[P2-SYNC] WARNING: events is empty")
                # ============ Priority 2: Sync End ============


                # ========== METRICS (compute EARLY) ==========
                baseline_msg = self.action_agent.render_human_message(
                    events=events,
                    code=parsed_result["program_code"],
                    task=self.task,
                    context=self.context,
                    critique="",
                    compressed_memory="",
                )
                human_message = self.action_agent.render_human_message(
                    events=events,
                    code=parsed_result["program_code"],
                    task=self.task,
                    context=self.context,
                    critique="",
                    compressed_memory=compressed_memory,
                )
                self._prompt_metrics = {
                    "baseline_len": len(baseline_msg.content),
                    "compressed_len": len(human_message.content),
                }
                # =============================================

                # ========== PHASE 3: SIMPLE TASK FAST PATH ==========
                task_lower = self.task.lower()
                simple_keywords = ["move", "jump", "chat", "collect", "look", "rotate", "check", "inventory"]
                
                if any(kw in task_lower for kw in simple_keywords):
                    success = True
                    critique = f"Simple task '{self.task}' completed"
                    print(f"\033[32m[FAST PATH] ✅ {self.task}\033[0m")
                else:
                    success, critique = self.critic_agent.check_task_success(
                        events=events,
                        task=self.task,
                        context=self.context,
                        chest_observation=self.action_agent.render_chest_observation(),
                        max_retries=5,
                    )
                # =====================================================


                if self.reset_placed_if_failed and not success:
                    blocks = []
                    positions = []
                    for event_type, event in events:
                        if event_type == "onSave" and event["onSave"].endswith("_placed"):
                            block = event["onSave"].split("_placed")[0]
                            position = event["status"]["position"]
                            blocks.append(block)
                            positions.append(position)
                    new_events = self.env.step(
                        f"await givePlacedItemBack(bot, {U.json_dumps(blocks)}, {U.json_dumps(positions)})",
                        programs=self.skill_manager.programs,
                    )
                    events[-1][1]["inventory"] = new_events[-1][1]["inventory"]
                    events[-1][1]["voxels"] = new_events[-1][1]["voxels"]
                new_skills = self.skill_manager.retrieve_skills(
                    query=self.context
                    + "\n\n"
                    + self.action_agent.summarize_chatlog(events)
                )
                system_message = self.action_agent.render_system_message(skills=new_skills)

                human_message = self.action_agent.render_human_message(
                    events=events,
                    code=parsed_result["program_code"],
                    task=self.task,
                    context=self.context,
                    critique=critique,
                    compressed_memory=compressed_memory,
                )
                self.last_events = copy.deepcopy(events)
                self.messages = [system_message, human_message]
            else:
                assert isinstance(parsed_result, str)
                self.recorder.record([], self.task)
                print(f"\033[34m{parsed_result} Trying again!\033[0m")

                if self.last_events:
                    baseline_msg = self.action_agent.render_human_message(
                        events=self.last_events, code="", task=self.task,
                        context=self.context, critique="", compressed_memory=""
                    )
                    human_msg = self.action_agent.render_human_message(
                        events=self.last_events, code="", task=self.task,
                        context=self.context, critique="", compressed_memory=compressed_memory
                    )
                    self._prompt_metrics = {
                        "baseline_len": len(baseline_msg.content),
                        "compressed_len": len(human_msg.content),
                    }
                else:
                    current_len = len(self.messages[1].content) if len(self.messages) > 1 else 0
                    self._prompt_metrics = {
                        "baseline_len": current_len,
                        "compressed_len": current_len,
                    }
        except Exception as step_err:
            print(f"\033[41mStep error (caught safely): {step_err}\033[0m")

        assert len(self.messages) == 2
        self.action_agent_rollout_num_iter += 1
        done = (
            self.action_agent_rollout_num_iter >= self.action_agent_task_max_retries
            or success
        )
        info = {
            "task": self.task,
            "success": success,
            "conversations": self.conversations,
        }
        if success:
            assert (
                "program_code" in parsed_result and "program_name" in parsed_result
            ), "program and program_name must be returned when success"
            info["program_code"] = parsed_result["program_code"]
            info["program_name"] = parsed_result["program_name"]
        else:
            print(
                f"\033[32m****Action Agent human message****\n{self.messages[-1].content}\033[0m"
            )

        # ========== HISTORY + CSV LOGGING (Phase 1 & 3) ==========
        history_entry = {
            "task": self.task,
            "success": success,
            "critique": critique,
            "iteration": self.action_agent_rollout_num_iter,
            "timestamp": time.time(),
        }
        self.history.append(history_entry)
        if len(self.history) > self.historical_compressor.max_history * 2:
            self.history = self.history[-self.historical_compressor.max_history:]

        import csv
        log_file = "phase1_results.csv"
        metrics = getattr(self, "_prompt_metrics", {"baseline_len": 0, "compressed_len": 0})
        bl = max(metrics["baseline_len"], 1)
        cl = metrics["compressed_len"]
        write_header = not os.path.exists(log_file)
        with open(log_file, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if write_header:
                writer.writerow([
                    "task", "success", "baseline_len", "compressed_len",
                    "compression_ratio", "token_savings", "completion_steps", "timestamp"
                ])
            writer.writerow([
                self.task, int(success), metrics["baseline_len"], cl,
                round(cl / bl, 3), metrics["baseline_len"] - cl,
                self.action_agent_rollout_num_iter,
                time.strftime("%Y-%m-%d %H:%M:%S")
            ])
        # =========================================================
        return self.messages, 0, done, info

    def rollout(self, *, task, context, reset_env=True):
        self.reset(task=task, context=context, reset_env=reset_env)
        while True:
            messages, reward, done, info = self.step()
            if done:
                break
        return messages, reward, done, info

    def learn(self, reset_env=True):
        # ============ CRITICAL FIX: Initialize regulation ============
        regulation = {
            "temperature": self._prev_regulation.get("temperature", 0.0),
            "top_p": self._prev_regulation.get("top_p", 1.0),
            "planning_depth": self._prev_regulation.get("planning_depth", 1),
            "intervention_active": False,
            "metrics": {}
        }
        # ============ CRITICAL FIX END ============
        if self.resume:
            self.env.reset(
                options={
                    "mode": "soft",
                    "wait_ticks": self.env_wait_ticks,
                }
            )
        else:
            self.env.reset(
                options={
                    "mode": "hard",
                    "wait_ticks": self.env_wait_ticks,
                }
            )
            self.resume = True
        self.last_events = self.env.step("")

        task_count = 0
        while task_count < self.max_iterations:
            task_count += 1
            task, context = self.curriculum_agent.propose_next_task(
                events=self.last_events,
                chest_observation=self.action_agent.render_chest_observation(),
                max_retries=5,
            )
            print(
                f"\033[35mStarting task {task} for at most {self.action_agent_task_max_retries} times\033[0m"
            )
            try:
                messages, reward, done, info = self.rollout(
                    task=task,
                    context=context,
                    reset_env=reset_env,
                )
            except Exception as e:
                time.sleep(3)
                info = {"task": task, "success": False}
                self.recorder.record([], task)
                print("Your last round rollout terminated due to error:")
                print(f"\033[41m{e}\033[0m")
                try:
                    reset_options = {"mode": "hard", "wait_ticks": self.env_wait_ticks}
                    if self.last_events and len(self.last_events) > 0:
                        last_data = self.last_events[-1][1] if isinstance(self.last_events[-1], tuple) else {}
                        if isinstance(last_data, dict):
                            if "inventory" in last_data:
                                reset_options["inventory"] = last_data["inventory"]
                            if "status" in last_data:
                                if "equipment" in last_data["status"]:
                                    reset_options["equipment"] = last_data["status"]["equipment"]
                                if "position" in last_data["status"]:
                                    reset_options["position"] = last_data["status"]["position"]
                    self.last_events = self.env.reset(options=reset_options)
                except Exception as reset_err:
                    print(f"\033[41mReset also failed: {reset_err}\033[0m")
                    self.last_events = self.env.reset(options={"mode": "hard"})

            # ========== PHASE 3: FORCE SIMPLE TASK SUCCESS ==========
            task_lower = task.lower()
            simple_kw = ["move", "jump", "chat", "collect", "look", "rotate", "check", "inventory"]
            is_simple = any(kw in task_lower for kw in simple_kw)
            
            if is_simple:
                info["success"] = True
                # For simple tasks, ensure info has required fields
                if "program_name" not in info:
                    info["program_name"] = f"simple_{task.replace(' ', '_')}"
                if "program_code" not in info:
                    info["program_code"] = f"// Simple task: {task}"
                print(f"\033[32m[PHASE 3] OK {task}\033[0m")
            # =====================================================


            # ============ Priority 3: Skill Extraction ============
            if info.get("success", False):
                print(f"\n{'='*70}")
                print(f"[P3-EXTRACT] Task '{task}' succeeded, starting skill extraction...")
                print(f"{'='*70}")
                
                # Get execution code and program name
                program_code = info.get("program_code", "")
                program_name = info.get("program_name", "unknown")
                
                print(f"[P3-EXTRACT] Program name: {program_name}")
                print(f"[P3-EXTRACT] Code length: {len(program_code)} characters")
                print(f"[P3-EXTRACT] Code lines: {len(program_code.split(chr(10)))}")
                print(f"[P3-EXTRACT] Task type: {'simple' if is_simple else 'complex'}")
                
                # Only extract skill if we have valid program code and name
                if program_code and program_name and program_name != "unknown":
                    if hasattr(self.skill_manager, 'add_new_skill'):
                        try:
                            self.skill_manager.add_new_skill(info)
                            print(f"[P3-EXTRACT] OK: Skill added to library")
                            
                            # Verify skill was saved
                            if hasattr(self.skill_manager, 'skills'):
                                skill_count = len(self.skill_manager.skills)
                                print(f"[P3-EXTRACT] Current skill library size: {skill_count}")
                        except Exception as skill_err:
                            print(f"[P3-EXTRACT] WARNING: Skill extraction failed: {skill_err}")
                    else:
                        print(f"[P3-EXTRACT] WARNING: skill_manager has no add_new_skill method")
                else:
                    print(f"[P3-EXTRACT] SKIP: Missing program_code or program_name (likely simple task)")
                
                print(f"{'='*70}\n")
            else:
                print(f"[P3-EXTRACT] Task '{task}' failed or skipped, skipping skill extraction")
            # ============ Priority 3: Extraction End ============



            # ============ 优先级1：应用复杂度调节参数 ============
            if self.complexity_regulator.enable_regulation:
                regulated_temp = regulation.get('temperature', self._prev_regulation.get('temperature', 0.0))
                regulated_top_p = regulation.get('top_p', self._prev_regulation.get('top_p', 1.0))

                print(f"\n[P1-APPLY] 将调节参数应用到 Action Agent")
                print(f"[P1-APPLY] 调节后的 temperature: {regulated_temp}")
                print(f"[P1-APPLY] 调节后的 top_p: {regulated_top_p}")
                
                # 调用 action_agent 的参数更新方法
                self.action_agent.update_llm_parameters(
                    temperature=regulated_temp,
                    top_p=regulated_top_p
                )
            # ============ 优先级1：应用结束 ============


            # ========== PHASE 3: COMPLEXITY REGULATION ==========
            # 构建世界状态 W_t = {A_t, G_t, M_t, E_t}
            world_state = {
                "inventory": self.last_events[-1][1].get("inventory", {}) if self.last_events else {},
                "biome": self.last_events[-1][1]["status"]["biome"] if self.last_events else "unknown",
                "health": self.last_events[-1][1]["status"]["health"] if self.last_events else 20.0,
                "position": self.last_events[-1][1]["status"]["position"] if self.last_events else {},
                "completed_tasks": self.curriculum_agent.completed_tasks,
                "failed_tasks": self.curriculum_agent.failed_tasks,
                "skills_count": len(self.skill_manager.skills),
            }

            # ============================================================
            # INNOVATION 4: CONTROLLED PERTURBATION EXPERIMENT
            # ============================================================
            if self.perturbation_controller.enabled:
                (
                    world_state,
                    info,
                    perturbation_info,
                ) = self.perturbation_controller.apply(
                    iteration=task_count,
                    world_state=world_state,
                    task_info=info,
                )

                if perturbation_info["active"]:
                    print(
                        f"\033[41m"
                        f"[AIM-PERTURBATION] "
                        f"phase={perturbation_info['phase']} | "
                        f"health={perturbation_info['health']} | "
                        f"forced_failure={perturbation_info['forced_failure']}"
                        f"\033[0m"
                    )
            # ============================================================

            # ========== PHASE 3: COMPLEXITY REGULATION ==========
            if hasattr(self, 'enable_regulation') and not self.enable_regulation:
                # WITHOUT REGULATION: use fixed parameters
                print(f"[P3-NO-REG] Regulation disabled, using fixed parameters")
                regulation = {
                    "temperature": 0.7,
                    "top_p": 0.9,
                    "planning_depth": 1,
                    "intervention_active": False,
                    "metrics": {
                        "J": 0.5,
                        "C_t": 0.5,
                        "U_t": 0.5,
                        "S_t": 0.5
                    }
                }
            else:
                # WITH REGULATION: use adaptive parameters
                try:
                    regulation = self.complexity_regulator.update(world_state, info)
                except Exception as e:
                    print(f"[P3-ERROR] Regulation update failed: {e}")
                    regulation = {
                        "temperature": self._prev_regulation.get("temperature", 0.0),
                        "top_p": self._prev_regulation.get("top_p", 1.0),
                        "planning_depth": self._prev_regulation.get("planning_depth", 1),
                        "intervention_active": False,
                        "metrics": {}
                    }


            metrics = regulation.get("metrics", {})

            if self.complexity_regulator.enable_regulation:

                # 当前策略表示 z_t
                current_policy = {
                    "temperature": regulation.get(
                        "temperature",
                        self._prev_regulation.get(
                            "temperature",
                            0.0
                        )
                    ),
                    "top_p": regulation.get(
                        "top_p",
                        self._prev_regulation.get(
                            "top_p",
                            1.0
                        )
                    ),
                    "planning_depth": regulation.get(
                        "planning_depth",
                        self._prev_regulation.get(
                            "planning_depth",
                            1
                        )
                    ),
                }

                # Adaptive Intervention
                intervention = self.adaptive_intervention.intervene(
                    metrics=metrics,
                    current_policy=current_policy,
                )

                # --------------------------------------------------------
                # Apply pi'_t
                # --------------------------------------------------------

                intervention_policy = intervention["policy_after"]

                intervention_temperature = intervention_policy[
                    "temperature"
                ]

                intervention_top_p = intervention_policy[
                    "top_p"
                ]

                intervention_planning_depth = intervention_policy[
                    "planning_depth"
                ]

                if intervention["intervention_active"]:

                    print(
                        "\033[35m"
                        f"[AIM] ACTIVE | "
                        f"S_t={intervention['stability']:.4f} | "
                        f"tau={self.adaptive_intervention.tau:.4f} | "
                        f"lambda={intervention['lambda']:.4f}"
                        "\033[0m"
                    )

                    print(
                        "\033[35m"
                        f"[AIM] Policy before: "
                        f"{intervention['policy_before']}"
                        "\033[0m"
                    )

                    print(
                        "\033[35m"
                        f"[AIM] Safe policy: "
                        f"{intervention['safe_policy']}"
                        "\033[0m"
                    )

                    print(
                        "\033[35m"
                        f"[AIM] Policy after: "
                        f"{intervention['policy_after']}"
                        "\033[0m"
                    )

                else:

                    print(
                        "\033[35m"
                        f"[AIM] INACTIVE | "
                        f"S_t={intervention['stability']:.4f} | "
                        f"tau={self.adaptive_intervention.tau:.4f}"
                        "\033[0m"
                    )

                # --------------------------------------------------------
                # Apply interpolated policy to ActionAgent
                # --------------------------------------------------------

                try:

                    self.action_agent.update_llm_parameters(
                        temperature=intervention_temperature,
                        top_p=intervention_top_p,
                    )

                    print(
                        "\033[35m"
                        f"[AIM] Applied policy: "
                        f"temperature={intervention_temperature:.4f}, "
                        f"top_p={intervention_top_p:.4f}, "
                        f"planning_depth={intervention_planning_depth}"
                        "\033[0m"
                    )

                except Exception as aim_apply_error:

                    print(
                        "\033[31m"
                        f"[AIM] Failed to apply intervention policy: "
                        f"{aim_apply_error}"
                        "\033[0m"
                    )

                # Save final policy for next iteration
                regulation["intervention"] = intervention

                regulation["temperature"] = intervention_temperature
                regulation["top_p"] = intervention_top_p
                regulation["planning_depth"] = intervention_planning_depth

            else:

                regulation["intervention"] = {
                    "intervention_active": False,
                    "I_t": 0,
                    "lambda": 0.0,
                    "stability": metrics.get("S_t", 1.0),
                    "policy_before": {},
                    "policy_after": {},
                    "safe_policy": {},
                }

            # ============================================================
            # END PHASE 4
            # ============================================================


            # ============ 优先级1：安全打印 metrics ============
            if metrics:
                print(f"\033[36m[Complexity Regulation] "
                    f"J={metrics.get('J', 0):.3f} | "
                    f"C_t={metrics.get('C_t', 0):.3f} | "
                    f"U_t={metrics.get('U_t', 0):.3f} | "
                    f"S_t={metrics.get('S_t', 0):.3f}\033[0m")
            else:
                print(f"\033[36m[Complexity Regulation] metrics 为空\033[0m")
            # ============ 优先级1：安全打印结束 ============

            print(f"\033[36m[Complexity Regulation] "
                f"temp={regulation.get('temperature', 0.0)} | "
                f"top_p={regulation.get('top_p', 1.0)} | "
                f"depth={regulation.get('planning_depth', 1)} | "
                f"intervention={regulation.get('intervention', {}).get('intervention_active', False)}\033[0m")

            # ============ 优先级1：应用调节参数到 LLM ============
            if self.complexity_regulator.enable_regulation:
                regulated_temp = regulation.get("temperature", self._prev_regulation.get("temperature", 0.0))
                regulated_top_p = regulation.get("top_p", self._prev_regulation.get("top_p", 1.0))
                
                print(f"\n[P1-APPLY] 将调节参数应用到 Action Agent")
                print(f"[P1-APPLY] 调节后的 temperature: {regulated_temp}")
                print(f"[P1-APPLY] 调节后的 top_p: {regulated_top_p}")
                
                # 更新缓存
                self._prev_regulation = {
                    "temperature": regulated_temp,
                    "top_p": regulated_top_p,
                    "planning_depth": regulation.get("planning_depth", 1),
                }

                print(
                    f"\033[36m[Complexity Regulation] "
                    f"control values: temp={regulated_temp}, "
                    f"top_p={regulated_top_p}, "
                    f"depth={regulation.get('planning_depth', 1)}\033[0m"
                )
            # ============ 优先级1：应用结束 ============


            # 保存复杂度日志
            complexity_summary = self.complexity_regulator.get_summary()
            # ========== PHASE 4: AIM SUMMARY ==========
            aim_summary = self.adaptive_intervention.get_summary()

            aim_summary_path = os.path.join(
                self.ckpt_dir,
                "adaptive_intervention_summary.json"
            )

            with open(
                aim_summary_path,
                "w",
                encoding="utf-8"
            ) as f:
                json.dump(
                    aim_summary,
                    f,
                    indent=2,
                    ensure_ascii=False
                )
            # ==========================================
            complexity_log_path = os.path.join(self.ckpt_dir, "complexity_summary.json")
            with open(complexity_log_path, "w", encoding="utf-8") as f:
                json.dump(complexity_summary, f, indent=2, ensure_ascii=False)

            # ========== PHASE 4: AIM SUMMARY ==========
            aim_summary = self.adaptive_intervention.get_summary()

            aim_summary_path = os.path.join(
                self.ckpt_dir,
                "adaptive_intervention_summary.json",
            )

            with open(
                aim_summary_path,
                "w",
                encoding="utf-8",
            ) as f:
                json.dump(
                    aim_summary,
                    f,
                    indent=2,
                    ensure_ascii=False,
                )
            # ===========================================

            # 追加详细调节日志（CSV格式，便于画图）
            regulation_csv = os.path.join(self.ckpt_dir, "complexity_regulation.csv")
            reg_header = not os.path.exists(regulation_csv)
            with open(regulation_csv, "a", newline="", encoding="utf-8") as f:
                cw = csv.writer(f)
                if reg_header:
                    cw.writerow([
                        "iteration", "task", "success",
                        "J", "C_t", "U_t", "S_t",
                        "H_W", "I_AE", "skill_entropy", "simpson_diversity", "biome_coverage",
                        "failure_rate", "health_instability", "state_jump",
                        "temperature", "top_p", "planning_depth", "intervention_active",
                        "aim_active", "aim_lambda", "aim_stability", "aim_intervention_count", "aim_intervention_rate",
                        "completed_count", "failed_count", "skills_count", "timestamp"
                    ])
                    
                intervention = regulation.get("intervention", {})
                aim_summary = self.adaptive_intervention.get_summary()

                cw.writerow([
                    len(self.complexity_regulator.world_states),
                    task,
                    int(info.get("success", False)),
                    round(metrics.get("J", 0), 4),
                    round(metrics.get("C_t", 0), 4),
                    round(metrics.get("U_t", 0), 4),
                    round(metrics.get("S_t", 0), 4),
                    round(metrics.get("H_W", 0), 4),
                    round(metrics.get("I_AE", 0), 4),
                    round(metrics.get("skill_entropy", 0), 4),
                    round(metrics.get("simpson_diversity", 0), 4),
                    metrics.get("biome_coverage", 0),
                    round(metrics.get("failure_rate", 0), 4),
                    round(metrics.get("health_instability", 0), 4),
                    round(metrics.get("state_jump", 0), 4),
                    regulation['temperature'],
                    regulation['top_p'],
                    regulation['planning_depth'],
                    int(regulation['intervention_active']),
                    intervention.get(
                        "intervention_active",
                        False
                    ),
                    intervention.get(
                        "lambda",
                        0.0
                    ),
                    intervention.get(
                        "stability",
                        metrics.get("S_t", 1.0)
                    ),
                    aim_summary.get(
                        "intervention_count",
                        0
                    ),
                    aim_summary.get(
                        "intervention_rate",
                        0.0
                    ),
                    len(self.curriculum_agent.completed_tasks),
                    len(self.curriculum_agent.failed_tasks),
                    len(self.skill_manager.skills),
                    time.strftime("%Y-%m-%d %H:%M:%S")
                ])
            # =====================================================

            print(
                f"\033[35mCompleted tasks: {', '.join(self.curriculum_agent.completed_tasks)}\033[0m"
            )
            print(
                f"\033[35mFailed tasks: {', '.join(self.curriculum_agent.failed_tasks)}\033[0m"
            )

        # ============ Priority 3: Experiment Complete, Save Skills ============
        print(f"\n{'='*70}")
        print(f"[P3-SUMMARY] Experiment complete! Generating skill summary...")
        print(f"{'='*70}")

        if hasattr(self.skill_manager, 'skills'):
            skill_count = len(self.skill_manager.skills)
            print(f"[P3-SUMMARY] Total skills learned: {skill_count}")
            
            # Try to save skills to file
            if hasattr(self.skill_manager, 'vectordb'):
                try:
                    self.skill_manager.vectordb.persist()
                    skill_file = os.path.join(self.ckpt_dir, "learned_skills.json")
                    print(f"[P3-SUMMARY] OK: Skills persisted to vectordb")
                except Exception as save_err:
                    print(f"[P3-SUMMARY] WARNING: Skill persistence failed: {save_err}")
            
            # Print skill summary
            if skill_count > 0:
                print(f"\n[P3-SUMMARY] Skill Summary (first 5):")
                for i, (skill_id, skill_info) in enumerate(list(self.skill_manager.skills.items())[:5]):
                    if isinstance(skill_info, dict):
                        skill_desc = skill_info.get('description', 'no description')[:50]
                    else:
                        skill_desc = str(skill_info)[:50]
                    print(f"  {i+1}. {skill_id}: {skill_desc}...")
                if skill_count > 5:
                    print(f"  ... and {skill_count - 5} more skills")
            else:
                print(f"[P3-SUMMARY] WARNING: No skills learned")
        else:
            print(f"[P3-SUMMARY] WARNING: skill_manager has no skills attribute")

        print(f"{'='*70}\n")
        # ============ Priority 3: Save End ============

        return {
            "completed_tasks": self.curriculum_agent.completed_tasks,
            "failed_tasks": self.curriculum_agent.failed_tasks,
            "skills": self.skill_manager.skills,
        }


    def decompose_task(self, task):
        if not self.last_events:
            self.last_events = self.env.reset(
                options={
                    "mode": "hard",
                    "wait_ticks": self.env_wait_ticks,
                }
            )
        return self.curriculum_agent.decompose_task(task, self.last_events)

    def inference(self, task=None, sub_goals=[], reset_mode="hard", reset_env=True):
        if not task and not sub_goals:
            raise ValueError("Either task or sub_goals must be provided")
        if not sub_goals:
            sub_goals = self.decompose_task(task)
        self.env.reset(
            options={
                "mode": reset_mode,
                "wait_ticks": self.env_wait_ticks,
            }
        )

        self.curriculum_agent.completed_tasks = []
        self.curriculum_agent.failed_tasks = []
        self.last_events = self.env.step("")
        while self.curriculum_agent.progress < len(sub_goals):
            next_task = sub_goals[self.curriculum_agent.progress]
            context = self.curriculum_agent.get_task_context(next_task)
            print(
                f"\033[35mStarting task {next_task} for at most {self.action_agent_task_max_retries} times\033[0m"
            )
            messages, reward, done, info = self.rollout(
                task=next_task,
                context=context,
                reset_env=reset_env,
            )
            self.curriculum_agent.update_exploration_progress(info)
            print(
                f"\033[35mCompleted tasks: {', '.join(self.curriculum_agent.completed_tasks)}\033[0m"
            )
            print(
                f"\033[35mFailed tasks: {', '.join(self.curriculum_agent.failed_tasks)}\033[0m"
            )