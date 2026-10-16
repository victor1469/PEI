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
        max_iterations: int = 160,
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
            self.env = MockVoyagerEnv(success_rate=0.72, max_steps_per_task=4)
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

        # set openai api key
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

        # ========== HISTORICAL COMPRESSION (Phase 1) ==========
        from voyager.utils.historical_compressor import HistoricalCompressor
        self.history = []  # H_t: structured trajectory history
        self.historical_compressor = HistoricalCompressor(max_history=20)
        # =======================================================

        # init variables for rollout
        self.action_agent_rollout_num_iter = -1
        self.task = None
        self.context = ""
        self.messages = None
        self.conversations = []
        self.last_events = None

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
        difficulty = (
            "easy" if len(self.curriculum_agent.completed_tasks) > 15 else "peaceful"
        )
        # step to peek an observation
        events = self.env.step(
            "bot.chat(`/time set ${getNextTime()}`);\n"
            + f"bot.chat('/difficulty {difficulty}');"
        )
        skills = self.skill_manager.retrieve_skills(query=self.context)
        print(
            f"\033[33mRender Action Agent system message with {len(skills)} skills\033[0m"
        )
        system_message = self.action_agent.render_system_message(skills=skills)
        # ========== HISTORICAL COMPRESSION (Phase 1) ==========
        # Generate compressed historical state M_t = C(H_t)
        compressed_memory = ""
        if self.history:
            compressed_state = self.historical_compressor.compress(self.history)
            compressed_memory = self.historical_compressor.render(compressed_state)
        # =======================================================
        
        human_message = self.action_agent.render_human_message(
            events=events,
            code="",
            task=self.task,
            context=context,
            critique="",
            compressed_memory=compressed_memory,  # <-- 新增参数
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
        
        # ========== PROMPT METRICS (100% safe, no function calls) ==========
        # Extract metrics directly from the message already sent to LLM
        current_prompt = self.messages[1].content if len(self.messages) > 1 else ""
        
        # Baseline = remove Compressed Memory block if present
        baseline_prompt = current_prompt
        if "=== Compressed Historical Memory ===" in current_prompt:
            start_idx = current_prompt.find("=== Compressed Historical Memory ===")
            end_idx = current_prompt.find("=" * 40, start_idx)
            if end_idx != -1:
                # Remove CM block + trailing newline
                baseline_prompt = current_prompt[:start_idx] + current_prompt[end_idx + 41:]
        
        self._prompt_metrics = {
            "baseline_len": len(baseline_prompt),
            "compressed_len": len(current_prompt),
        }
        # ==================================================================
        
        try:
            if isinstance(parsed_result, dict):
                code = parsed_result["program_code"] + "\n" + parsed_result["exec_code"]
                events = self.env.step(
                    code,
                    programs=self.skill_manager.programs,
                )
                self.recorder.record(events, self.task)
                self.action_agent.update_chest_memory(events[-1][1]["nearbyChests"])
                
                # ========== METRICS (compute EARLY, before anything can crash) ==========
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
                # =========================================================================
                
                success, critique = self.critic_agent.check_task_success(
                    events=events,
                    task=self.task,
                    context=self.context,
                    chest_observation=self.action_agent.render_chest_observation(),
                    max_retries=5,
                )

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
                
                # Re-render with actual critique for next round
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
                
                # Metrics for parse failure (use last_events if available)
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
                    # Fallback: use current messages to estimate
                    current_len = len(self.messages[1].content) if len(self.messages) > 1 else 0
                    self._prompt_metrics = {
                        "baseline_len": current_len,
                        "compressed_len": current_len,
                    }
        except Exception as step_err:
            print(f"\033[41mStep error (caught safely): {step_err}\033[0m")
            # Metrics already computed above, or defaults if crash happened before
        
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
        
        # ========== HISTORY + CSV (GUARANTEED TO RUN) ==========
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
        
        # CSV logging - this ALWAYS executes now
        import csv
        import os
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
        # =======================================================
        return self.messages, 0, done, info

    def rollout(self, *, task, context, reset_env=True):
        self.history = []
        self.reset(task=task, context=context, reset_env=reset_env)
        while True:
            messages, reward, done, info = self.step()
            if done:
                break
        return messages, reward, done, info

    def learn(self, reset_env=True):
        if self.resume:
            # keep the inventory
            self.env.reset(
                options={
                    "mode": "soft",
                    "wait_ticks": self.env_wait_ticks,
                }
            )
        else:
            # clear the inventory
            self.env.reset(
                options={
                    "mode": "hard",
                    "wait_ticks": self.env_wait_ticks,
                }
            )
            self.resume = True
        self.last_events = self.env.step("")

        while True:
            if self.recorder.iteration > self.max_iterations:
                print("Iteration limit reached")
                break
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
                print("Your last round rollout terminated due to error:")
                print(f"\033[41m{e}\033[0m")
                # Safe reset: don't crash if last_events is malformed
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

            if info["success"]:
                self.skill_manager.add_new_skill(info)

            self.curriculum_agent.update_exploration_progress(info)
            print(
                f"\033[35mCompleted tasks: {', '.join(self.curriculum_agent.completed_tasks)}\033[0m"
            )
            print(
                f"\033[35mFailed tasks: {', '.join(self.curriculum_agent.failed_tasks)}\033[0m"
            )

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
