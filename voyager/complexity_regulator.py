"""
Complexity Regulation Module
论文 Section 2.4 & Section 14.5 实现

核心公式:
    C_t = H(W_t) + lambda_mi * I(A_t; E_t)
    U_t = instability(failure_rate, health, state_jump)
    S_t = 1 - U_t
    J   = alpha * C_t - beta * U_t,  subject to S_t > tau

当 S_t < tau 时，激活 Adaptive Intervention (I_t = 1):
    pi_t' = (1-lambda) * pi_t + lambda * pi_t^safe
"""

import math
import json
import os
from collections import Counter, deque
from typing import Dict, List, Any, Optional
import numpy as np


class ComplexityRegulator:
    """
    复杂度调节器：计算世界状态复杂度 C_t 和稳定性 S_t，
    动态调节 LLM 参数 (temperature, top_p, planning_depth)。
    完全对齐论文 Section 2.4 和 14.5。
    """

    def __init__(
        self,
        alpha: float = 1.0,         # 复杂度增益系数 (论文 J = alpha*C_t - beta*U_t)
        beta: float = 0.5,          # 不稳定性惩罚系数
        tau: float = 0.3,           # 稳定性阈值 (论文 S_t > tau)
        lambda_mi: float = 0.5,     # 互信息权重 (论文 C_t = H(W_t) + lambda*I(A_t;E_t))
        history_window: int = 10,   # 滑动窗口大小
        ckpt_dir: str = "ckpt",
        enable_regulation: bool = True,  # 消融实验开关: True=启用, False=禁用(baseline)
    ):
        self.alpha = alpha
        self.beta = beta
        self.tau = tau
        self.lambda_mi = lambda_mi
        self.history_window = history_window
        self.ckpt_dir = ckpt_dir
        self.enable_regulation = enable_regulation

        # 历史轨迹缓存 (对应论文中的历史状态序列)
        self.world_states = deque(maxlen=history_window)
        self.complexity_history = deque(maxlen=history_window)
        self.stability_history = deque(maxlen=history_window)
        self.instability_history = deque(maxlen=history_window)
        self.objective_history = deque(maxlen=history_window)

        # LLM参数历史 (用于平滑过渡，避免剧烈抖动)
        self.temperature_history = deque(maxlen=history_window)
        self.top_p_history = deque(maxlen=history_window)
        self.planning_depth_history = deque(maxlen=history_window)

        # 当前调节参数 (EMA平滑后的值)
        self.current_temperature = 0.0
        self.current_top_p = 1.0
        self.current_planning_depth = 1

        # 统计量 (用于计算论文中的长期指标)
        self.total_skills_added = 0
        self.unique_biomes_visited = set()
        self.unique_items_discovered = set()
        self.task_success_history = deque(maxlen=history_window)
        self.interaction_diversity = deque(maxlen=history_window)

        # 日志文件
        self.log_file = os.path.join(ckpt_dir, "complexity_regulation_log.jsonl")
        os.makedirs(ckpt_dir, exist_ok=True)

    # ==================== 论文公式核心实现 ====================

    def compute_world_entropy(self, world_state: Dict):
        """
        计算世界状态熵 H(W_t)。
        论文定义: H(W_t) 表示世界状态的熵，反映系统内部结构的多样性。

        实现近似:
        - 技能层级熵: 按物品等级(wood/stone/iron/gold/diamond/other)的分布熵
        - Simpson多样性: 物品数量的分布均匀度
        - 生态群系覆盖: 访问过的不同生态群系数量
        """
        inventory = world_state.get("inventory", {}) or {}
        items = list(inventory.keys()) if inventory else []

        # 1. 技能层级分布 (对应论文中的 A_t 策略状态结构)
        tier_counts = Counter()
        for item in items:
            item_lower = item.lower()
            if any(x in item_lower for x in ["wooden", "oak", "birch", "spruce", "jungle", "acacia", "dark_oak", "mangrove"]):
                tier_counts["wood"] += inventory[item]
            elif any(x in item_lower for x in ["stone", "cobblestone"]):
                tier_counts["stone"] += inventory[item]
            elif "iron" in item_lower:
                tier_counts["iron"] += inventory[item]
            elif "gold" in item_lower:
                tier_counts["gold"] += inventory[item]
            elif "diamond" in item_lower:
                tier_counts["diamond"] += inventory[item]
            else:
                tier_counts["other"] += inventory[item]

        total = sum(tier_counts.values())
        if total == 0:
            skill_entropy = 0.0
        else:
            # Shannon entropy, normalized by log2(5) ≈ 2.585 (max 5 tiers)
            skill_entropy = -sum(
                (count/total) * math.log2(count/total + 1e-10)
                for count in tier_counts.values() if count > 0
            )
            skill_entropy = min(skill_entropy / 2.585, 1.0)

        # 2. Simpson多样性指数 (物品分布均匀度)
        n_items = sum(inventory.values()) if inventory else 0
        if n_items > 0:
            item_counts = list(inventory.values())
            simpson = 1 - sum((c/n_items)**2 for c in item_counts)
        else:
            simpson = 0.0

        # 3. 生态群系覆盖度 (环境多样性 E_t)
        biome = world_state.get("biome", "unknown")
        self.unique_biomes_visited.add(biome)
        biome_coverage = len(self.unique_biomes_visited)
        biome_score = min(biome_coverage / 10.0, 1.0)  # 假设10个群系为满覆盖

        # 加权组合 (论文 H(W_t) 的具体实现)
        H_W = 0.4 * skill_entropy + 0.4 * simpson + 0.2 * biome_score

        return H_W, {
            "skill_entropy": round(skill_entropy, 4),
            "simpson_diversity": round(simpson, 4),
            "biome_coverage": biome_coverage,
            "biome_score": round(biome_score, 4),
        }

    def compute_mutual_info(self, world_state: Dict, prev_state: Optional[Dict] = None):
        """
        计算 I(A_t; E_t): 策略-环境互信息。
        论文定义: 衡量策略状态与环境状态之间的信息共享程度。

        实现近似:
        - 成功率: 近期任务成功比例 (策略有效性)
        - 环境变化率: 新发现物品占原有物品比例 (环境响应度)
        """
        # 策略有效性: 近期成功率
        if len(self.task_success_history) > 0:
            success_rate = float(np.mean(list(self.task_success_history)))
        else:
            success_rate = 0.5

        # 环境响应度: 新物品发现率
        env_change = 0.0
        if prev_state is not None and self.world_states:
            prev_inventory = set((prev_state.get("inventory") or {}).keys())
            curr_inventory = set((world_state.get("inventory") or {}).keys())
            if len(prev_inventory) > 0:
                new_items = len(curr_inventory - prev_inventory)
                env_change = new_items / max(len(prev_inventory), 1)
            else:
                env_change = 1.0 if curr_inventory else 0.0

        # 互信息近似: 策略有效性 × (1 + 环境响应度)
        I_AE = success_rate * (1 + env_change)
        return min(I_AE, 2.0)

    def compute_complexity(self, world_state: Dict):
        """
        C_t = H(W_t) + lambda_mi * I(A_t; E_t)
        论文 Section 2.4 核心公式
        """
        H_W, entropy_components = self.compute_world_entropy(world_state)
        prev_state = self.world_states[-1] if self.world_states else None
        I_AE = self.compute_mutual_info(world_state, prev_state)
        C_t = H_W + self.lambda_mi * I_AE
        self.complexity_history.append(C_t)
        return C_t, {
            "H_W": round(H_W, 4),
            "I_AE": round(I_AE, 4),
            **entropy_components,
        }

    def compute_instability(self, world_state: Dict):
        """
        U_t: 系统不稳定性。
        论文定义: 衡量世界状态的波动程度。

        实现近似:
        - 失败率: 近期任务失败比例
        - 健康不稳定性: 生命值偏离满值程度
        - 状态跳变: 复杂度连续变化幅度
        """
        # 1. 近期失败率
        if len(self.task_success_history) >= 3:
            recent = list(self.task_success_history)[-3:]
            failure_rate = 1 - float(np.mean(recent))
        else:
            failure_rate = 0.0

        # 2. 健康度不稳定性 (生命值越低越不稳定)
        health = world_state.get("health", 20.0)
        health_instability = max(0, (20.0 - health) / 20.0)

        # 3. 状态跳变 (复杂度剧烈变化)
        state_jump = 0.0
        if len(self.complexity_history) >= 2:
            recent_c = list(self.complexity_history)[-2:]
            state_jump = abs(recent_c[-1] - recent_c[-2])

        U_t = 0.5 * failure_rate + 0.3 * health_instability + 0.2 * min(state_jump, 1.0)
        self.instability_history.append(U_t)

        return U_t, {
            "failure_rate": round(failure_rate, 4),
            "health_instability": round(health_instability, 4),
            "state_jump": round(state_jump, 4),
        }

    def compute_stability(self, U_t: float) -> float:
        """S_t = 1 - U_t, 约束 S_t ∈ [0,1]"""
        S_t = max(0.0, min(1.0, 1.0 - U_t))
        self.stability_history.append(S_t)
        return S_t

    def compute_objective(self, world_state: Dict) -> Dict:
        """
        J = alpha * C_t - beta * U_t
        论文 Section 2.4 优化目标
        """
        C_t, complexity_components = self.compute_complexity(world_state)
        U_t, instability_components = self.compute_instability(world_state)
        S_t = self.compute_stability(U_t)
        J = self.alpha * C_t - self.beta * U_t
        self.objective_history.append(J)

        return {
            "J": round(J, 4),
            "C_t": round(C_t, 4),
            "U_t": round(U_t, 4),
            "S_t": round(S_t, 4),
            **complexity_components,
            **instability_components,
        }

    # ==================== 自适应参数调节 (论文14.5 Adaptive Intervention) ====================

    def regulate_llm_params(self, metrics: Dict) -> Dict:
        """
        根据 J 值和 S_t 约束动态调节 LLM 参数。
        对应论文 Algorithm 2 中的 Adaptive Intervention:
            if S_t < tau:
                I_t = 1
                pi_t' = (1-lambda) * pi_t + lambda * pi_t^safe
            else:
                I_t = 0
                按 J 值自主调节
        """
        if not self.enable_regulation:
            return {
                "temperature": 0.0,
                "top_p": 1.0,
                "planning_depth": 1,
                "intervention_active": False,
                "metrics": metrics,
            }

        J = metrics["J"]
        C_t = metrics["C_t"]
        U_t = metrics["U_t"]
        S_t = metrics["S_t"]

        base_temp = 0.0
        base_top_p = 1.0
        base_depth = 1

        # 论文: 当 S_t < tau 时激活干预 (Bounded Self-Evolution)
        if S_t < self.tau:
            # 干预模式: 降低探索，增加稳定性 (保守策略)
            target_temp = max(0.0, base_temp - 0.1)
            target_top_p = min(1.0, base_top_p - 0.1)
            target_depth = max(1, base_depth - 1)
            intervention_active = True
        else:
            # 自主演化模式: 根据 J 值调节探索强度
            # J 的理论范围: [ -beta, alpha*(1 + lambda_mi*2) ]
            J_max = self.alpha * (1 + self.lambda_mi * 2)
            J_min = -self.beta
            J_normalized = (J - J_min) / (J_max - J_min + 1e-10)
            J_normalized = max(0.0, min(1.0, J_normalized))

            # C_t 低时 -> 需要更多探索 -> 提高 temperature
            # C_t 高时 -> 需要更稳定利用 -> 降低 temperature
            if C_t < 0.3:
                target_temp = base_temp + 0.3 * J_normalized
            elif C_t < 0.7:
                target_temp = base_temp + 0.15 * J_normalized
            else:
                target_temp = base_temp + 0.05 * J_normalized

            # top_p: J 高时降低(更聚焦)，J 低时提高(更多样)
            target_top_p = base_top_p - 0.1 * (1 - J_normalized)
            target_top_p = max(0.1, min(1.0, target_top_p))

            # planning_depth: J 高时增加规划深度
            target_depth = base_depth + int(2 * J_normalized)
            intervention_active = False

        # EMA平滑 (避免参数剧烈抖动)
        self.current_temperature = 0.7 * self.current_temperature + 0.3 * target_temp
        self.current_top_p = 0.7 * self.current_top_p + 0.3 * target_top_p
        self.current_planning_depth = int(0.7 * self.current_planning_depth + 0.3 * target_depth)

        return {
            "temperature": round(self.current_temperature, 3),
            "top_p": round(self.current_top_p, 3),
            "planning_depth": max(1, self.current_planning_depth),
            "intervention_active": intervention_active,
            "metrics": metrics,
        }

    # ==================== 外部接口 ====================

    def update(self, world_state: Dict, task_info: Dict) -> Dict:
        """
        每轮迭代调用，更新复杂度指标并返回调节参数。
        """

        # 1. 当前 world_state 计算前，不要提前 append
        #    这样 compute_complexity() 才能拿到真正的 previous state
        self.task_success_history.append(
            1 if task_info.get("success", False) else 0
        )

        inventory = world_state.get("inventory", {}) or {}
        self.unique_items_discovered.update(inventory.keys())

        if task_info.get("success", False):
            self.total_skills_added += 1

        # 2. 计算当前状态的 C_t / U_t / S_t / J
        metrics = self.compute_objective(world_state)

        # 3. 当前状态计算完成后，再保存到历史
        self.world_states.append(world_state)

        # 4. 根据指标调节策略
        regulation = self.regulate_llm_params(metrics)

        # 5. 保存日志
        self._save_log(regulation)

        return regulation

    def _save_log(self, regulation: Dict):
        """保存调节日志到JSONL文件"""
        log_entry = {
            "iteration": len(self.world_states),
            "metrics": regulation["metrics"],
            "temperature": regulation["temperature"],
            "top_p": regulation["top_p"],
            "planning_depth": regulation["planning_depth"],
            "intervention_active": regulation["intervention_active"],
        }
        with open(self.log_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(log_entry) + "\n")

    def get_summary(self) -> Dict:
        """返回复杂度调节的统计摘要 (用于论文实验报告)"""
        def to_float(val):
            if hasattr(val, 'item'):
                return float(val.item())
            return float(val) if val is not None else 0.0

        return {
            "total_iterations": len(self.world_states),
            "total_skills_added": self.total_skills_added,
            "unique_biomes": len(self.unique_biomes_visited),
            "unique_items": len(self.unique_items_discovered),
            "avg_complexity": to_float(np.mean(list(self.complexity_history))) if self.complexity_history else 0.0,
            "avg_stability": to_float(np.mean(list(self.stability_history))) if self.stability_history else 0.0,
            "avg_instability": to_float(np.mean(list(self.instability_history))) if self.instability_history else 0.0,
            "avg_objective": to_float(np.mean(list(self.objective_history))) if self.objective_history else 0.0,
            "current_temperature": self.current_temperature,
            "current_top_p": self.current_top_p,
            "current_planning_depth": self.current_planning_depth,
            "final_complexity": to_float(list(self.complexity_history)[-1]) if self.complexity_history else 0.0,
            "final_stability": to_float(list(self.stability_history)[-1]) if self.stability_history else 0.0,
            "final_objective": to_float(list(self.objective_history)[-1]) if self.objective_history else 0.0,
            "intervention_count": sum(1 for s in self.stability_history if s < self.tau) if self.stability_history else 0,
        }