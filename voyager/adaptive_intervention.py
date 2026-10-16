import json
import os
from typing import Dict, Any


class AdaptiveIntervention:
    """
    Adaptive Intervention Module (AIM)

    Paper definition:
        I_t = 1, if S_t < tau
        I_t = 0, otherwise

        pi'_t = (1-lambda_t) * pi_t
             + lambda_t * pi_safe_t

    Voyager policy is executable JavaScript, therefore the policy
    representation is implemented through controllable policy-generation
    parameters:

        z_t = [temperature, top_p, planning_depth]

    Adaptive intervention:
        z'_t = (1-lambda_t) * z_t
             + lambda_t * z_safe_t
    """

    def __init__(
        self,
        tau: float = 0.3,
        lambda_max: float = 0.8,
        stable_window: int = 3,
        ckpt_dir: str = "ckpt",
    ):
        self.tau = float(tau)
        self.lambda_max = float(lambda_max)
        self.stable_window = int(stable_window)

        self.ckpt_dir = ckpt_dir
        os.makedirs(self.ckpt_dir, exist_ok=True)

        # 当前稳定策略
        self.safe_policy = None

        # 连续稳定次数
        self.stable_count = 0

        # 统计量
        self.total_count = 0
        self.intervention_count = 0

        self.lambda_history = []
        self.stability_history = []

        self.log_file = os.path.join(
            self.ckpt_dir,
            "adaptive_intervention_log.jsonl",
        )

    @staticmethod
    def _clip(value, low, high):
        return max(low, min(high, value))

    def _normalize_policy(self, policy: Dict[str, Any]) -> Dict[str, float]:
        return {
            "temperature": float(
                self._clip(
                    policy.get("temperature", 0.0),
                    0.0,
                    1.0,
                )
            ),
            "top_p": float(
                self._clip(
                    policy.get("top_p", 1.0),
                    0.1,
                    1.0,
                )
            ),
            "planning_depth": float(
                self._clip(
                    policy.get("planning_depth", 1),
                    1,
                    4,
                )
            ),
        }

    def _build_safe_policy(self, current_policy):
        """
        Stability-preserving policy.

        Conservative policy:
            temperature -> 0.0
            top_p       -> 0.80
            planning    -> 1

        This is pi_safe_t in the paper.
        """
        return {
            "temperature": 0.0,
            "top_p": 0.80,
            "planning_depth": 1.0,
        }

    def _update_safe_policy(self, current_policy):
        self.stable_count += 1

        if self.stable_count >= self.stable_window:
            self.safe_policy = self._normalize_policy(
                self._build_safe_policy(current_policy)
            )

    def intervene(
        self,
        metrics: Dict[str, Any],
        current_policy: Dict[str, Any],
    ) -> Dict[str, Any]:

        self.total_count += 1

        stability = float(
            self._clip(
                metrics.get("S_t", 1.0),
                0.0,
                1.0,
            )
        )

        self.stability_history.append(stability)

        current_policy = self._normalize_policy(current_policy)

        # ============================================================
        # Normal autonomous evolution
        # S_t >= tau
        # ============================================================
        if stability >= self.tau:

            self._update_safe_policy(current_policy)

            # 即使尚未达到 stable_window，也始终有一个安全策略
            if self.safe_policy is None:
                self.safe_policy = self._normalize_policy(
                    self._build_safe_policy(current_policy)
                )

            result = {
                "intervention_active": False,
                "I_t": 0,
                "lambda": 0.0,
                "stability": round(stability, 4),

                "policy_before": dict(current_policy),

                "policy_after": dict(current_policy),

                "safe_policy": dict(self.safe_policy),
            }

            self.lambda_history.append(0.0)
            self._save_log(result)

            return result

        # ============================================================
        # Adaptive Intervention
        # S_t < tau
        # ============================================================

        self.stable_count = 0

        if self.safe_policy is None:
            self.safe_policy = self._normalize_policy(
                self._build_safe_policy(current_policy)
            )

        safe_policy = self._normalize_policy(
            self.safe_policy
        )

        # lambda_t =
        # lambda_max * clip((tau - S_t) / tau, 0, 1)
        lambda_t = (
            self.lambda_max
            * self._clip(
                (self.tau - stability)
                / max(self.tau, 1e-8),
                0.0,
                1.0,
            )
        )

        # ============================================================
        # pi'_t = (1-lambda) pi_t + lambda pi_safe_t
        # ============================================================

        policy_after = {}

        for key in current_policy:
            policy_after[key] = (
                (1.0 - lambda_t) * current_policy[key]
                + lambda_t * safe_policy[key]
            )

        policy_after["temperature"] = self._clip(
            policy_after["temperature"],
            0.0,
            1.0,
        )

        policy_after["top_p"] = self._clip(
            policy_after["top_p"],
            0.1,
            1.0,
        )

        policy_after["planning_depth"] = int(
            round(
                self._clip(
                    policy_after["planning_depth"],
                    1,
                    4,
                )
            )
        )

        self.intervention_count += 1
        self.lambda_history.append(lambda_t)

        result = {
            "intervention_active": True,
            "I_t": 1,

            "lambda": round(lambda_t, 4),

            "stability": round(stability, 4),

            "policy_before": dict(current_policy),

            "policy_after": dict(policy_after),

            "safe_policy": dict(safe_policy),
        }

        self._save_log(result)

        return result

    def _save_log(self, result):
        entry = {
            "iteration": self.total_count,
            **result,
        }

        with open(
            self.log_file,
            "a",
            encoding="utf-8",
        ) as f:
            f.write(
                json.dumps(
                    entry,
                    ensure_ascii=False,
                )
                + "\n"
            )

    def get_summary(self):

        active_lambdas = [
            x for x in self.lambda_history
            if x > 0
        ]

        mean_lambda = (
            sum(active_lambdas)
            / len(active_lambdas)
            if active_lambdas
            else 0.0
        )

        intervention_rate = (
            self.intervention_count
            / self.total_count
            if self.total_count > 0
            else 0.0
        )

        return {
            "total_iterations": self.total_count,

            "intervention_count": self.intervention_count,

            "intervention_rate": round(
                intervention_rate,
                4,
            ),

            "mean_lambda": round(
                mean_lambda,
                4,
            ),

            "current_stable_count": self.stable_count,

            "safe_policy": self.safe_policy,
        }