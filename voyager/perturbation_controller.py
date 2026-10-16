import os
from typing import Dict


class ControlledPerturbation:
    """
    Innovation-4 controlled perturbation experiment.

    IMPORTANT:
    - Does NOT modify complexity_regulator.py
    - Does NOT directly modify U_t or S_t
    - Perturbs observable world-state factors:
        1. task success/failure
        2. health
    - The original complexity regulator computes U_t and S_t normally.
    """

    def __init__(self):
        self.enabled = os.environ.get(
            "AIM_PERTURBATION", "0"
        ) == "1"

        # 60-iteration experiment schedule
        #
        # 1-14: normal
        # 15-17: severe perturbation
        # 18-24: recovery
        # 25-60: normal
        self.start_iteration = 15
        self.end_iteration = 17

        # During perturbation, health is degraded.
        self.perturbed_health = 4.0

    def apply(
        self,
        iteration: int,
        world_state: Dict,
        task_info: Dict,
    ):
        """
        Apply controlled environmental disturbance.

        Returns:
            world_state_new,
            task_info_new,
            disturbance_info
        """

        if not self.enabled:
            return (
                world_state,
                task_info,
                {
                    "active": False,
                    "phase": "normal",
                },
            )

        world_state = dict(world_state)
        task_info = dict(task_info)

        # -----------------------------
        # Perturbation phase
        # -----------------------------
        if self.start_iteration <= iteration <= self.end_iteration:

            # Degrade observable health state
            world_state["health"] = self.perturbed_health

            # Inject task failure.
            # This changes the failure-history input of the
            # existing complexity regulator.
            task_info["success"] = False

            return (
                world_state,
                task_info,
                {
                    "active": True,
                    "phase": "perturbation",
                    "health": self.perturbed_health,
                    "forced_failure": True,
                },
            )

        # -----------------------------
        # Recovery / normal phase
        # -----------------------------
        world_state["health"] = 20.0

        return (
            world_state,
            task_info,
            {
                "active": False,
                "phase": "normal",
                "health": 20.0,
                "forced_failure": False,
            },
        )