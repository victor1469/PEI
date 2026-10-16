"""
Policy Reconstruction Module
Implements: π_t = R(M_t, E_t)
"""

from typing import Dict, Any


class PolicyReconstructor:
    """
    Reconstructs adaptive policy representation from compressed memory
    and current environmental state.
    """

    def __init__(self):
        pass

    def reconstruct(self, compressed_state: Dict[str, Any], env_state: Dict[str, Any]) -> Dict[str, Any]:
        """π_t = R(M_t, E_t)"""
        policy = {
            "current_focus": "exploration",
            "risk_level": "low",
            "exploration_strategy": "balanced",
            "resource_priority": [],
            "tool_requirement": None,
        }

        # === From M_t: Historical patterns ===
        success_count = compressed_state.get("success_count", 0)
        failure_count = compressed_state.get("failure_count", 0)
        failed_actions = compressed_state.get("failed_actions", [])

        if failure_count >= 3 and success_count == 0:
            policy["risk_level"] = "high"
            policy["exploration_strategy"] = "cautious"
        elif failure_count > success_count:
            policy["risk_level"] = "medium"
            policy["exploration_strategy"] = "defensive"
        else:
            policy["risk_level"] = "low"
            policy["exploration_strategy"] = "aggressive"

        # Combat history → need weapon
        if any(kw in str(failed_actions).lower() for kw in ["zombie", "creeper", "skeleton", "spider", "died"]):
            policy["tool_requirement"] = "weapon"
            policy["resource_priority"].append("weapon")

        # Crafting failure → need materials
        if any("craft" in str(f).lower() for f in failed_actions):
            policy["resource_priority"].append("materials")

        # === From E_t: Current environment ===
        biome = env_state.get("biome", "forest") if isinstance(env_state, dict) else "forest"
        health = env_state.get("health", 20) if isinstance(env_state, dict) else 20
        time_of_day = env_state.get("timeOfDay", "day") if isinstance(env_state, dict) else "day"

        # Health-driven focus
        if health < 8:
            policy["current_focus"] = "survival"
            policy["resource_priority"] = ["food", "shelter"] + policy["resource_priority"]
        elif health < 15:
            policy["current_focus"] = "cautious_progression"
        else:
            policy["current_focus"] = "progression"

        # Biome-driven resources
        biome_resources = {
            "forest": ["wood", "stone"],
            "desert": ["sand", "cactus", "water"],
            "ocean": ["fish", "prismarine"],
            "mountain": ["iron", "coal", "stone"],
            "plains": ["wood", "wheat", "animals"],
        }
        policy["resource_priority"].extend(biome_resources.get(biome, ["wood"]))

        # Time-driven strategy
        if time_of_day == "night":
            policy["risk_level"] = "high"
            policy["exploration_strategy"] = "defensive"
            if not policy["tool_requirement"]:
                policy["tool_requirement"] = "light_source"

        # Deduplicate and limit
        seen = set()
        unique = []
        for item in policy["resource_priority"]:
            if item not in seen:
                seen.add(item)
                unique.append(item)
        policy["resource_priority"] = unique[:4]

        return policy

    def render(self, policy: Dict[str, Any]) -> str:
        """Render policy into prompt-ready string."""
        tool_str = f"|Tool:{policy['tool_requirement']}" if policy['tool_requirement'] else ""
        return (
            f"[Policy:{policy['current_focus']}|"
            f"Risk:{policy['risk_level']}|"
            f"Explore:{policy['exploration_strategy']}|"
            f"Priority:{','.join(policy['resource_priority'])}"
            f"{tool_str}]"
        )