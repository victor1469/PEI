"""
Historical Compression Module
Implements: M_t = C(H_t)
"""

import time
from typing import List, Dict, Any


class HistoricalCompressor:
    """
    Rule-based historical compressor for Phase 1.
    Can be upgraded to Embedding-based or LLM-based in later phases.
    """
    
    def __init__(self, max_history: int = 20):
        self.max_history = max_history
    
    def compress(self, history: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Compress trajectory history into structured state.
        
        Args:
            history: List of step records, each containing:
                - task: str
                - success: bool
                - critique: str
                - iteration: int
                - code: str (optional)
        
        Returns:
            Compressed historical state M_t
        """
        if not history:
            return {
                "recent_goal": "No previous actions in current rollout.",
                "failed_actions": [],
                "success_count": 0,
                "failure_count": 0,
                "recommendation": "Start exploring the environment.",
                "total_steps": 0,
            }
        
        # --- 1. Recent Goal ---
        recent_tasks = [h["task"] for h in history[-5:] if h.get("task")]
        recent_goal = recent_tasks[-1] if recent_tasks else "Unknown"
        
        # --- 2. Failure Analysis (last 10 steps) ---
        failed_actions = []
        for h in history[-10:]:
            if not h.get("success", True):
                task = h.get("task", "Unknown task")
                critique = h.get("critique", "")
                # Extract concise failure reason
                if critique and critique not in ["", "None", "No error"]:
                    failed_actions.append(f"{task}: {critique}")
                else:
                    failed_actions.append(f"{task}: Failed without specific critique")
        
        # Deduplicate and limit
        failed_actions = list(dict.fromkeys(failed_actions))[:3]
        
        # --- 3. Success/Fail Counts ---
        recent = history[-10:]
        success_count = sum(1 for h in recent if h.get("success", False))
        failure_count = len(recent) - success_count
        
        # --- 4. Adaptive Recommendation ---
        recommendation = self._generate_recommendation(history, success_count, failure_count)
        
        return {
            "recent_goal": recent_goal,
            "failed_actions": failed_actions,
            "success_count": success_count,
            "failure_count": failure_count,
            "recommendation": recommendation,
            "total_steps": len(history),
        }
    
    def _generate_recommendation(
        self, history: List[Dict], success_count: int, failure_count: int
    ) -> str:
        """Generate adaptive recommendation based on historical pattern."""
        recent = history[-5:]
        
        # Pattern 1: Repeated failures
        if failure_count >= 3 and success_count == 0:
            return "Consider switching to a simpler task or preparing better resources first."
        
        # Pattern 2: Combat-related failures
        critiques = " ".join([h.get("critique", "") for h in recent]).lower()
        if any(word in critiques for word in ["zombie", "creeper", "skeleton", "spider", "died", "killed"]):
            return "Consider crafting weapons or armor before engaging in combat or mining at night."
        
        # Pattern 3: Crafting failures
        if any("craft" in h.get("task", "").lower() and not h.get("success", True) for h in recent):
            return "Check if all required materials are in inventory before crafting."
        
        # Pattern 4: Mining failures
        if any("mine" in h.get("task", "").lower() and not h.get("success", True) for h in recent):
            return "Ensure proper tools are equipped and explore different areas if resources are depleted."
        
        # Pattern 5: Steady progress
        if success_count >= 3:
            return "Continue current progress. Consider upgrading tools or exploring new biomes."
        
        return "Proceed with current task while monitoring inventory and health."
    
    def render(self, compressed_state: Dict[str, Any]) -> str:
        """Render compressed state into Prompt-ready string."""
        lines = [
            "=== Compressed Historical Memory ===",
            f"Recent Goal: {compressed_state['recent_goal']}",
            f"Progress: {compressed_state['success_count']}/{compressed_state['total_steps']} recent steps succeeded",
        ]
        
        if compressed_state["failed_actions"]:
            lines.append("Recent Failures:")
            for fa in compressed_state["failed_actions"]:
                lines.append(f"  • {fa}")
        else:
            lines.append("Recent Failures: None")
        
        lines.append(f"Recommendation: {compressed_state['recommendation']}")
        lines.append("=" * 40)
        
        return "\n".join(lines)