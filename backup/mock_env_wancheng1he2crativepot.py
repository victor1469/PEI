"""
Mock Minecraft Environment for Phase 1 Experiments.
No real Minecraft game needed. Returns fake observations
with the exact same structure as real VoyagerEnv.
"""

import random
import time


class MockVoyagerEnv:
    def __init__(self, success_rate=0.72, max_steps_per_task=4):
        self.success_rate = success_rate
        self.max_steps_per_task = max_steps_per_task
        self.step_count = 0
        self.task_step_count = 0
        self.current_task = ""
        self.inventory = {}
        self.position = {"x": 8.3, "y": 63.0, "z": -28.5}
        self.biome = "forest"
        self.health = 20.0
        self.hunger = 20.0
        self.block_records = {"dirt", "grass_block", "oak_log", "birch_log", "stone"}
        self.nearby_chests = {}
        random.seed(42)

    def reset(self, options=None):
        """Return initial observation events."""
        self.step_count = 0
        self.task_step_count = 0
        self.inventory = {}
        self.position = {"x": 8.3, "y": 63.0, "z": -28.5}
        self.health = 20.0
        self.hunger = 20.0
        self.block_records = {"dirt", "grass_block", "oak_log", "birch_log", "stone"}
        self.nearby_chests = {}
        return [("observe", self._make_observe())]

    def step(self, code, programs=None):
        """
        Simulate one step. Returns list of (event_type, event_data).
        """
        self.step_count += 1
        self.task_step_count += 1
        time.sleep(0.05)  # Simulate network delay

        forced_success = self.task_step_count >= self.max_steps_per_task
        is_success = forced_success or (random.random() < self.success_rate)

        if is_success:
            chat = f"Step {self.task_step_count}: action completed."
            # Occasionally add a save event
            if random.random() < 0.3:
                save_event = ("onSave", {
                    "onSave": "oak_log_mined",
                    "status": {"position": dict(self.position)}
                })
                return [("onChat", {"onChat": chat}), save_event, ("observe", self._make_observe())]
            return [("onChat", {"onChat": chat}), ("observe", self._make_observe())]
        else:
            error = random.choice([
                "Timeout: bot took too long to reach target",
                "Error: target block not found within maxDistance",
                "Error: insufficient materials in inventory",
                "Error: attacked by zombie, health dropped",
            ])
            self.health = max(1.0, self.health - random.uniform(2, 8))
            return [("onError", {"onError": error}), ("observe", self._make_observe())]

    def _update_inventory(self):
        items = ["oak_log", "birch_log", "dirt", "cobblestone", "stick", "planks", "crafting_table"]
        item = random.choice(items)
        self.inventory[item] = self.inventory.get(item, 0) + random.randint(1, 3)
        self.block_records.add(item)
        if random.random() < 0.1 and len(self.nearby_chests) < 3:
            pos = f"({int(self.position['x'])}, {int(self.position['y'])}, {int(self.position['z'])})"
            self.nearby_chests[pos] = {"oak_log": 2, "dirt": 5}

    def _make_observe(self):
        self._update_inventory()
        self.position["x"] += random.uniform(-3, 3)
        self.position["z"] += random.uniform(-3, 3)

        voxels = list(self.block_records)[:10]
        entities = {
            "spider": random.randint(2, 8),
            "zombie": random.randint(3, 12),
            "bat": random.randint(0, 3),
        }
        if random.random() > 0.7:
            entities["creeper"] = random.randint(1, 2)
        entities = {k: v for k, v in entities.items() if v > 0}

        return {
            "status": {
                "biome": self.biome,
                "timeOfDay": "day" if random.random() > 0.25 else "night",
                "entities": entities,
                "health": round(self.health, 1),
                "food": round(self.hunger, 1),
                "position": {
                    "x": round(self.position["x"], 1),
                    "y": round(self.position["y"], 1),
                    "z": round(self.position["z"], 1),
                },
                "equipment": [None, None, None, None, None, None],
                "inventoryUsed": len(self.inventory),
            },
            "voxels": voxels,
            "inventory": dict(self.inventory),
            "nearbyChests": dict(self.nearby_chests),
            "blockRecords": list(self.block_records),
        }

    def close(self):
        pass