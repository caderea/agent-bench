"""Tiny deterministic text env for offline smoke tests: unlock a box with a key, take the coin."""
from __future__ import annotations

import re

from .base import Env, StepResult, TaskInfo


class MockEnv(Env):
    name = "mock"

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.n = cfg.get("n_tasks", 3)

    def task_ids(self, split: str) -> list[str]:
        return [str(i) for i in range(self.n)]

    def reset(self, task_id: str) -> TaskInfo:
        self.has_key = self.opened = self.won = False
        return TaskInfo(task_id, "You see a box 1 (locked) and a key 1.\nYour task is to: take coin from box.",
                        task_type="mock")

    def parse_action(self, text):
        m = re.search(r"Action:\s*(.*)", text or "")
        return m.group(1).strip().split("\n")[0] if m else None

    def step(self, action):
        a = action.strip()
        if a == "take key 1":
            self.has_key = True
            return StepResult("You pick up the key 1.", False, state_change=True)
        if a == "open box 1":
            if not self.has_key:
                return StepResult("Nothing happens. The box 1 is locked.", False, error=True)
            self.opened = True
            return StepResult("You open the box 1. In it, you see a coin 1.", False, state_change=True)
        if a == "take coin 1 from box 1" and self.opened:
            self.won = True
            return StepResult("You pick up the coin 1.", True, state_change=True)
        return StepResult("Nothing happens.", False, error=True)

    def result(self):
        return {"success": self.won, "reward": float(self.won)}
