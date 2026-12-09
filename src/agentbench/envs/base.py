from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class TaskInfo:
    task_id: str
    task_text: str            # what the agent sees as its task (goes after the ICL example)
    task_type: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class StepResult:
    observation: str          # text shown to the model as the next observation (without "Observation: ")
    done: bool                # episode terminated by the environment
    error: bool = False       # VBL: "o' indicates failure"
    state_change: bool = False  # VBL: "o' indicates a material state change"
    info: dict[str, Any] = field(default_factory=dict)


class Env:
    """Unified interface used by every method.

    reset(task_id) -> TaskInfo
    parse_action(llm_text) -> action str, or None if the output is malformed
    step(action) -> StepResult
    result() -> {"success": bool, "reward": float, ...}   (call after the episode)
    """

    name = "base"

    def task_ids(self, split: str) -> list[str]:
        raise NotImplementedError

    def reset(self, task_id: str) -> TaskInfo:
        raise NotImplementedError

    def parse_action(self, text: str) -> str | None:
        raise NotImplementedError

    def step(self, action: str) -> StepResult:
        raise NotImplementedError

    def invalid_format_observation(self) -> str:
        return "Invalid format. Your output must contain exactly one 'Action: ...'."

    def result(self) -> dict[str, Any]:
        raise NotImplementedError

    def close(self) -> None:
        pass


def make_env(env_cfg: dict) -> Env:
    name = env_cfg["name"]
    if name == "alfworld":
        from .alfworld_env import AlfWorldEnv
        return AlfWorldEnv(env_cfg)
    if name == "sciworld":
        from .sciworld_env import SciWorldEnv
        return SciWorldEnv(env_cfg)
    if name == "appworld":
        from .appworld_env import AppWorldEnv
        return AppWorldEnv(env_cfg)
    if name == "mock":
        from .mock_env import MockEnv
        return MockEnv(env_cfg)
    raise ValueError(name)
