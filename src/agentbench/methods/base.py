"""Shared executor loop for NoThinking / ReAct / ReflAct.

The three differ only in instruction + ICL (prompts/__init__.py); the loop is identical
(ReflAct §4: "the only difference from ReAct"). One LLM call per environment step.
"""
from __future__ import annotations

from typing import Any

from ..envs.base import Env, TaskInfo
from ..llm.client import LLM
from ..prompts import initial_user_message


def truncate_history(history: list[dict], char_limit: int | None) -> list[dict]:
    """Keep the first (instruction + ICL + task) message and drop the oldest (assistant, observation)
    pairs until the trajectory part fits `char_limit` (VBL App. G: AppWorld 20,000 chars)."""
    if not char_limit:
        return history
    head, rest = history[0], history[1:]
    total = sum(len(m["content"]) for m in rest)
    n_dropped = 0
    while len(rest) > 2 and total > char_limit:
        total -= len(rest[0]["content"]) + len(rest[1]["content"])
        rest = rest[2:]
        n_dropped += 1
    if n_dropped:
        head = {"role": "user", "content": head["content"] + f"\n\n[{n_dropped} earlier turns omitted]"}
    return [head] + rest


class Episode:
    """Book-keeping shared by all methods: history, trajectory log, step counter."""

    def __init__(self, env: Env, llm: LLM, env_cfg: dict, method: str, task: TaskInfo):
        self.env, self.llm, self.env_cfg, self.method, self.task = env, llm, env_cfg, method, task
        self.history: list[dict] = [{"role": "user", "content": initial_user_message(
            env.name, method, task.task_text, task.task_type)}]
        self.t = 0
        self.done = False
        self.n_format_errors = 0
        self.n_env_errors = 0
        self.steps_log: list[dict[str, Any]] = []
        self.last_obs = task.task_text

    def messages(self, extra_context: str | None = None) -> list[dict]:
        msgs = truncate_history(self.history, self.env_cfg.get("history_char_limit"))
        if extra_context:
            msgs = msgs[:-1] + [{"role": msgs[-1]["role"], "content": msgs[-1]["content"] + "\n" + extra_context}]
        return msgs

    def act(self, extra_context: str | None = None):
        """One executor call + one environment step. Returns (action, StepResult|None, raw_text)."""
        text = self.llm.chat(self.messages(extra_context),
                             max_tokens=self.env_cfg.get("executor_max_tokens", 512),
                             call_type="executor", step=self.t)
        self.history.append({"role": "assistant", "content": text})
        action = self.env.parse_action(text)
        if action is None:
            res = None
            obs = self.env.invalid_format_observation()
            self.n_format_errors += 1
        else:
            res = self.env.step(action)
            obs = res.observation
            self.n_env_errors += int(res.error)
            self.done = res.done
        self.history.append({"role": "user", "content": f"Observation: {obs}"})
        self.steps_log.append({"step": self.t, "action": action, "observation": obs[:2000],
                               "error": res.error if res else True})
        self.last_obs = obs
        self.t += 1
        return action, res, text


def run_linear(env: Env, llm: LLM, env_cfg: dict, method_cfg: dict, task: TaskInfo) -> dict:
    ep = Episode(env, llm, env_cfg, method_cfg["name"], task)
    B = env_cfg["step_budget"]
    while ep.t < B and not ep.done:
        ep.act()
    return {"episode": ep, "extra": {}}
