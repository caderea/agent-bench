"""AppWorld adapter (test_normal = 168, test_challenge = 417). Success = all unit tests pass."""
from __future__ import annotations

import re

from .base import Env, StepResult, TaskInfo

_CODE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.S)
_ERR_RE = re.compile(r"(Traceback \(most recent call last\)|Execution failed|Exception:|\w+Error:|status code is \d{3})")
_READONLY = re.compile(r"apis\.(api_docs|supervisor\.show_)|\.show_|\.search_|\.get_|print\(")


class AppWorldEnv(Env):
    name = "appworld"

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self._world = None
        self._task_id = None

    def task_ids(self, split: str) -> list[str]:
        from appworld import load_task_ids
        return list(load_task_ids(split))

    def reset(self, task_id: str) -> TaskInfo:
        from appworld import AppWorld

        self.close()
        self._task_id = task_id
        self._world = AppWorld(task_id=task_id, experiment_name=self.cfg.get("experiment_name", "agentbench"))
        t = self._world.task
        sup = t.supervisor
        text = (f"My name is: {sup.first_name} {sup.last_name}. My personal email is {sup.email} "
                f"and phone number is {sup.phone_number}.\nTask: {t.instruction}")
        return TaskInfo(task_id=task_id, task_text=text, task_type=None)

    def parse_action(self, text: str) -> str | None:
        blocks = _CODE_RE.findall(text or "")
        if not blocks:
            return None
        return blocks[0].strip() or None  # exactly ONE code block is executed per turn

    def invalid_format_observation(self) -> str:
        return "Invalid format. Your output must contain exactly one fenced ```python code block."

    def step(self, action: str) -> StepResult:
        out = self._world.execute(action)
        out = str(out)
        cap = self.cfg.get("max_output_chars")
        if cap and len(out) > cap:
            out = out[:cap] + f"\n...[truncated {len(out) - cap} chars]"
        done = bool(self._world.task_completed())
        err = bool(_ERR_RE.search(out))
        # material state change: a successful call to a non-read-only API (login, send, create, ...)
        state = (not err) and bool(re.search(r"apis\.\w+\.\w+\(", action)) and not all(
            _READONLY.search(line) or "apis." not in line for line in action.splitlines())
        return StepResult(observation=out or "Execution successful.", done=done, error=err,
                          state_change=state or ("access_token" in out))

    def result(self) -> dict:
        tracker = self._world.evaluate()
        success = getattr(tracker, "success", None)
        if success is None:
            success = tracker.to_dict().get("success", False)
        d = tracker.to_dict() if hasattr(tracker, "to_dict") else {}
        n_pass = d.get("num_passes", len(d.get("passes", [])))
        n_tests = d.get("num_tests", n_pass + len(d.get("failures", [])))
        return {"success": bool(success), "reward": (n_pass / n_tests) if n_tests else float(bool(success)),
                "tests_passed": n_pass, "tests_total": n_tests}

    def close(self):
        if self._world is not None:
            try:
                self._world.close()
            except Exception:
                pass
            self._world = None
