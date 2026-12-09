"""ScienceWorld adapter (MPO/ETO test split: 211 variations over 24 task types, simplification 'easy').

Success follows ReflAct App. D: success iff progress reward >= success_threshold (0.7), because the official
completion flag can fire at low progress. Progress reward = max score seen during the episode / 100 (as in MPO).
"""
from __future__ import annotations

import json
import os
import re

from .base import Env, StepResult, TaskInfo

_ERRORS = ("No known action matches that input", "Invalid action", "ambiguous request",
           "It's not clear how to", "Unknown action", "can't")


class SciWorldEnv(Env):
    name = "sciworld"

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self._env = None
        d = cfg["data_dir"]
        self._indices = {s: json.load(open(os.path.join(d, f"{s}_indices.json")))
                         for s in ("test", "dev", "train") if os.path.exists(os.path.join(d, f"{s}_indices.json"))}
        self._name2id = json.load(open(os.path.join(d, "taskname2id.json")))
        self._id2key = {}
        for split, items in self._indices.items():
            for name, var in items:
                self._id2key[f"{self._name2id[name]}_{var}"] = (name, var)
        self._best = 0.0
        self._last_score = 0.0

    def _ensure_env(self):
        if self._env is None:
            from scienceworld import ScienceWorldEnv
            jar = self.cfg.get("jar_path")
            self._env = ScienceWorldEnv("", jar, envStepLimit=10_000) if jar else ScienceWorldEnv("", envStepLimit=10_000)

    def task_ids(self, split: str) -> list[str]:
        return [f"{self._name2id[n]}_{v}" for n, v in self._indices[split]]

    def reset(self, task_id: str) -> TaskInfo:
        self._ensure_env()
        name, var = self._id2key[task_id]
        self._env.load(name, var, simplificationStr=self.cfg.get("simplification", "easy"),
                       generateGoldPath=False)
        _, info = self._env.reset()
        self._best, self._last_score = 0.0, 0.0
        return TaskInfo(task_id=task_id, task_text=info["taskDesc"], task_type=name,
                        meta={"variation": var})

    def parse_action(self, text: str) -> str | None:
        m = re.search(r"Action:\s*(.*)", text or "")
        if not m:
            return None
        return m.group(1).strip().split("\n")[0].strip() or None

    def step(self, action: str) -> StepResult:
        try:
            obs, _, done, info = self._env.step(action)
        except AssertionError:
            return StepResult("Invalid action!", done=False, error=True)
        raw = info.get("raw_score")
        score = float(raw) if raw is not None else float(info.get("score", 0)) / 100.0
        prev = self._last_score
        self._last_score = score
        self._best = max(self._best, score)
        err = any(e.lower() in obs.lower() for e in _ERRORS)
        return StepResult(
            observation=obs, done=bool(done),
            error=err or score < prev,
            state_change=(score > prev) or obs.startswith(("You move", "You pour", "You teleport",
                                                            "You focus", "You pick up", "You put")),
            info={"score": score},
        )

    def result(self) -> dict:
        thr = self.cfg.get("success_threshold", 0.7)
        return {"success": self._best >= thr, "reward": max(self._best, 0.0)}

    def close(self):
        if self._env is not None:
            try:
                self._env.close()
            except Exception:
                pass
