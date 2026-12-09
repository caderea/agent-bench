"""ALFWorld adapter (setup and split follow MPO / ETO / ReAct: eval_out_of_distribution = valid_unseen, 134)."""
from __future__ import annotations

import os
import re

import yaml

from .base import Env, StepResult, TaskInfo

PREFIXES = {
    "pick_and_place": "put",
    "pick_clean_then_place": "clean",
    "pick_heat_then_place": "heat",
    "pick_cool_then_place": "cool",
    "look_at_obj": "examine",
    "pick_two_obj": "puttwo",
}
_SPLITS = {"train": ("train", 3553), "dev": ("eval_in_distribution", 140),
           "test": ("eval_out_of_distribution", 134)}
_STATE_CHANGE = ("You pick up", "You put", "You open", "You close", "You clean", "You heat",
                 "You cool", "You turn on", "You turn off", "You slice")


def _process_ob(ob: str) -> str:
    if ob.startswith("You arrive at loc "):
        ob = ob[ob.find(". ") + 2:]
    return ob


class AlfWorldEnv(Env):
    name = "alfworld"

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self._env = None
        self._cursor = 0  # index of the next game env.reset() will load
        self._won = False

    def _ensure_env(self):
        if self._env is not None:
            return
        import alfworld.agents.environment as envs

        data_dir = self.cfg["data_dir"]
        os.environ["ALFWORLD_DATA"] = data_dir
        with open(os.path.join(data_dir, "base_config.yaml")) as f:
            config = yaml.safe_load(f)
        split = _SPLITS[self.cfg.get("split", "test")][0]
        env = getattr(envs, config["env"]["type"])(config, train_eval=split)
        self._env = env.init_env(batch_size=1)
        self._cursor = 0

    def task_ids(self, split: str) -> list[str]:
        return [str(i) for i in range(_SPLITS[split][1])]

    def reset(self, task_id: str) -> TaskInfo:
        """Games are served in a fixed order; tasks must be requested in ascending order per worker."""
        self._ensure_env()
        idx = int(task_id)
        if idx < self._cursor:  # rewind: rebuild the env
            self._env = None
            self._ensure_env()
        if idx > self._cursor:
            self._env.skip(idx - self._cursor)
            self._cursor = idx
        obs, info = self._env.reset()
        self._cursor += 1
        obs = "\n".join(obs[0].split("\n\n")[1:])
        game_file = info["extra.gamefile"][0]
        name = "/".join(game_file.split("/")[-3:-1])
        ttype = next(k for k in PREFIXES if name.startswith(k))
        self._won = False
        return TaskInfo(task_id=task_id, task_text=obs, task_type=ttype, meta={"game": name})

    def parse_action(self, text: str) -> str | None:
        m = re.search(r"Action:\s*(.*)", text or "")
        if not m:
            return None
        action = m.group(1).strip().split("\n")[0].strip()
        put = re.findall(r"put\s+(.*)\s+[io]n\s+(.*)", action)
        if put:
            action = f"put {put[0][0]} in/on {put[0][1]}"
        return action or None

    def step(self, action: str) -> StepResult:
        obs, _, done, info = self._env.step([action])
        obs = _process_ob(obs[0])
        won = bool(info["won"][0])
        self._won = self._won or won
        return StepResult(
            observation=obs, done=bool(done[0]) or won,
            error=obs.strip().startswith("Nothing happens"),
            state_change=obs.startswith(_STATE_CHANGE),
            info={"won": won},
        )

    def result(self) -> dict:
        return {"success": self._won, "reward": float(self._won)}
