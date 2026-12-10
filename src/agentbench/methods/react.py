"""ReAct, original design (Yao et al., ICLR 2023, arXiv 2210.03629; github.com/ysymyth/ReAct, alfworld.ipynb).

Faithful to the original:
- Sparse reasoning: a thought is itself an action "think: ..." that the environment answers with "OK.";
  the model decides when (and whether) to think. Every model call -- think or act -- uses one step of the
  budget (original: `for i in range(1, 50)` over all calls).
- ALFWorld prompt = original header + the two task-type-specific examples, verbatim
  (prompts/data/alfworld_react_yao.json = alfworld_3prompts.json, react_{type}_1 + react_{type}_0) +
  "\nHere is the task.\n" + observation. No other instruction.
- One action per call: generation stops at the first newline (original: stop=['\\n'], max_tokens=100).

Chat adaptation (the original used text-davinci-002 text completion): header + examples + task go in the
first user message; each action is an assistant turn and each raw observation (no "Observation:" prefix)
the next user turn, mirroring the original "> action\\nobservation" transcript. A leading ">" is stripped.

Not in the ReAct paper (adapted, same think-as-action design):
- ScienceWorld: environment description + action list (one example cannot cover the action space) +
  the one-shot from the shared ICL bank rewritten as "> think: ...\\nOK.\\n> action\\nobservation".
- AppWorld: API protocol + each turn is either one line "think: ..." (-> "OK.") or ONE python code block;
  code spans lines, so no newline stop there and max_tokens = env executor_max_tokens.

VBL's executor still uses the dense Thought/Action ReAct prompt in prompts/__init__.py (EXEC_METHOD vbl->react);
this module only defines the standalone `react` method.
"""
from __future__ import annotations

import json
import re
from contextlib import contextmanager
from functools import lru_cache

from ..envs.alfworld_env import PREFIXES
from ..envs.base import Env, TaskInfo
from ..llm.client import LLM
from ..prompts import _AW_PROTOCOL, _CODE, _AW_STEP1, _AW_STEP2, _SW_HEAD, _SW_TAIL, DATA
from .base import Episode

THINK_OBS = "OK."
_THINK_RE = re.compile(r"^\s*>?\s*think\s*:", re.I)


@lru_cache(maxsize=None)
def _alf_examples() -> dict:
    return json.load(open(DATA / "alfworld_react_yao.json"))


def _sciworld_example() -> str:
    msgs = json.load(open(DATA / "sciworld_icl_react.json"))
    out = msgs[0]["content"] + "\n"
    for m in msgs[1:]:
        c = m["content"]
        if m["role"] == "assistant":
            th = re.search(r"Thought:\s*(.*?)\s*(?:\n\s*Action:|$)", c, re.S)
            ac = re.search(r"Action:\s*(.*)", c)
            if th and th.group(1).strip():
                out += f"> think: {th.group(1).strip()}\n{THINK_OBS}\n"
            if ac:
                out += f"> {ac.group(1).strip()}\n"
        else:
            out += re.sub(r"^Observation:\s*", "", c) + "\n"
    return out


_AW_EXAMPLE = (
    "Example task: Pay my roommate $20 on Venmo for last week’s groceries.\n"
    f"> think: I need supervisor credentials and Venmo API docs before logging in.\n{THINK_OBS}\n"
    f"> {_CODE.format(_AW_STEP1)}\n{{...passwords...}} {{...venmo API list...}}\n"
    f"> think: I have credentials. Next I log into Venmo to obtain an access_token.\n{THINK_OBS}\n"
    f"> {_CODE.format(_AW_STEP2)}\n"
)


def first_message(env: str, task: TaskInfo) -> str:
    if env == "alfworld":
        v = PREFIXES[task.task_type]
        d = _alf_examples()
        return ("Interact with a household to solve a task. Here are two examples.\n"
                + d[f"react_{v}_1"] + d[f"react_{v}_0"] + "\nHere is the task.\n" + task.task_text)
    if env == "sciworld":
        head = _SW_HEAD.replace("For each of your turn, you will be given the observation of the last turn. ", "")
        return (head.rstrip() + _SW_TAIL + "\n\nHere is an example.\n" + _sciworld_example()
                + "\nHere is the task.\n" + task.task_text)
    if env == "appworld":
        return (_AW_PROTOCOL + "\nEach turn, output either one line \"think: <your reasoning>\" (the environment "
                "replies \"OK.\") or exactly ONE fenced Python code block, which is executed.\n"
                "Here is an example.\n" + _AW_EXAMPLE + "\nHere is the task.\n" + task.task_text)
    if env == "mock":
        return ("Interact with a room to solve a task. Here is an example.\nYour task is to: take coin from box.\n"
                "> think: The coin is in box 1.\nOK.\n> go to box 1\nYou arrive at box 1.\n"
                "\nHere is the task.\n" + task.task_text)
    raise ValueError(env)


def parse(env: Env, text: str) -> tuple[str, str | None, str]:
    """-> (kind, action, shown). kind in {"think", "act", "invalid"}; `shown` is what stays in the history
    (only the first line for line-based envs, as with the original newline stop)."""
    text = (text or "").strip()
    first = next((ln for ln in text.splitlines() if ln.strip()), "")
    if _THINK_RE.match(first):
        line = re.sub(r"^\s*>\s*", "", first).strip()
        return "think", line, line
    if env.name == "appworld":
        action = env.parse_action(text)
        return ("act" if action else "invalid"), action, text
    line = re.sub(r"^\s*>\s*", "", first).strip()
    line = re.sub(r"^Action\s*:\s*", "", line, flags=re.I).strip()
    action = env.parse_action("Action: " + line) if line else None
    return ("act" if action else "invalid"), action, line


@contextmanager
def _stop_at_newline(llm: LLM, on: bool):
    """Original ReAct generates with stop=['\\n']; passed to the endpoint via extra_body for this method only."""
    if not on:
        yield
        return
    old = llm.cfg.get("extra_body")
    llm.cfg["extra_body"] = {**(old or {}), "stop": ["\n"]}
    try:
        yield
    finally:
        llm.cfg["extra_body"] = old


class ReActEpisode(Episode):
    def __init__(self, env: Env, llm: LLM, env_cfg: dict, method_cfg: dict, task: TaskInfo):
        self.env, self.llm, self.env_cfg, self.method, self.task = env, llm, env_cfg, "react", task
        self.history = [{"role": "user", "content": first_message(env.name, task)}]
        self.t = 0
        self.done = False
        self.n_format_errors = 0
        self.n_env_errors = 0
        self.n_thinks = 0
        self.steps_log = []
        self.last_obs = task.task_text
        line_based = env.name != "appworld"
        self.max_tokens = (method_cfg.get("max_tokens", 100) if line_based
                           else env_cfg.get("executor_max_tokens", 1536))

    def act(self, extra_context: str | None = None):
        text = self.llm.chat(self.messages(), max_tokens=self.max_tokens, call_type="executor", step=self.t)
        kind, action, shown = parse(self.env, text)
        self.history.append({"role": "assistant", "content": shown})
        res = None
        if kind == "think":
            obs, err = THINK_OBS, False
            self.n_thinks += 1
        elif kind == "invalid":
            obs, err = self.env.invalid_format_observation(), True
            self.n_format_errors += 1
        else:
            res = self.env.step(action)
            obs, err = res.observation, res.error
            self.n_env_errors += int(res.error)
            self.done = res.done
        self.history.append({"role": "user", "content": obs})
        self.steps_log.append({"step": self.t, "action": action, "observation": obs[:2000], "error": err})
        self.last_obs = obs
        self.t += 1
        return action, res, text


def run_react(env: Env, llm: LLM, env_cfg: dict, method_cfg: dict, task: TaskInfo) -> dict:
    ep = ReActEpisode(env, llm, env_cfg, method_cfg, task)
    B = env_cfg["step_budget"]
    with _stop_at_newline(llm, env.name != "appworld" and method_cfg.get("stop_at_newline", True)):
        while ep.t < B and not ep.done:
            ep.act()
    return {"episode": ep, "extra": {"variant": "yao2023", "n_thinks": ep.n_thinks}}
