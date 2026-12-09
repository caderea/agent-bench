"""VBL: Verify–Backtrack Loop (Liu et al., 2026, arXiv 2610.41564), Algorithm B.1 + Table C.1.

ReAct executor + bounded goal stack + schema-constrained Verify / Diagnose side channels + episode buffer.

Implementation notes (where the paper under-specifies, marked RECONSTRUCTED):
- Verify/Diagnose JSON schemas: verbatim from App. D. Instruction text: App. F.2 (AppWorld, verbatim excerpts);
  ALFWorld/ScienceWorld rules paraphrased from App. F.3/F.4 ("prerequisites must be concrete admissible commands").
- Summarize prompt: RECONSTRUCTED (paper only says "short Summarize/Update writes").
- Root goal: alignment holds trivially (§3.2), so 'misaligned' at the root is ignored and 'complete' at the root
  is only honoured when the environment reports done (otherwise Pop() would end the episode early).
- "g complete under o'" for a non-root goal: the executed action equals the prerequisite command (ALF/SciW),
  otherwise completion is detected by the next Verify (re-armed by the state change).
- Failure / material state change signals come from the env adapter (StepResult.error / .state_change).
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from ..envs.base import Env, TaskInfo
from ..llm.client import LLM
from .base import Episode

VERIFY_SCHEMA = """{"alignment": "aligned" | "misaligned" | "complete",
 "readiness": "ready" | "blocked" | "unknown",
 "prerequisite": "<one concrete subgoal if blocked, else empty>",
 "evidence": "<brief>"}"""
DIAGNOSE_SCHEMA = """{"type": "MISSING_PRECOND" | "WRONG_DECOMPOSITION" | "TRANSIENT" | "UNRECOVERABLE",
 "precondition": "<subgoal if MISSING_PRECOND, else empty>",
 "reason": "<brief>"}"""

_ENV_DESC = {
    "alfworld": "a text-based household environment (ALFWorld)",
    "sciworld": "a text-based science laboratory environment (ScienceWorld)",
    "appworld": "a Python REPL operating apps through their APIs (AppWorld)",
    "mock": "a tiny text environment",
}
_ENV_RULES = {
    "alfworld": ("Prerequisites must be ONE concrete admissible household command, e.g. \"go to desk 1\", "
                 "\"open fridge 1\", \"take apple 1 from countertop 2\". Admissible verbs: go to, take ... from, put ... in/on, "
                 "open, close, use, clean ... with, heat ... with, cool ... with. Vague proposals such as \"search everywhere\" "
                 "or \"explore\" are rejected."),
    "sciworld": ("Prerequisites must be ONE concrete admissible ScienceWorld command, e.g. \"teleport to kitchen\", "
                 "\"pick up thermometer\", \"activate stove\", \"move metal pot to stove\". Vague proposals such as "
                 "\"explore\" or \"look everywhere\" are rejected."),
    "appworld": ("Prerequisites must be a concrete state to obtain (e.g. \"log in to venmo and store the access_token\", "
                 "\"fetch the id of contact Nancy\"). Never propose vague explore / read-docs steps; vague API-discovery "
                 "proposals are rejected."),
    "mock": "Prerequisites must be one concrete command such as \"take key 1\".",
}
_VAGUE = re.compile(r"\b(explore|read (the )?docs?|documentation|search everywhere|look everywhere|look around everywhere|"
                    r"figure out|find out more|investigate|understand the|check (the )?api|api discovery|"
                    r"show_api|look for (more )?information)\b", re.I)
_ADMISSIBLE_VERBS = {
    "alfworld": re.compile(r"^(go to|take|put|open|close|use|clean|heat|cool|examine|inventory|look)\b", re.I),
    "sciworld": re.compile(r"^(open|close|activate|deactivate|connect|disconnect|use|look|examine|read|move|"
                           r"pick up|pour|mix|teleport to|focus on|wait|eat|flush|dunk|put down|drop)\b", re.I),
    "mock": re.compile(r"^(take|open|go to)\b", re.I),
}


@dataclass
class Goal:
    desc: str
    parent: "Goal | None" = None
    n_err: int = 0
    n_retry: int = 0
    proposed: set[str] = field(default_factory=set)
    n_push: int = 0
    n_bt: int = 0
    failed: bool = False

    @property
    def is_root(self) -> bool:
        return self.parent is None


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip().lower().rstrip("."))


def _parse_json(text: str) -> dict | None:
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        try:
            return json.loads(re.sub(r",\s*}", "}", m.group(0).replace("'", '"')))
        except Exception:
            return None


class VBLController:
    def __init__(self, env: Env, llm: LLM, env_cfg: dict, cfg: dict, task: TaskInfo):
        self.env, self.llm, self.env_cfg, self.cfg, self.task = env, llm, env_cfg, cfg, task
        self.ep = Episode(env, llm, env_cfg, "vbl", task)
        self.root = Goal(desc=task.task_text if env.name != "appworld" else task.task_text.split("Task:", 1)[-1].strip())
        self.stack: list[Goal] = [self.root]
        self.buffer: list[dict[str, Any]] = []
        self.due = True
        self.B = env_cfg["step_budget"]
        self.call_budget = cfg.get("llm_call_budget_factor", 2) * self.B
        self.ops: dict[str, int] = {"push": 0, "pop": 0, "backtrack": 0, "retry": 0, "verify": 0,
                                    "diagnose": 0, "summarize": 0, "rejected_prereq": 0}
        self.events: list[dict] = []

    # ------------------------------------------------------------------ helpers
    @property
    def top(self) -> Goal:
        return self.stack[-1]

    def _budget_left(self) -> bool:
        return self.llm.ledger.n_calls < self.call_budget

    def _stack_view(self) -> str:
        lines = []
        for i, g in enumerate(self.stack):
            tag = "root" if g.is_root else f"sub{i}"
            lines.append(f"  [{i}] ({tag}) {g.desc}" + ("   <- TOP (current focus)" if i == len(self.stack) - 1 else ""))
        return "\n".join(lines)

    def _recent(self) -> str:
        k = self.cfg.get("recent_window", 6)
        rows = self.ep.steps_log[-k:]
        if not rows:
            return "  (no actions yet)"
        return "\n".join(f"  Action: {r['action']}\n  Observation: {r['observation'][:600]}" for r in rows)

    def retrieve(self, g: Goal) -> list[dict]:
        """App. E: records matching the active goal text, or the current failure type."""
        k = self.cfg.get("retrieve_k", 3)
        last_attr = next((r["attribution"] for r in reversed(self.buffer)
                          if r["goal"] == g.desc and r["attribution"]), None)
        hits = [r for r in self.buffer if _norm(r["goal"]) == _norm(g.desc)
                or (last_attr and r["attribution"] == last_attr)]
        return hits[-k:]

    def _notes(self, g: Goal) -> str:
        recs = self.retrieve(g)
        if not recs:
            return ""
        return "\n".join(f"- goal: {r['goal']} | outcome: {r['outcome']} | attribution: {r['attribution'] or '-'} "
                         f"| recovery: {r['recovery']}" for r in recs)

    def admissible(self, g: Goal, p: str) -> bool:
        p = (p or "").strip()
        if not p or len(p) > 300 or _VAGUE.search(p):
            return False
        verbs = _ADMISSIBLE_VERBS.get(self.env.name)
        if verbs is not None and not verbs.match(p):
            return False
        np_ = _norm(p)
        if np_ in {_norm(x) for x in g.proposed} or np_ in {_norm(x.desc) for x in self.stack}:
            return False
        if len(self.stack) + 1 > self.cfg.get("d_max", 6):
            return False
        limit = self.cfg.get("l_push_root", 1) if g.is_root else self.cfg.get("l_push", 4)
        return g.n_push < limit

    # ------------------------------------------------------------------ stack ops
    def push(self, g: Goal, p: str, why: str):
        g.proposed.add(p)
        g.n_push += 1
        self.stack.append(Goal(desc=p, parent=g))
        self.ops["push"] += 1
        self.events.append({"t": self.ep.t, "op": "push", "goal": p, "from": g.desc, "why": why})

    def pop(self, why: str):
        g = self.stack.pop()
        self.ops["pop"] += 1
        self.events.append({"t": self.ep.t, "op": "pop", "goal": g.desc, "why": why})

    def backtrack(self, g: Goal, why: str) -> bool:
        """BacktrackTo(parent of g). At the root: invalidate decomposition but keep g0."""
        target = g.parent or g
        if target.n_bt >= self.cfg.get("l_bt", 3):
            self.events.append({"t": self.ep.t, "op": "backtrack_skipped", "goal": g.desc, "why": why})
            return False
        target.n_bt += 1
        while self.top is not target:
            self.stack.pop()
        if target is g:  # root: reset its local counters
            g.n_err, g.n_retry = 0, 0
        target.n_err = 0
        self.ops["backtrack"] += 1
        self.events.append({"t": self.ep.t, "op": "backtrack", "from": g.desc, "to": target.desc, "why": why})
        return True

    # ------------------------------------------------------------------ side channels
    def _side_call(self, system: str, user: str, max_tokens: int, call_type: str) -> dict | None:
        text = self.llm.chat([{"role": "system", "content": system}, {"role": "user", "content": user}],
                             max_tokens=max_tokens, call_type=call_type, step=self.ep.t)
        return _parse_json(text)

    def verify(self, g: Goal) -> dict:
        self.ops["verify"] += 1
        env = self.env.name
        if g.is_root:
            if env == "appworld":
                rule = ("Verify (root): check ONLY for a missing login/auth step; do not decompose the root into "
                        "other subgoals. alignment is \"aligned\" unless the task is already fully completed.")
            else:
                rule = ("Verify (root): the root is the task itself, so alignment is \"aligned\" unless the task is "
                        "already fully completed. Set readiness=\"blocked\" ONLY if one specific concrete command must "
                        "clearly happen before any progress is possible; do not decompose the root into a plan.")
        else:
            rule = ("Verify (non-root): before executing the TOP goal, decide (1) whether it is already complete, "
                    "(2) whether it still serves the root task (misaligned if not), and (3) whether it can be attempted "
                    "now. readiness=\"blocked\" ONLY for a specific missing prerequisite. Never propose vague explore / "
                    "read-docs steps. The prerequisite must be concrete and different from the TOP goal.")
        system = (f"You are the Verify module of a goal-stack controller for an agent acting in {_ENV_DESC[env]}. "
                  f"Respond with ONLY one JSON object of this form:\n{VERIFY_SCHEMA}")
        notes = self._notes(g)
        user = (f"Root task: {self.root.desc}\n\nGoal stack (bottom -> top):\n{self._stack_view()}\n\n"
                f"TOP goal: {g.desc}\n\nCurrent observation:\n{self.ep.last_obs[:1500]}\n\n"
                f"Recent execution:\n{self._recent()}\n\n"
                + (f"Relevant episode notes:\n{notes}\n\n" if notes else "")
                + f"{rule}\n{_ENV_RULES[env]}\n\nReturn the JSON now.")
        out = self._side_call(system, user, self.cfg.get("verify_max_tokens", 200), "verify") or {}
        if "ready" in out and "alignment" not in out:  # released compact form (App. D)
            ready = str(out.get("ready")).strip() in ("1", "true", "True")
            out = {"alignment": "aligned", "readiness": "ready" if ready else "blocked",
                   "prerequisite": out.get("missing_precondition", ""), "evidence": out.get("reason", "")}
        return {"alignment": str(out.get("alignment", "aligned")).lower(),
                "readiness": str(out.get("readiness", "unknown")).lower(),
                "prerequisite": str(out.get("prerequisite", "") or ""),
                "evidence": str(out.get("evidence", "") or "")}

    def diagnose(self, g: Goal, action: str | None) -> dict:
        self.ops["diagnose"] += 1
        env = self.env.name
        system = (f"You are the Diagnose module of a goal-stack controller for an agent acting in {_ENV_DESC[env]}. "
                  f"Respond with ONLY one JSON object of this form:\n{DIAGNOSE_SCHEMA}")
        notes = self._notes(g)
        user = (f"Root task: {self.root.desc}\n\nGoal stack (bottom -> top):\n{self._stack_view()}\n\n"
                f"The TOP goal \"{g.desc}\" failed {self.cfg.get('k_diag', 2)} times in a row.\n"
                f"Last action: {action}\nLast observation:\n{self.ep.last_obs[:1500]}\n\n"
                f"Recent execution:\n{self._recent()}\n\n"
                + (f"Relevant episode notes:\n{notes}\n\n" if notes else "")
                + "Classify the failure as MISSING_PRECOND (a concrete prerequisite state is missing), "
                  "WRONG_DECOMPOSITION (the TOP goal itself is the wrong subgoal), TRANSIENT (a local mistake such as a "
                  "typo or wrong argument; retrying is reasonable) or UNRECOVERABLE. precondition must be a concrete "
                  f"state to obtain; vague proposals are treated as TRANSIENT.\n{_ENV_RULES[env]}\n\nReturn the JSON now.")
        out = self._side_call(system, user, self.cfg.get("diagnose_max_tokens", 300), "diagnose") or {}
        z = str(out.get("type", "TRANSIENT")).upper().replace(" ", "_")
        if z not in ("MISSING_PRECOND", "WRONG_DECOMPOSITION", "TRANSIENT", "UNRECOVERABLE"):
            z = "TRANSIENT"
        p = str(out.get("precondition", "") or "")
        if z == "MISSING_PRECOND" and _VAGUE.search(p):
            z = "TRANSIENT"  # App. D: vague proposals are rejected and treated as TRANSIENT
        return {"type": z, "precondition": p, "reason": str(out.get("reason", "") or "")}

    def summarize(self, g: Goal, recovery: str, attribution: str = ""):
        """App. E write rule: append a record when a goal is popped or a path is abandoned."""
        outcome = self.ep.last_obs[:300]
        if self.cfg.get("summarize_with_llm", True) and self._budget_left():
            self.ops["summarize"] += 1
            system = ("You are the Summarize module of a goal-stack controller. In ONE short sentence, state what was "
                      "achieved or learned while pursuing the given goal, grounded only in the observations.")
            user = (f"Root task: {self.root.desc}\nGoal: {g.desc}\nRecovery applied: {recovery}\n"
                    f"Recent execution:\n{self._recent()}\n\nOne-sentence summary:")
            outcome = self.llm.chat([{"role": "system", "content": system}, {"role": "user", "content": user}],
                                    max_tokens=self.cfg.get("summarize_max_tokens", 96),
                                    call_type="summarize", step=self.ep.t).strip()[:400]
        last = self.ep.steps_log[-1] if self.ep.steps_log else {}
        self.buffer.append({"goal": g.desc, "context": self.ep.last_obs[:200], "action": last.get("action"),
                            "outcome": outcome, "attribution": attribution, "recovery": recovery})

    def update(self, g: Goal, action, z: str, p: str, e: str, recovery: str):
        """App. E: Update stores the failing action/observation, attribution, prerequisite and recovery."""
        self.buffer.append({"goal": g.desc, "context": self.ep.last_obs[:200], "action": action,
                            "outcome": f"failed: {self.ep.last_obs[:200]}", "attribution": z,
                            "recovery": recovery + (f" ({p})" if p else "") + (f" - {e}" if e else "")})

    # ------------------------------------------------------------------ main loop (Algorithm B.1)
    def _goal_completed(self, g: Goal, action: str | None, res) -> bool:
        if res is None:
            return False
        if g.is_root:
            return res.done
        if self.env.name in ("alfworld", "sciworld", "mock"):
            return (not res.error) and _norm(action) == _norm(g.desc)
        return False

    def run(self) -> dict:
        K = self.cfg.get("k_diag", 2)
        n_max = self.cfg.get("n_max", 8)
        en_verify = self.cfg.get("enable_verify", True)
        en_diag = self.cfg.get("enable_diagnose", True)
        while self.stack and self.ep.t < self.B and not self.ep.done and self._budget_left():
            g = self.top
            # ---- Verify gate (lines 6-16)
            if self.due and en_verify:
                self.due = False
                v = self.verify(g)
                self.events.append({"t": self.ep.t, "op": "verify", "goal": g.desc, **v})
                if v["alignment"] == "complete" and not g.is_root:
                    self.summarize(g, "Pop")
                    self.pop("verify:complete")
                    self.due = True
                    continue
                if v["alignment"] == "misaligned" and not g.is_root:
                    self.summarize(g, "BacktrackTo")
                    g.failed = True
                    self.backtrack(g, "verify:misaligned")
                    self.due = True
                    continue
                if v["readiness"] == "blocked":
                    if self.admissible(g, v["prerequisite"]):
                        self.push(g, v["prerequisite"].strip(), "verify:blocked")
                        self.due = True
                        continue
                    if v["prerequisite"]:
                        self.ops["rejected_prereq"] += 1
                if not self._budget_left():
                    break
            # ---- Execute (lines 17-18)
            ctx = None
            if not g.is_root:
                ctx = f"Current subgoal focus: {g.desc}"
            notes = self._notes(g)
            if notes:
                ctx = (ctx + "\n" if ctx else "") + f"Notes from this episode:\n{notes}"
            action, res, _ = self.ep.act(ctx)
            if self.ep.done:
                break
            # ---- Completion (lines 19-21)
            if self._goal_completed(g, action, res):
                self.summarize(g, "Pop")
                if not g.is_root:
                    self.pop("executor:complete")
                self.due = True
                continue
            # ---- Failure handling (lines 22-34)
            failed = res is None or res.error
            if failed:
                g.n_err += 1
                self.due = True
                if g.n_err >= K and en_diag and self._budget_left():
                    d = self.diagnose(g, action)
                    self.events.append({"t": self.ep.t, "op": "diagnose", "goal": g.desc, **d})
                    g.n_err = 0
                    z, p = d["type"], d["precondition"].strip()
                    if z == "MISSING_PRECOND" and self.admissible(g, p):
                        self.update(g, action, z, p, d["reason"], "Push")
                        self.push(g, p, "diagnose:missing_precond")
                    elif z == "TRANSIENT" and g.n_retry < n_max:
                        g.n_retry += 1
                        self.ops["retry"] += 1
                        self.update(g, action, z, p, d["reason"], "retry")
                    else:
                        self.update(g, action, z, p, d["reason"], "BacktrackTo")
                        g.failed = True
                        self.summarize(g, "BacktrackTo", attribution=z)
                        self.backtrack(g, f"diagnose:{z.lower()}")
                    self.due = True
            elif res is not None and res.state_change:
                g.n_err = 0
                self.due = True
            else:
                g.n_err = 0
        stop = ("env_done" if self.ep.done else "step_budget" if self.ep.t >= self.B
                else "llm_call_budget" if not self._budget_left() else "stack_empty")
        return {"episode": self.ep, "extra": {"vbl_ops": self.ops, "vbl_events": self.events,
                                              "stop_reason": stop, "final_stack_depth": len(self.stack)}}


def run_vbl(env: Env, llm: LLM, env_cfg: dict, method_cfg: dict, task: TaskInfo) -> dict:
    return VBLController(env, llm, env_cfg, method_cfg, task).run()
