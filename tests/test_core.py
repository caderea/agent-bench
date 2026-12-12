import json
from pathlib import Path

from agentbench.config import load_experiment
from agentbench.envs.alfworld_env import AlfWorldEnv
from agentbench.envs.appworld_env import AppWorldEnv
from agentbench.envs.base import TaskInfo
from agentbench.envs.mock_env import MockEnv
from agentbench.llm.client import LLM
from agentbench.llm.tokens import CallRecord, TokenLedger
from agentbench.methods.base import truncate_history
from agentbench.methods.vbl import Goal, VBLController, _parse_json
from agentbench.prompts import initial_user_message
from agentbench.report import summarize_case
from agentbench.runner import _shards, run_experiment

ROOT = Path(__file__).resolve().parents[1]


def test_ledger_rounds_sum_to_total():
    led = TokenLedger()
    led.add(CallRecord(0, "verify", 100, 10))
    led.add(CallRecord(0, "executor", 200, 20))
    led.add(CallRecord(1, "executor", 300, 30))
    rounds = led.per_round()
    assert [r["total_tokens"] for r in rounds] == [330, 330]
    assert led.totals()["total_tokens"] == 660
    assert led.totals()["tokens_by_call_type"] == {"verify": 110, "executor": 550}


def test_truncate_history_keeps_head_and_alternation():
    h = [{"role": "user", "content": "H" * 50}]
    for i in range(10):
        h += [{"role": "assistant", "content": "a" * 100}, {"role": "user", "content": "o" * 100}]
    out = truncate_history(h, 450)
    assert out[0]["content"].startswith("H" * 50) and "omitted" in out[0]["content"]
    assert out[1]["role"] == "assistant"
    assert sum(len(m["content"]) for m in out[1:]) <= 450
    assert truncate_history(h, None) is h


def test_parse_actions():
    alf = AlfWorldEnv({})
    assert alf.parse_action("Reflection: x.\nAction: put mug 1 in sink 1") == "put mug 1 in/on sink 1"
    assert alf.parse_action("Thought: no action") is None
    aw = AppWorldEnv({})
    assert aw.parse_action("Thought: t\n```python\nprint(1)\n```\n```python\nprint(2)\n```") == "print(1)"
    assert aw.parse_action("no code") is None


def test_prompts_per_method():
    t = "You are in the middle of a room.\nYour task is to: put a mug in sink."
    nt = initial_user_message("alfworld", "nothinking", t, "pick_and_place")
    ra = initial_user_message("alfworld", "react", t, "pick_and_place")
    rf = initial_user_message("alfworld", "reflact", t, "pick_and_place")
    vb = initial_user_message("alfworld", "vbl", t, "pick_and_place")
    assert "Thought:" not in nt.split("---")[1] and "Reflection:" not in nt.split("---")[1]
    assert "reflect in one sentence" in rf and "Reflection: Currently, I am at cabinet 1" in rf
    assert vb == ra  # VBL executor shares the ReAct instruction + ICL
    for m in ("nothinking", "react", "reflact"):
        assert "green paint" in initial_user_message("sciworld", m, "Your task is to boil water.")
        assert "```python" in initial_user_message("appworld", m, "Task: x")


def test_icl_banks_cover_all_types():
    for m in ("nothinking", "react", "reflact"):
        bank = json.load(open(ROOT / f"src/agentbench/prompts/data/alfworld_icl_{m}.json"))
        assert set(bank) == {"pick_and_place", "pick_clean_then_place", "pick_heat_then_place",
                             "pick_cool_then_place", "pick_two_obj", "look_at_obj"}


def _controller():
    llm = LLM({"backend": "mock", "seed": 0}, {"name": "unused"})
    env = MockEnv({})
    task = env.reset("0")
    cfg = {"d_max": 3, "l_push": 2, "l_push_root": 1, "l_bt": 1, "llm_call_budget_factor": 2}
    return VBLController(env, llm, {"step_budget": 10, "executor_max_tokens": 64}, cfg, task)


def test_vbl_admissibility_and_stack_ops():
    c = _controller()
    root = c.root
    assert c.admissible(root, "take key 1")
    assert not c.admissible(root, "explore the room")       # vague
    assert not c.admissible(root, "")                        # empty
    c.push(root, "take key 1", "test")
    assert not c.admissible(root, "open box 1")             # root push limit 1
    g = c.top
    assert not c.admissible(g, "take key 1")                # already on stack
    c.push(g, "open box 1", "test")
    assert not c.admissible(c.top, "go to box 1")           # d_max = 3
    assert c.backtrack(c.top, "test") and c.top is g        # back to parent
    c.push(g, "go to box 1", "test")
    assert not c.backtrack(c.top, "test")                   # l_bt = 1 already used on g
    assert c.top.desc == "go to box 1"


def test_parse_json_variants():
    assert _parse_json('noise {"alignment": "aligned", "readiness": "ready"} tail')["readiness"] == "ready"
    assert _parse_json("nothing") is None


def test_config_overrides():
    cfg = load_experiment(ROOT / "configs/experiments/qwen35_9b_all.yaml",
                          ["n_runs=3", "llm.sagemaker.endpoint_name=my-ep", "methods=[vbl]"])
    assert cfg["n_runs"] == 3 and cfg["llm"]["sagemaker"]["endpoint_name"] == "my-ep"
    assert cfg["method_configs"]["vbl"]["k_diag"] == 2
    assert cfg["env_configs"]["appworld_challenge"]["step_budget"] == 60


def test_shards_contiguous():
    ids = [str(i) for i in range(10)]
    sh = _shards(ids, 3)
    assert sum(sh, []) == ids and len(sh) == 3


def test_mock_end_to_end(tmp_path):
    cfg = load_experiment(ROOT / "configs/experiments/smoke_mock.yaml",
                          [f"output_dir={tmp_path}", "n_runs=1"])
    dirs = run_experiment(cfg)
    assert len(dirs) == 4
    for d in dirs:
        s = summarize_case(d)
        assert s["n_episodes"] == 3 and s["n_errors"] == 0 and s["total_tokens"] > 0
        for line in open(d / "episodes.jsonl"):
            e = json.loads(line)
            assert sum(e["round_total_tokens"]) == e["tokens"]["total_tokens"]
    # resume: second invocation finds everything done and does not rerun
    before = sorted(p.stat().st_mtime for p in (dirs[0] / "episodes").glob("*.json"))
    run_experiment(cfg)
    after = sorted(p.stat().st_mtime for p in (dirs[0] / "episodes").glob("*.json"))
    assert before == after


def test_react_yao_prompt_and_parse():
    from agentbench.envs.base import TaskInfo
    from agentbench.methods.react import first_message, parse
    t = TaskInfo("0", "You are in the middle of a room.\nYour task is to: put a mug in sink.", "pick_heat_then_place")
    msg = first_message("alfworld", t)
    assert msg.startswith("Interact with a household to solve a task. Here are two examples.\n")
    assert msg.count("Your task is to:") == 3 and "> think:" in msg and msg.endswith("put a mug in sink.")
    assert "> think:" in first_message("sciworld", TaskInfo("1", "Your task is to boil water."))
    assert "think:" in first_message("appworld", TaskInfo("x", "Task: x"))
    alf = AlfWorldEnv({})
    assert parse(alf, "> think: find a mug first") == ("think", "think: find a mug first", "think: find a mug first")
    assert parse(alf, "> put mug 1 in sink 1")[:2] == ("act", "put mug 1 in/on sink 1")
    assert parse(alf, "")[0] == "invalid"
    aw = AppWorldEnv({})
    assert parse(aw, "```python\nprint(1)\n```")[:2] == ("act", "print(1)")


def test_server_usage_token_source():
    class FakeBackend:
        def __init__(self, usages):
            self.usages = list(usages)

        def generate(self, *a):
            return "Action: look", self.usages.pop(0)

    llm_cfg = {"backend": "mock", "max_retries": 3}
    llm = LLM(llm_cfg, {"source": "server", "name": "unused"})
    assert llm.counter is None
    # first response lacks usage -> retried; second is counted from usage
    llm.backend = FakeBackend([None, {"prompt_tokens": 120, "completion_tokens": 7}])
    import agentbench.llm.client as c
    c.time.sleep, orig = (lambda s: None), c.time.sleep
    try:
        llm.chat([{"role": "user", "content": "hi"}], max_tokens=10, call_type="executor", step=0)
    finally:
        c.time.sleep = orig
    t = llm.ledger.totals()
    assert (t["prompt_tokens"], t["completion_tokens"], t["total_tokens"]) == (120, 7, 127)


def test_success_only_tokens(tmp_path):
    # 2 episodes: solved one used 200 tokens, failed one 300 -> avg over solved = 0.2 kTok, kTok/S = 0.5
    (tmp_path / "episodes").mkdir()
    for i, (ok, tok) in enumerate([(True, 200), (False, 300)]):
        ep = {"method": "react", "env": "alfworld", "run": 0, "task_id": str(i), "success": ok,
              "reward": float(ok), "steps": 1, "calls": [], "rounds": [{"total_tokens": tok}],
              "tokens": {"n_llm_calls": 1, "prompt_tokens": tok, "completion_tokens": 0,
                         "total_tokens": tok, "tokens_by_call_type": {"executor": tok}}}
        json.dump(ep, open(tmp_path / "episodes" / f"{i}.json", "w"))
    s = summarize_case(tmp_path)
    assert s["n_success"] == 1 and s["success_tokens"] == 200
    assert abs(s["avg_ktok_success"] - 0.2) < 1e-9 and abs(s["ktok_per_success"] - 0.5) < 1e-9
