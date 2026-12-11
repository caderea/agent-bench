# agent-bench: Qwen3.5-9B × {NoThinking, ReflAct, VBL}

Reproduces the Qwen3.5-9B baseline rows in VBL (Liu et al., 2026, arXiv 2610.41564) Table 2/3.
Datasets: ALFWorld valid_unseen (134), ScienceWorld test (211), AppWorld test_normal (168) / test_challenge (417).
`react` follows the original ReAct design (Yao et al., 2023, arXiv 2210.03629; `methods/react.py`): `think: ...` is an action answered with `OK.`, the original two ALFWorld examples per task type, one line per call (stop at newline). VBL's executor keeps the dense `Thought:/Action:` ReAct prompt from ReflAct/VBL, so the paper's ReAct column in report.md is not directly comparable.

## Quick start

```bash
conda create -n agentbench python=3.11 -y && conda activate agentbench
bash scripts/setup_envs.sh                       # install alfworld / scienceworld / appworld + data
export ALFWORLD_DATA=$PWD/third_party/data/alfworld
export SCIWORLD_DATA=$PWD/third_party/data/sciworld

# 1) Offline smoke test (no SageMaker or environments needed)
python scripts/run.py --config configs/experiments/smoke_mock.yaml

# 2) Small check against the real endpoint (first 3 tasks of each env)
python scripts/run.py --config configs/experiments/qwen35_9b_all.yaml \
    --set llm.sagemaker.endpoint_name=<your-endpoint> --set llm.sagemaker.region=<region> --task_limit 3

# 3) Full run; to repeat each case several times, change n_runs / seeds
python scripts/run.py --config configs/experiments/qwen35_9b_all.yaml --set n_runs=3 --set "seeds=[0,1,2]"

# Re-aggregate the report
python scripts/report.py results/qwen35_9b
```

**Progress log**: the terminal and `results/<exp>/run.log` print one line per task, with the cumulative success rate (crashed tasks excluded), cumulative tokens, and estimated time remaining. A crash prints its traceback, and LLM-call retries print a WARNING:
```
2026-12-09 15:16:04 INFO    [react|alfworld|run0] 37/134 task=36 success steps=14 tokens=42,615 | SR=78.4% (29/37) errors=0 total_tokens=1,623,400 ETA 01:12:30
```

Interrupted runs can be restarted with the same command: finished episodes are skipped, and failed ones (`errors/`) are rerun.
Any config key can be overridden with `--set a.b=value` (YAML syntax), e.g. `--set "methods=[vbl]" --set "envs=[alfworld]"`.

## Configuration

| File | Contents |
|---|---|
| `configs/base.yaml` | SageMaker endpoint, decoding (temperature 0), tokenizer, `n_runs`, `seeds`, `temperature_override`, `max_workers`, `task_limit` |
| `configs/envs/*.yaml` | Step budget B (ALF 50 / SciW 50 / AW-N 40 / AW-C 60), executor max_tokens, AppWorld 20k-character history limit, SciW success threshold 0.7 |
| `configs/methods/vbl.yaml` | VBL Table C.1: D_max=6, N_max=8, L_push=4 (root 1), L_bt=3, K=2, LLM-call budget 2B, Verify 200 / Diagnose 300 tokens; `enable_verify` / `enable_diagnose` for the ablations |

**Multiple runs**: the paper uses greedy decoding (temperature 0), so repeated runs mostly differ only by server-side nondeterminism.
To measure variance, set `temperature_override: 0.7` plus several `seeds` (the seed is passed through to the endpoint).

**SageMaker**: requires a container that accepts the OpenAI chat schema (DJL-LMI ≥0.29 / vLLM / SGLang); the request body is
`{"messages", "max_tokens", "temperature", "seed", "chat_template_kwargs": {"enable_thinking": false}}`.
For other formats, change only `SageMakerBackend.generate` in `src/agentbench/llm/client.py`.
For endpoints using inference components, set `llm.sagemaker.inference_component`.

**OpenRouter** (no SageMaker needed): `pip install -e '.[openai]'`, `export OPENROUTER_API_KEY=sk-or-...`, then use
`configs/experiments/qwen35_9b_openrouter.yaml` (model `qwen/qwen3.5-9b`, thinking off, bf16 providers only).

## Token accounting

Every LLM call (executor / verify / diagnose / summarize) is counted with the **Qwen3.5 tokenizer**:
`prompt_tokens = len(apply_chat_template(messages, add_generation_prompt=True, enable_thinking=False))`,
`completion_tokens = len(encode(output))`. If the endpoint also returns `usage`, it's stored as `server_*_tokens` for cross-checking.

Output in `results/<exp>/<method>/<env>/run_<i>/`:
- `calls.jsonl` — one line per LLM call (step, call_type, prompt/completion/total tokens)
- `episodes/<task_id>.json` — full episode record: `rounds` (per-round token totals, broken down by call type), `tokens` (episode total), action trajectory, VBL stack events
- `episodes.jsonl` / `summary.json` — SR, AR, avg kTok, kTok/S, total tokens, totals by call type
- `results/<exp>/report.md` — side-by-side table against the paper's numbers (mean ± std across runs) plus the grand token total

## Reproduction notes (where the papers say little)

- **Prompts**: ALFWorld/ScienceWorld instructions copied verbatim from ReflAct App. K; ICL is one-shot per task type (MPO bank, as in VBL App. F.3).
  ReflAct reflections for pick_and_place / pick_clean come verbatim from ReflAct Figs. 16/18; **the other 4 task types aren't published,
  so their reflections were written in the same style** (`scripts/build_icl.py`, marked RECONSTRUCTED).
- **AppWorld**: turn formats and the Venmo one-shot come from VBL App. F.2; the shared protocol text was reconstructed from the paper's description.
- **VBL**: Verify/Diagnose JSON schemas taken from App. D; the Summarize prompt, the ALF/SciW side-channel wording, and the
  "failure / material state change" checks were reconstructed (see the docstring at the top of `methods/vbl.py`).
- **ScienceWorld success**: per ReflAct App. D, progress ≥ 0.7 counts as success (the official done flag has a bug); AR is reported too.
- Qwen3.5 thinking mode is off by default (`enable_thinking: false`); the paper doesn't say.
