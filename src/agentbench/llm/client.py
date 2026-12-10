"""LLM backends. All return (text, usage_dict_or_None). Token counting happens in LLM.chat()."""
from __future__ import annotations

import json
import logging
import random
import re
import time
from typing import Any

from .tokens import CallRecord, CharCounter, TokenCounter, TokenLedger

log = logging.getLogger("agentbench.llm")


class _Backend:
    def generate(self, messages: list[dict], max_tokens: int, temperature: float,
                 top_p: float | None, seed: int | None) -> tuple[str, dict | None]:
        raise NotImplementedError


def _payload(cfg: dict, messages, max_tokens, temperature, top_p, seed) -> dict:
    body: dict[str, Any] = {"messages": messages, "max_tokens": max_tokens,
                            "temperature": temperature}
    if top_p is not None:
        body["top_p"] = top_p
    if seed is not None:
        body["seed"] = seed
    # Qwen3.5 hybrid-thinking switch (vLLM / LMI honour chat_template_kwargs)
    body["chat_template_kwargs"] = {"enable_thinking": bool(cfg.get("enable_thinking", False))}
    body.update(cfg.get("extra_body") or {})
    return body


_THINK_RE = re.compile(r"<think>.*?</think>\s*", re.S)


def _strip_think(text: str) -> str:
    return _THINK_RE.sub("", text or "").strip()


class SageMakerBackend(_Backend):
    """Calls a SageMaker real-time endpoint that serves an OpenAI-chat-compatible schema
    (DJL-LMI >= 0.29 / vLLM / SGLang containers)."""

    def __init__(self, cfg: dict):
        import boto3
        from botocore.config import Config

        sm = cfg["sagemaker"]
        self.cfg = cfg
        self.endpoint = sm["endpoint_name"]
        self.component = sm.get("inference_component")
        self.style = sm.get("payload_style", "messages")
        self.client = boto3.client(
            "sagemaker-runtime", region_name=sm.get("region"),
            config=Config(read_timeout=sm.get("read_timeout", 300), retries={"max_attempts": 0}),
        )

    def generate(self, messages, max_tokens, temperature, top_p, seed):
        if self.style != "messages":
            raise ValueError(f"unsupported payload_style {self.style!r}; adapt SageMakerBackend")
        body = _payload(self.cfg, messages, max_tokens, temperature, top_p, seed)
        kw = dict(EndpointName=self.endpoint, ContentType="application/json",
                  Accept="application/json", Body=json.dumps(body))
        if self.component:
            kw["InferenceComponentName"] = self.component
        resp = self.client.invoke_endpoint(**kw)
        out = json.loads(resp["Body"].read())
        if isinstance(out, list):
            out = out[0]
        if "choices" in out:
            text = out["choices"][0]["message"]["content"] or ""
        else:  # some TGI-style containers
            text = out.get("generated_text", "")
        return _strip_think(text), out.get("usage")


class OpenAIBackend(_Backend):
    """Any OpenAI-compatible server: local vLLM, OpenRouter, ... Set `api_key_env` to read the
    key from an environment variable instead of writing it into the config."""

    def __init__(self, cfg: dict):
        import os

        from openai import OpenAI

        oc = cfg["openai"]
        self.cfg = cfg
        self.model = oc["model"]
        api_key = oc.get("api_key", "EMPTY")
        if oc.get("api_key_env"):
            api_key = os.environ.get(oc["api_key_env"])
            if not api_key:
                raise RuntimeError(f"environment variable {oc['api_key_env']} is not set")
        self.client = OpenAI(base_url=oc["base_url"], api_key=api_key,
                             timeout=oc.get("timeout", 300), max_retries=0)

    def generate(self, messages, max_tokens, temperature, top_p, seed):
        body = _payload(self.cfg, messages, max_tokens, temperature, top_p, seed)
        body.pop("messages")
        extra = {"chat_template_kwargs": body.pop("chat_template_kwargs")}
        for k in list(body):
            if k not in ("max_tokens", "temperature", "top_p", "seed"):
                extra[k] = body.pop(k)
        r = self.client.chat.completions.create(model=self.model, messages=messages,
                                                extra_body=extra, **body)
        usage = r.usage.model_dump() if r.usage else None
        return _strip_think(r.choices[0].message.content or ""), usage


class MockBackend(_Backend):
    """Deterministic scripted backend for offline smoke tests (pairs with envs/mock_env.py)."""

    def __init__(self, cfg: dict):
        self.rng = random.Random(cfg.get("seed") or 0)

    def generate(self, messages, max_tokens, temperature, top_p, seed):
        sys_text = messages[0]["content"]
        last = messages[-1]["content"]
        if '"alignment"' in sys_text or '"alignment"' in last:  # VBL Verify
            blocked = "locked" in last and self.rng.random() < 0.7
            return json.dumps({"alignment": "aligned", "readiness": "blocked" if blocked else "ready",
                               "prerequisite": "take key 1" if blocked else "",
                               "evidence": "mock"}), None
        if '"MISSING_PRECOND"' in sys_text or '"MISSING_PRECOND"' in last:  # VBL Diagnose
            return json.dumps({"type": "MISSING_PRECOND", "precondition": "take key 1",
                               "reason": "mock"}), None
        if "Summarize" in sys_text:
            return "Completed the subgoal in the mock room.", None
        fmt = "Reflection" if "Reflection: your reflection" in messages[0]["content"] else (
            "Thought" if "Thought: your thoughts" in messages[0]["content"] else None)
        action = self.rng.choice(["take key 1", "open box 1", "take coin 1 from box 1",
                                  "go to box 1", "look"])
        prefix = f"{fmt}: I should make progress on the task.\n" if fmt else ""
        return f"{prefix}Action: {action}", None


def make_backend(cfg: dict) -> _Backend:
    b = cfg.get("backend", "sagemaker")
    if b == "sagemaker":
        return SageMakerBackend(cfg)
    if b == "openai":
        return OpenAIBackend(cfg)
    if b == "mock":
        return MockBackend(cfg)
    raise ValueError(f"unknown llm backend {b!r}")


class LLM:
    """One per episode-worker. Wraps a backend, retries, and records tokens into a ledger."""

    def __init__(self, llm_cfg: dict, tok_cfg: dict):
        self.cfg = llm_cfg
        self.backend = make_backend(llm_cfg)
        # tokenizer.source: local (default) = count with the HF tokenizer below;
        # server = use the provider's reported usage (its own tokenizer, what gets billed).
        self.token_source = tok_cfg.get("source", "local")
        if self.token_source not in ("local", "server"):
            raise ValueError(f"unknown tokenizer.source {self.token_source!r}")
        if self.token_source == "server":
            self.counter = None
        elif llm_cfg.get("backend") == "mock" and tok_cfg.get("mock_char_counter", True):
            self.counter = CharCounter()
        else:
            self.counter = TokenCounter(tok_cfg["name"], tok_cfg.get("enable_thinking", False))
        self.ledger = TokenLedger()

    def new_episode(self) -> TokenLedger:
        self.ledger = TokenLedger()
        return self.ledger

    def chat(self, messages: list[dict], *, max_tokens: int, call_type: str, step: int) -> str:
        temp = self.cfg.get("temperature", 0.0)
        top_p = self.cfg.get("top_p")
        seed = self.cfg.get("seed")
        last_err = None
        for attempt in range(self.cfg.get("max_retries", 6)):
            try:
                t0 = time.time()
                text, usage = self.backend.generate(messages, max_tokens, temp, top_p, seed)
                dt = time.time() - t0
                if self.token_source == "server" and not (
                        usage and usage.get("prompt_tokens") is not None
                        and usage.get("completion_tokens") is not None):
                    raise RuntimeError(f"response has no usage (tokenizer.source=server): {usage!r}")
                break
            except Exception as e:  # throttling / transient endpoint errors
                last_err = e
                log.warning("LLM call failed (attempt %d), retrying: %r", attempt + 1, e)
                time.sleep(min(60, 2 ** attempt + random.random()))
        else:
            raise RuntimeError(f"LLM call failed after retries: {last_err!r}")
        if self.counter is None:
            prompt_tokens, completion_tokens = usage["prompt_tokens"], usage["completion_tokens"]
        else:
            prompt_tokens = self.counter.count_prompt(messages)
            completion_tokens = self.counter.count_text(text)
        rec = CallRecord(
            step=step, call_type=call_type,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            latency_s=round(dt, 3),
            server_prompt_tokens=(usage or {}).get("prompt_tokens"),
            server_completion_tokens=(usage or {}).get("completion_tokens"),
        )
        self.ledger.add(rec)
        return text
