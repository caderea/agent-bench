"""Token accounting with the Qwen3.5 tokenizer.

Every LLM call (executor / verify / diagnose / summarize) is recorded as one CallRecord.
prompt_tokens     = len(apply_chat_template(messages, add_generation_prompt=True))
completion_tokens = len(encode(completion_text))
so the numbers reflect exactly what the model consumed / produced under the Qwen chat template.
"""
from __future__ import annotations

import threading
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class CallRecord:
    step: int                 # executor round index (0-based) this call belongs to
    call_type: str            # executor | verify | diagnose | summarize
    prompt_tokens: int
    completion_tokens: int
    latency_s: float = 0.0
    server_prompt_tokens: int | None = None      # usage reported by the endpoint (cross-check)
    server_completion_tokens: int | None = None

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def to_dict(self) -> dict:
        d = asdict(self)
        d["total_tokens"] = self.total_tokens
        return d


class TokenCounter:
    """Thin wrapper around the HF tokenizer. Thread-safe lazy load."""

    _lock = threading.Lock()

    def __init__(self, name: str, enable_thinking: bool = False):
        self.name = name
        self.enable_thinking = enable_thinking
        self._tok = None

    @property
    def tok(self):
        if self._tok is None:
            with self._lock:
                if self._tok is None:
                    from transformers import AutoTokenizer
                    self._tok = AutoTokenizer.from_pretrained(self.name, trust_remote_code=True)
        return self._tok

    def count_prompt(self, messages: list[dict]) -> int:
        ids = self.tok.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True,
            enable_thinking=self.enable_thinking,
        )
        if isinstance(ids, dict) or hasattr(ids, "input_ids"):  # BatchEncoding in newer versions
            ids = ids["input_ids"]
        return len(ids)

    def count_text(self, text: str) -> int:
        return len(self.tok.encode(text, add_special_tokens=False))


class CharCounter:
    """Fallback for the offline mock backend (no tokenizer download). ~4 chars/token."""

    def __init__(self, *_, **__):
        pass

    def count_prompt(self, messages: list[dict]) -> int:
        return sum(len(m["content"]) for m in messages) // 4 + 4 * len(messages)

    def count_text(self, text: str) -> int:
        return max(1, len(text) // 4)


@dataclass
class TokenLedger:
    """Collects CallRecords for one episode and aggregates them per round and in total."""

    calls: list[CallRecord] = field(default_factory=list)

    def add(self, rec: CallRecord) -> None:
        self.calls.append(rec)

    @property
    def n_calls(self) -> int:
        return len(self.calls)

    def per_round(self) -> list[dict[str, Any]]:
        rounds: dict[int, dict[str, Any]] = {}
        for c in self.calls:
            r = rounds.setdefault(c.step, {"step": c.step, "n_calls": 0, "prompt_tokens": 0,
                                           "completion_tokens": 0, "total_tokens": 0,
                                           "by_type": {}})
            r["n_calls"] += 1
            r["prompt_tokens"] += c.prompt_tokens
            r["completion_tokens"] += c.completion_tokens
            r["total_tokens"] += c.total_tokens
            r["by_type"][c.call_type] = r["by_type"].get(c.call_type, 0) + c.total_tokens
        return [rounds[k] for k in sorted(rounds)]

    def totals(self) -> dict[str, Any]:
        by_type: dict[str, int] = {}
        for c in self.calls:
            by_type[c.call_type] = by_type.get(c.call_type, 0) + c.total_tokens
        p = sum(c.prompt_tokens for c in self.calls)
        q = sum(c.completion_tokens for c in self.calls)
        return {"n_llm_calls": self.n_calls, "prompt_tokens": p, "completion_tokens": q,
                "total_tokens": p + q, "tokens_by_call_type": by_type}
