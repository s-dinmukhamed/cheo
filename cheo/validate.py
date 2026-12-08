"""Validate an AFT training corpus against the challenge format and budget.

Format (challenge rules): JSONL, one object per line with exactly ``row_id`` and
``messages``; messages are user/assistant turns only and end on an assistant
turn; an assistant turn may start with a ``<think>...</think>`` block.

Budget: at most ``MAX_ROWS`` rows and ``MAX_TRAIN_TOKENS`` tokens x epochs. The
platform counts after its own filter with its own tokenizer, so this module is
conservative: it checks the corpus before the filter, and without a tokenizer
file it uses an estimate that rounds up.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Callable, Iterable

MAX_ROWS = 20_000
MAX_TRAIN_TOKENS = 1_000_000
ROLES = ("user", "assistant")
MESSAGE_OVERHEAD = 4  # chat-template tokens per message, rough upper bound
NEAR_LIMIT = 0.9

THINK = re.compile(r"\A\s*<think>(.*?)</think>", re.S)
EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
PHONE = re.compile(r"(?<!\d)\+?\d[\d ()-]{9,}\d(?!\d)")
IIN = re.compile(r"(?<!\d)\d{12}(?!\d)")  # Kazakhstan individual ID number shape


def estimate_tokens(text: str) -> int:
    """Upper-leaning estimate: ~4 ASCII chars or ~2.5 other chars per token."""
    ascii_chars = sum(1 for ch in text if ord(ch) < 128)
    other = len(text) - ascii_chars
    return math.ceil(ascii_chars / 4 + other / 2.5)


def tokenizer_counter(path: Path) -> Callable[[str], int]:
    """Exact counts from a local tokenizer.json; needs the optional `tokenizers` package."""
    try:
        from tokenizers import Tokenizer
    except ImportError as error:
        raise RuntimeError("--tokenizer needs `pip install tokenizers`") from error
    tok = Tokenizer.from_file(str(path))
    return lambda text: len(tok.encode(text, add_special_tokens=False).ids)


@dataclass
class Finding:
    level: str  # "error" or "warning"
    code: str
    message: str
    line: int | None = None
    row_id: str | None = None

    def as_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if v is not None}


@dataclass
class Report:
    epochs: int
    findings: list[Finding] = field(default_factory=list)
    rows: int = 0
    messages: int = 0
    tokens: int = 0
    assistant_tokens: int = 0
    max_row_tokens: int = 0
    think_rows: int = 0
    tokenizer: str = "estimate"

    @property
    def errors(self) -> list[Finding]:
        return [f for f in self.findings if f.level == "error"]

    @property
    def ok(self) -> bool:
        return not self.errors

    def as_dict(self) -> dict:
        budget = self.tokens * self.epochs
        return {
            "ok": self.ok,
            "tokenizer": self.tokenizer,
            "rows": self.rows,
            "row_limit": MAX_ROWS,
            "messages": self.messages,
            "tokens": self.tokens,
            "assistant_tokens": self.assistant_tokens,
            "max_row_tokens": self.max_row_tokens,
            "think_rows": self.think_rows,
            "epochs": self.epochs,
            "train_tokens": budget,
            "train_token_limit": MAX_TRAIN_TOKENS,
            "budget_used": round(budget / MAX_TRAIN_TOKENS, 4),
            "max_epochs_that_fit": MAX_TRAIN_TOKENS // self.tokens if self.tokens else None,
            "errors": len(self.errors),
            "warnings": len(self.findings) - len(self.errors),
            "findings": [f.as_dict() for f in self.findings],
        }


def _check_messages(messages, add) -> None:
    if not isinstance(messages, list) or not messages:
        add("error", "messages_type", "`messages` must be a non-empty list")
        return
    for i, msg in enumerate(messages):
        if not isinstance(msg, dict):
            add("error", "message_type", f"message {i} is not an object")
            continue
        extra = set(msg) - {"role", "content"}
        if extra:
            add("error", "message_keys", f"message {i} has extra keys {sorted(extra)}")
        role, content = msg.get("role"), msg.get("content")
        if role not in ROLES:
            add("error", "role", f"message {i} role {role!r}; only user/assistant allowed")
        if not isinstance(content, str) or not content.strip():
            add("error", "content", f"message {i} content must be a non-empty string")
            continue
        if "<think>" in content or "</think>" in content:
            if role != "assistant":
                add("error", "think_role", f"message {i}: <think> only belongs in assistant turns")
            elif THINK.match(content) is None or content.count("<think>") != 1:
                add("warning", "think_shape", f"message {i}: expected one leading <think>...</think> block")
            elif not content[THINK.match(content).end():].strip():
                add("warning", "think_empty_answer", f"message {i}: nothing after </think>")
    roles = [m.get("role") for m in messages if isinstance(m, dict)]
    if roles and roles[-1] != "assistant":
        add("error", "last_role", "conversation must end on an assistant turn")
    if roles and roles[0] != "user":
        add("warning", "first_role", "conversation does not start with a user turn")
    if any(a == b for a, b in zip(roles, roles[1:])):
        add("warning", "alternation", "two consecutive turns share a role")


def _pii(text: str) -> list[str]:
    hits = []
    for name, pattern in (("email", EMAIL), ("phone", PHONE), ("iin", IIN)):
        if pattern.search(text):
            hits.append(name)
    return hits


def validate_lines(lines: Iterable[str], epochs: int = 1,
                   count: Callable[[str], int] = estimate_tokens,
                   tokenizer: str = "estimate") -> Report:
    if epochs < 1:
        raise ValueError("epochs must be >= 1")
    report = Report(epochs=epochs, tokenizer=tokenizer)
    seen_ids: dict[str, int] = {}
    seen_bodies: dict[str, int] = {}

    for line_no, raw in enumerate(lines, start=1):
        if not raw.strip():
            continue
        row_id: str | None = None

        def add(level, code, message, _line=line_no):
            report.findings.append(Finding(level, code, message, _line, row_id))

        try:
            row = json.loads(raw)
        except json.JSONDecodeError as error:
            add("error", "json", f"invalid JSON: {error.msg}")
            continue
        if not isinstance(row, dict):
            add("error", "row_type", "row is not a JSON object")
            continue
        report.rows += 1
        if "row_id" not in row:
            add("error", "row_id_missing", "missing `row_id`")
        else:
            row_id = str(row["row_id"])
            if not row_id.strip():
                add("error", "row_id_empty", "`row_id` is empty")
            elif row_id in seen_ids:
                add("error", "row_id_duplicate", f"`row_id` repeats line {seen_ids[row_id]}")
            else:
                seen_ids[row_id] = line_no
        extra = set(row) - {"row_id", "messages"}
        if extra:
            add("error", "row_keys", f"extra top-level keys {sorted(extra)}")

        messages = row.get("messages")
        _check_messages(messages, add)
        if not isinstance(messages, list):
            continue
        texts = [m["content"] for m in messages
                 if isinstance(m, dict) and isinstance(m.get("content"), str)]
        report.messages += len(texts)
        row_tokens = 0
        for msg in messages:
            if not isinstance(msg, dict) or not isinstance(msg.get("content"), str):
                continue
            n = count(msg["content"]) + MESSAGE_OVERHEAD
            row_tokens += n
            if msg.get("role") == "assistant":
                report.assistant_tokens += n
                if THINK.match(msg["content"]):
                    report.think_rows += 1
        report.tokens += row_tokens
        report.max_row_tokens = max(report.max_row_tokens, row_tokens)

        body = hashlib.sha256(json.dumps(messages, sort_keys=True, ensure_ascii=False)
                              .encode()).hexdigest()
        if body in seen_bodies:
            add("warning", "duplicate_conversation", f"same messages as line {seen_bodies[body]}")
        else:
            seen_bodies[body] = line_no
        hits = _pii("\n".join(texts))
        if hits:
            add("warning", "pii_shape", f"looks like {', '.join(hits)}; rules forbid real people's PII")

    if report.rows == 0:
        report.findings.append(Finding("error", "empty", "corpus has no rows"))
    if report.rows > MAX_ROWS:
        report.findings.append(Finding("error", "row_limit", f"{report.rows} rows > {MAX_ROWS}"))
    budget = report.tokens * epochs
    if budget > MAX_TRAIN_TOKENS:
        report.findings.append(Finding(
            "error", "token_limit",
            f"{report.tokens} tokens x {epochs} epochs = {budget} > {MAX_TRAIN_TOKENS}"))
    elif budget > NEAR_LIMIT * MAX_TRAIN_TOKENS and tokenizer == "estimate":
        report.findings.append(Finding(
            "warning", "token_near_limit",
            f"{budget} is within {int((1 - NEAR_LIMIT) * 100)}% of the limit and only estimated"))
    return report


def validate_file(path: Path, epochs: int = 1, tokenizer: Path | None = None) -> Report:
    count, name = estimate_tokens, "estimate"
    if tokenizer is not None:
        count, name = tokenizer_counter(tokenizer), tokenizer.name
    with path.open(encoding="utf-8") as handle:
        return validate_lines(handle, epochs=epochs, count=count, tokenizer=name)
