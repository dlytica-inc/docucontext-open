"""Bring a chat run that keeps searching to an answer.

The agent decides itself when it has searched enough. On a broad question it can go on until
the conversation no longer fits the model, and the person gets an error for all that work.
After a number of searches, or when the conversation nears the limit, the model is asked to
answer from what it has.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import Any

from utils.logging_config import get_logger

logger = get_logger(__name__)


def _setting(name: str, default: int) -> int:
    try:
        return max(1, int(os.getenv(name) or default))
    except ValueError:
        return default


MAX_ROUNDS = _setting("OPENRAG_AGENT_MAX_SEARCHES", 6)
# An estimate, so well below the 128k of common models.
MAX_TOKENS = _setting("OPENRAG_AGENT_MAX_CONTEXT_TOKENS", 90_000)
ANSWER_NOW = (
    "\n\n[No further searches are possible. Answer now from the results above, "
    "and say what they do not cover.]"
)


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(str(p.get("text") or "") for p in content if isinstance(p, dict))
    return ""


def _tokens(text: str) -> int:
    # About three characters a token in English and JSON; close to one each in other scripts.
    other = sum(1 for c in text if ord(c) > 0x2FF)
    return (len(text) - other) // 3 + other


def estimated_tokens(messages: list[Any]) -> int:
    total = 0
    for m in messages:
        if isinstance(m, dict):
            calls = m.get("tool_calls")
            total += _tokens(_text(m.get("content"))) + (_tokens(str(calls)) if calls else 0)
    return total


def _shorten(text: str, tokens: int) -> str:
    size = _tokens(text)
    if size <= tokens:
        return text
    keep = text[: len(text) * tokens // size]
    while _tokens(keep) > tokens:  # a passage dense in another script comes first
        keep = keep[: len(keep) * 9 // 10]
    return keep


def bound_agent_run(body: Mapping[str, Any]) -> Mapping[str, Any]:
    """The request to send: the same one, or a copy that asks for the answer."""
    messages = body.get("messages")
    if not isinstance(messages, list) or not all(isinstance(m, dict) for m in messages):
        return body
    asked = max((i for i, m in enumerate(messages) if m.get("role") == "user"), default=-1)
    rounds = sum(1 for m in messages[asked + 1 :] if m.get("tool_calls"))
    size = estimated_tokens(messages)
    if not messages or messages[-1].get("role") != "tool":
        return body
    if rounds < MAX_ROUNDS and size <= MAX_TOKENS:
        return body

    results = [i for i, m in enumerate(messages) if m.get("role") == "tool"]
    out = [dict(m) for m in messages]
    if size > MAX_TOKENS:
        # Share what is left evenly; a result shorter than its share leaves the rest to others.
        fixed = estimated_tokens([m for m in messages if m.get("role") != "tool"])
        left = max(0, MAX_TOKENS - fixed - _tokens(ANSWER_NOW) - 1)
        by_size = sorted(results, key=lambda i: _tokens(_text(messages[i].get("content"))))
        for n, i in enumerate(by_size):
            text = _shorten(_text(messages[i].get("content")), left // (len(by_size) - n))
            out[i]["content"] = text
            left -= _tokens(text)
    out[-1]["content"] = _text(out[-1].get("content")) + ANSWER_NOW
    logger.info("Asked the agent to answer", searches=rounds, estimated_tokens=size)
    return {**body, "messages": out, "tool_choice": "none"}
