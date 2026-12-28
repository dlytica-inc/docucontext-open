"""A chat run that keeps searching still ends in an answer."""

import json
from typing import Any

import pytest

from services import agent_budget as ab


def _run(rounds: int, size: int = 100, text: str = "x") -> dict:
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": "Answer from the documents."},
        {"role": "user", "content": "What must the board do?"},
    ]
    for i in range(rounds):
        call = {
            "id": f"c{i}",
            "type": "function",
            "function": {"name": "search", "arguments": "{}"},
        }
        messages.append({"role": "assistant", "content": "", "tool_calls": [call]})
        messages.append(
            {"role": "tool", "tool_call_id": f"c{i}", "content": f"[{i}]" + text * size}
        )
    return {
        "model": "m",
        "messages": messages,
        "tools": [{"type": "function"}],
        "tool_choice": "auto",
    }


def test_a_short_run_is_left_alone():
    body = _run(2)
    assert ab.bound_agent_run(body) is body


def test_after_enough_searches_the_model_must_answer():
    out = ab.bound_agent_run(_run(ab.MAX_ROUNDS))
    assert out["tool_choice"] == "none"
    assert out["messages"][-1]["role"] == "tool"
    assert out["messages"][-1]["content"].endswith(ab.ANSWER_NOW)


def test_searches_of_earlier_questions_do_not_count():
    body = _run(ab.MAX_ROUNDS)
    body["messages"] += [
        {"role": "assistant", "content": "It must."},
        {"role": "user", "content": "And who else?"},
    ]
    assert ab.bound_agent_run(body) is body


def test_a_run_too_long_for_the_model_is_shortened_and_answered():
    body = _run(4, size=4 * ab.MAX_TOKENS)
    before = json.dumps(body)
    out = ab.bound_agent_run(body)
    assert ab.estimated_tokens(out["messages"]) <= ab.MAX_TOKENS
    assert out["tool_choice"] == "none"
    assert json.dumps(body) == before  # the caller's request is not changed
    # Every call still has its result: providers refuse a conversation where one is missing.
    assert [m.get("tool_call_id") for m in out["messages"]] == [
        m.get("tool_call_id") for m in body["messages"]
    ]
    assert out["messages"][:2] == body["messages"][:2]


def test_each_search_keeps_a_share():
    out = ab.bound_agent_run(_run(4, size=4 * ab.MAX_TOKENS))
    results = [m["content"] for m in out["messages"] if m["role"] == "tool"]
    assert all(r.startswith(f"[{i}]") and len(r) > 1000 for i, r in enumerate(results))


def test_scripts_that_take_more_tokens_count_as_more():
    assert ab.estimated_tokens([{"role": "user", "content": "नेपाल" * 100}]) > ab.estimated_tokens(
        [{"role": "user", "content": "Nepal" * 100}]
    )


def test_a_long_result_with_content_parts_is_shortened_too():
    body = _run(1)
    body["messages"][-1]["content"] = [{"type": "text", "text": "y" * 5 * ab.MAX_TOKENS}]
    assert ab.estimated_tokens(ab.bound_agent_run(body)["messages"]) <= ab.MAX_TOKENS


@pytest.mark.parametrize("body", [{}, {"messages": None}, {"messages": ["x"]}, {"messages": []}])
def test_anything_odd_passes_through(body):
    assert ab.bound_agent_run(body) is body
