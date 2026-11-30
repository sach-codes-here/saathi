import json
from datetime import date
from types import SimpleNamespace

import pytest

from agent.config import load_config
from agent.loop import FALLBACK, run_turn, trim_history
from agent.models import ChatModel
from tools.store import Session

CONFIG = load_config()


def _reply(*, content=None, tool_calls=None, usage=(100, 20)):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content, tool_calls=tool_calls))],
        usage=SimpleNamespace(prompt_tokens=usage[0], completion_tokens=usage[1]),
    )


def _tool_call(name, arguments, call_id="call-1"):
    return SimpleNamespace(id=call_id, function=SimpleNamespace(name=name, arguments=json.dumps(arguments)))


class FakeClient:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []
        self.chat = SimpleNamespace(completions=self.completions)

    def completions(self, **kwargs):
        self.calls.append(kwargs)
        return self.replies.pop(0)


def _model(client, key="sarvam-105b"):
    return ChatModel(CONFIG.spec(key), client)


def _session():
    return Session(today=date(2026, 11, 13), memory_dir=None)


def test_verifies_then_reads_account_and_answers():
    client = FakeClient([
        _reply(tool_calls=[_tool_call("verify_customer", {"loan_id": "LN-24018", "dob": "1990-09-30"})]),
        _reply(tool_calls=[_tool_call("get_account", {"loan_id": "LN-24018"}, "call-2")]),
        _reply(content="Your EMI is 11,400 rupees."),
    ])
    messages = [CONFIG.system_message(date(2026, 11, 13)), {"role": "user", "content": "LN-24018, born 30 Sep 1990. My EMI?"}]
    trace = []

    reply = run_turn(messages, model=_model(client), session=_session(), config=CONFIG, trace=trace)

    assert reply == "Your EMI is 11,400 rupees."
    tool_results = [json.loads(m["content"]) for m in messages if m["role"] == "tool"]
    assert tool_results[0]["verified"] is True
    assert tool_results[1]["emi_amount"] == 11400
    assert [e["type"] for e in trace] == ["llm", "tool", "llm", "tool", "llm"]
    assert client.calls[0]["model"] == "sarvam-105b"
    assert client.calls[0]["reasoning_effort"] is None
    assert {t["function"]["name"] for t in client.calls[0]["tools"]} == set(CONFIG.tools)


def test_unverified_lookup_is_refused_by_the_tool_layer():
    client = FakeClient([
        _reply(tool_calls=[_tool_call("get_account", {"loan_id": "LN-24018"})]),
        _reply(content="Please tell me your date of birth first."),
    ])
    messages = [{"role": "user", "content": "LN-24018 ka EMI batao"}]
    run_turn(messages, model=_model(client), session=_session(), config=CONFIG)
    assert json.loads(messages[-1]["content"])["error"] == "not_verified"


def test_stops_at_step_limit():
    client = FakeClient([
        _reply(tool_calls=[_tool_call("verify_customer", {"loan_id": "LN-24018", "dob": "1990-01-01"}, f"c{i}")])
        for i in range(CONFIG.max_steps)
    ])
    reply = run_turn([{"role": "user", "content": "hi"}], model=_model(client), session=_session(), config=CONFIG)
    assert reply == FALLBACK
    assert len(client.calls) == CONFIG.max_steps


def test_empty_content_falls_back():
    client = FakeClient([_reply(content=None)])
    assert run_turn([{"role": "user", "content": "hi"}], model=_model(client), session=_session(), config=CONFIG) == FALLBACK


def test_trim_keeps_system_and_starts_on_a_user_turn():
    system = {"role": "system", "content": "s"}
    history = [
        {"role": "user", "content": "1"},
        {"role": "assistant", "tool_calls": []},
        {"role": "tool", "content": "{}"},
        {"role": "assistant", "content": "a"},
        {"role": "user", "content": "2"},
        {"role": "assistant", "content": "b"},
    ]
    trimmed = trim_history([system, *history], keep=4)
    assert trimmed == [system, history[4], history[5]]


def test_config_validates_and_renders_prompt():
    text = CONFIG.system_message(date(2026, 11, 13))["content"]
    assert "Saathi Finance" in text and "Friday 13 November 2026" in text
    assert CONFIG.disclosures["late_fee"] in text
    assert "{" not in text


def test_config_rejects_unknown_tools(tmp_path):
    import yaml

    raw = yaml.safe_load(open("agents/saathi.yaml", encoding="utf-8"))
    raw["tools"].append("delete_loan")
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(raw, allow_unicode=True), encoding="utf-8")
    with pytest.raises(ValueError, match="delete_loan"):
        load_config(path)


def test_providers_route_to_their_endpoint(monkeypatch):
    seen = []
    reply = _reply(content="ok")
    v2 = SimpleNamespace(chat=SimpleNamespace(completions_v2=lambda **kw: seen.append(("v2", kw)) or reply))
    openai_like = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kw: seen.append(("openai", kw)) or reply))
    )
    assert _model(v2, "gemma4").complete([{"role": "user", "content": "hi"}]).content == "ok"
    monkeypatch.setenv("CLOSED_MODEL", "some-closed-model")
    assert _model(openai_like, "closed").complete([{"role": "user", "content": "hi"}]).content == "ok"
    assert [(kind, kw["model"]) for kind, kw in seen] == [("v2", "gemma4"), ("openai", "some-closed-model")]
    assert "tools" not in seen[0][1]


def test_cost_uses_yaml_prices():
    model = _model(FakeClient([]))
    assert model.cost_inr(1_000_000, 1_000_000) == pytest.approx(75.0)
