import json
from types import SimpleNamespace

from agent.loop import run_turn


def _reply(*, content=None, tool_calls=None):
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=content, tool_calls=tool_calls)
            )
        ]
    )


def _tool_call(name, arguments, call_id="call-1"):
    return SimpleNamespace(
        id=call_id,
        function=SimpleNamespace(name=name, arguments=arguments),
    )


class FakeClient:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []
        self.chat = SimpleNamespace(completions=self.completions)

    def completions(self, **kwargs):
        self.calls.append(kwargs)
        return self.replies.pop(0)


def test_dispatches_get_account_and_returns_final_text():
    client = FakeClient(
        [
            _reply(
                tool_calls=[
                    _tool_call("get_account", json.dumps({"loan_id": "LN-24018"}))
                ]
            ),
            _reply(content="Your EMI is 11400."),
        ]
    )
    messages = [{"role": "user", "content": "Loan id LN-24018. What is my EMI?"}]

    assert run_turn(messages, client=client) == "Your EMI is 11400."

    tool_messages = [message for message in messages if message["role"] == "tool"]
    assert len(tool_messages) == 1
    payload = json.loads(tool_messages[0]["content"])
    assert payload["loan_id"] == "LN-24018"
    assert payload["emi_amount"] == 11400


def test_stops_at_step_limit():
    client = FakeClient(
        [
            _reply(
                tool_calls=[
                    _tool_call(
                        "get_account",
                        json.dumps({"loan_id": "LN-24018"}),
                        call_id=f"call-{step}",
                    )
                ]
            )
            for step in range(5)
        ]
    )

    assert (
        run_turn([{"role": "user", "content": "What is my EMI?"}], client=client)
        == "Sorry, let me connect you to an agent."
    )
    assert len(client.calls) == 5
