"""One caller turn: ask Sarvam, run the tool it names, repeat until it answers."""

import json

from tools.accounts import get_account, get_emi_schedule

MODEL = "sarvam-105b"

TOOLS = {"get_account": get_account, "get_emi_schedule": get_emi_schedule}

_LOAN_ID_SCHEMA = {
    "type": "object",
    "properties": {
        "loan_id": {
            "type": "string",
            "description": "Customer loan id, for example LN-24001",
        }
    },
    "required": ["loan_id"],
}

tool_specs = [
    {
        "type": "function",
        "function": {
            "name": name,
            "description": fn.__doc__,
            "parameters": _LOAN_ID_SCHEMA,
        },
    }
    for name, fn in TOOLS.items()
]


class ToolCall:
    """One tool request from the model."""

    def __init__(self, call_id, name, arguments, arguments_json):
        self.id = call_id
        self.name = name
        self.arguments = arguments
        self.arguments_json = arguments_json


class ModelReply:
    """What the model said: an answer, tool requests, or both."""

    def __init__(self, content, tool_calls):
        self.content = content
        self.tool_calls = tool_calls


def call_model(client, messages, tool_specs):
    response = client.chat.completions(
        model=MODEL,
        messages=messages,
        tools=tool_specs,
        tool_choice="auto",
        reasoning_effort=None,
    )
    message = response.choices[0].message

    tool_calls = []
    if message.tool_calls:
        for raw_call in message.tool_calls:
            tool_calls.append(read_tool_call(raw_call))

    if tool_calls:
        # Sarvam needs the assistant's request in the history before each tool result.
        messages.append(assistant_message(message.content, tool_calls))

    return ModelReply(message.content, tool_calls)


def read_tool_call(raw_call):
    arguments_json = raw_call.function.arguments
    try:
        arguments = json.loads(arguments_json)
    except (TypeError, json.JSONDecodeError):
        arguments = {}
    if not isinstance(arguments, dict):
        arguments = {}
    return ToolCall(raw_call.id, raw_call.function.name, arguments, arguments_json)


def assistant_message(content, tool_calls):
    requests = []
    for call in tool_calls:
        requests.append(
            {
                "id": call.id,
                "type": "function",
                "function": {"name": call.name, "arguments": call.arguments_json},
            }
        )
    message = {"role": "assistant", "tool_calls": requests}
    if content is not None:
        message["content"] = content
    return message


def tool_result_message(call, result) -> dict:
    return {
        "role": "tool",
        "tool_call_id": call.id,
        "content": json.dumps(result),
    }


def run_turn(messages, max_steps=5, *, client):
    for _ in range(max_steps):
        reply = call_model(client, messages, tool_specs)
        if not reply.tool_calls:
            return reply.content
        for call in reply.tool_calls:
            fn = TOOLS.get(call.name)
            result = fn(**call.arguments) if fn else {"error": "unknown_tool"}
            messages.append(tool_result_message(call, result))
    return "Sorry, let me connect you to an agent."
