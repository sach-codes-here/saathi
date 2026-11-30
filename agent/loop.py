"""One caller turn: ask the model, run the tools it names, repeat until it answers."""

import json
import time
from dataclasses import dataclass

from agent.config import AgentConfig
from agent.models import ChatModel
from tools.registry import dispatch, tool_specs
from tools.store import Session

FALLBACK = "Sorry, let me connect you to an agent."


@dataclass
class ToolCall:
    id: str
    name: str
    arguments_json: str


def read_tool_call(raw_call) -> ToolCall:
    return ToolCall(raw_call.id, raw_call.function.name, raw_call.function.arguments or "{}")


def assistant_message(content, tool_calls: list[ToolCall]) -> dict:
    message = {
        "role": "assistant",
        "tool_calls": [
            {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": c.arguments_json}}
            for c in tool_calls
        ],
    }
    if content is not None:
        message["content"] = content
    return message


def tool_result_message(call: ToolCall, result: dict) -> dict:
    return {"role": "tool", "tool_call_id": call.id, "content": json.dumps(result, ensure_ascii=False)}


def trim_history(messages: list[dict], keep: int) -> list[dict]:
    """System message plus the last `keep` messages, starting at a user turn so no tool result loses its request."""
    system = [m for m in messages[:1] if m["role"] == "system"]
    tail = messages[len(system):][-keep:]
    while tail and tail[0]["role"] != "user":
        tail = tail[1:]
    return system + tail


def run_turn(messages: list[dict], *, model: ChatModel, session: Session, config: AgentConfig, trace: list | None = None) -> str:
    """Appends tool traffic to `messages`; the caller appends the user turn before and the reply after."""
    trace = trace if trace is not None else []
    specs = tool_specs(config.tools)
    for _ in range(config.max_steps):
        reply = model.complete(trim_history(messages, config.history_messages), specs)
        trace.append({
            "type": "llm",
            "model": model.name,
            "latency_ms": round(reply.latency_ms, 1),
            "input_tokens": reply.input_tokens,
            "output_tokens": reply.output_tokens,
        })
        calls = [read_tool_call(c) for c in reply.tool_calls]
        if not calls:
            return (reply.content or "").strip() or FALLBACK
        # Sarvam needs the assistant's request in the history before each tool result.
        messages.append(assistant_message(reply.content, calls))
        for call in calls:
            started = time.perf_counter()
            result = dispatch(session, call.name, call.arguments_json, allowed=config.tools)
            trace.append({
                "type": "tool",
                "name": call.name,
                "arguments": call.arguments_json,
                "result": result,
                "latency_ms": round((time.perf_counter() - started) * 1000, 1),
            })
            messages.append(tool_result_message(call, result))
    return FALLBACK
