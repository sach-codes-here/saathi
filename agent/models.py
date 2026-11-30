"""Chat model providers behind one complete() call: Sarvam v1, Sarvam v2 (open-weight), OpenAI-compatible."""

import os
import time
from dataclasses import dataclass, field

from agent.config import ModelSpec


@dataclass
class Completion:
    content: str | None
    tool_calls: list = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: float = 0.0


class ChatModel:
    def __init__(self, spec: ModelSpec, client):
        self.spec = spec
        self.name = spec.resolved_name()
        self._client = client

    def _create(self, **kwargs):
        if self.spec.provider == "sarvam":
            return self._client.chat.completions(**kwargs)
        if self.spec.provider == "sarvam_v2":
            return self._client.chat.completions_v2(**kwargs)
        return self._client.chat.completions.create(**kwargs)

    def complete(self, messages: list[dict], tools: list[dict] | None = None) -> Completion:
        kwargs = {"model": self.name, "messages": messages, **self.spec.params}
        if tools:
            kwargs.update(tools=tools, tool_choice="auto")
        started = time.perf_counter()
        response = self._create(**kwargs)
        latency_ms = (time.perf_counter() - started) * 1000
        message = response.choices[0].message
        usage = getattr(response, "usage", None)
        return Completion(
            content=message.content,
            tool_calls=list(message.tool_calls or []),
            input_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            output_tokens=getattr(usage, "completion_tokens", 0) or 0,
            latency_ms=latency_ms,
        )

    def cost_inr(self, input_tokens: int, output_tokens: int) -> float | None:
        if self.spec.inr_per_1m_input is None or self.spec.inr_per_1m_output is None:
            return None
        return (input_tokens * self.spec.inr_per_1m_input + output_tokens * self.spec.inr_per_1m_output) / 1e6


def make_model(spec: ModelSpec, http_client=None) -> ChatModel:
    api_key = os.environ.get(spec.api_key_env)
    if not api_key:
        raise RuntimeError(f"set {spec.api_key_env} for {spec.name or spec.name_env}")
    if spec.provider in ("sarvam", "sarvam_v2"):
        from sarvamai import SarvamAI

        client = SarvamAI(api_subscription_key=api_key, httpx_client=http_client)
    else:
        from openai import OpenAI

        base_url = os.environ.get(spec.base_url_env or "")
        if not base_url:
            raise RuntimeError(f"set {spec.base_url_env} for the OpenAI-compatible model")
        client = OpenAI(api_key=api_key, base_url=base_url, http_client=http_client)
    return ChatModel(spec, client)
