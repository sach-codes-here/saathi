"""Load agents/<name>.yaml into a validated AgentConfig."""

import os
from datetime import date
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from tools.registry import TOOLS

DEFAULT_AGENT = Path(__file__).parent.parent / "agents" / "saathi.yaml"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ModelSpec(_Strict):
    provider: Literal["sarvam", "sarvam_v2", "openai_compatible"]
    name: str | None = None
    name_env: str | None = None
    base_url_env: str | None = None
    api_key_env: str = "SARVAM_API_KEY"
    params: dict = {}
    inr_per_1m_input: float | None = None
    inr_per_1m_output: float | None = None

    @model_validator(mode="after")
    def _has_name(self):
        if not (self.name or self.name_env):
            raise ValueError("set name or name_env")
        return self

    def resolved_name(self) -> str:
        if self.name:
            return self.name
        value = os.environ.get(self.name_env, "")
        if not value:
            raise RuntimeError(f"set {self.name_env} to choose the model")
        return value


class LanguageSpec(_Strict):
    code: str
    speaker: str
    greeting: str
    idle_prompt: str
    goodbye: str


class VoiceSpec(_Strict):
    llm: str
    stt_model: str
    tts_model: str
    idle_timeout_s: float
    max_idle_prompts: int
    language_switch_min_probability: float = Field(ge=0, le=1)
    inr_stt_per_minute: float
    inr_tts_per_1k_chars: float


class AgentConfig(_Strict):
    name: str
    version: str
    company: str
    model: str
    models: dict[str, ModelSpec]
    max_steps: int
    history_messages: int
    tools: list[str]
    system_prompt: str
    disclosures: dict[str, str]
    default_language: str
    languages: dict[str, LanguageSpec]
    voice: VoiceSpec

    @field_validator("tools")
    @classmethod
    def _known_tools(cls, tools):
        unknown = sorted(set(tools) - set(TOOLS))
        if unknown:
            raise ValueError(f"unknown tools: {unknown}")
        return tools

    @model_validator(mode="after")
    def _references_resolve(self):
        for key in (self.model, self.voice.llm):
            if key not in self.models:
                raise ValueError(f"model {key!r} is not defined under models")
        if self.default_language not in self.languages:
            raise ValueError(f"default_language {self.default_language!r} is not under languages")
        return self

    def spec(self, key: str | None = None) -> ModelSpec:
        key = key or self.model
        if key not in self.models:
            raise KeyError(f"unknown model {key!r}; choose from {sorted(self.models)}")
        return self.models[key]

    def system_message(self, today: date) -> dict:
        text = (
            self.system_prompt.replace("{company}", self.company)
            .replace("{today}", today.strftime("%A %d %B %Y"))
            .replace("{late_fee_disclosure}", self.disclosures["late_fee"])
        )
        return {"role": "system", "content": text}


def load_config(path: Path | str = DEFAULT_AGENT) -> AgentConfig:
    with open(path, encoding="utf-8") as f:
        return AgentConfig.model_validate(yaml.safe_load(f))
