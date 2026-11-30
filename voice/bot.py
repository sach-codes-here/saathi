"""Saathi on a call: Saaras STT -> Sarvam-105B with the shared tools -> Bulbul TTS, on Pipecat.

    python -m voice.bot              # browser client at http://localhost:7860, Exotel websocket at /ws
    python -m voice.bot -t exotel    # Exotel only (point the Voicebot applet at wss://<tunnel>/ws)

Pipecat's development runner serves both transports from one process.
"""

import json
import os
import time
import uuid
from datetime import datetime
from pathlib import Path

from loguru import logger
from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.frames.frames import EndWorkerFrame, Frame, TranscriptionFrame, TTSSpeakFrame, TTSUpdateSettingsFrame
from pipecat.observers.user_bot_latency_observer import UserBotLatencyObserver
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import LLMContextAggregatorPair, LLMUserAggregatorParams
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.runner.types import RunnerArguments
from pipecat.runner.utils import create_transport
from pipecat.services.llm_service import FunctionCallParams
from pipecat.services.sarvam.llm import SarvamLLMService
from pipecat.services.sarvam.stt import SarvamSTTService
from pipecat.services.sarvam.tts import SarvamTTSService
from pipecat.transports.base_transport import TransportParams
from pipecat.transports.websocket.fastapi import FastAPIWebsocketParams
from pipecat.turns.user_mute import AlwaysUserMuteStrategy
from pipecat.workers.runner import WorkerRunner

from agent.config import AgentConfig, load_config
from agent.env import load_env
from evals.run import percentile
from tools.registry import TOOLS, dispatch, parameters_schema
from tools.store import Session, save_memory

CALLS_DIR = Path(__file__).parent.parent / "runs" / "calls"
TELEPHONY = {"twilio", "telnyx", "plivo", "exotel"}
PHONE_RATE, WEB_RATE = 8000, 16000
# Silence re-prompts end a quiet call in under 30 s; a pipeline idle this long has lost its peer.
DEAD_CALL_S = 60
# Pipecat defaults sarvam-105b to /v2, which reasons on every turn even with reasoning_effort=null.
SARVAM_BASE_URLS = {"sarvam": "https://api.sarvam.ai/v1", "sarvam_v2": "https://api.sarvam.ai/v2"}

TRANSPORT_PARAMS = {
    "webrtc": lambda: TransportParams(audio_in_enabled=True, audio_out_enabled=True),
    # create_transport sets the Exotel serializer and drops the WAV header.
    "exotel": lambda: FastAPIWebsocketParams(audio_in_enabled=True, audio_out_enabled=True),
}


class CallLog:
    """Everything needed to replay a call as an eval case: turns, tools, time to first audio."""

    def __init__(self, call_id: str, transport: str, config: AgentConfig):
        self.call_id = call_id
        self.started = time.time()
        self.events: list[dict] = [{
            "type": "meta",
            "call_id": call_id,
            "transport": transport,
            "agent": config.name,
            "version": config.version,
            "started": datetime.now().isoformat(timespec="seconds"),
        }]
        self.ttfa_ms: list[float] = []

    def tool(self, name: str, arguments: dict, result: dict, latency_ms: float) -> None:
        self.events.append({"type": "tool", "name": name, "arguments": arguments, "result": result, "latency_ms": round(latency_ms, 1)})

    def latency(self, seconds: float) -> None:
        self.ttfa_ms.append(round(seconds * 1000, 1))
        self.events.append({"type": "ttfa", "ms": self.ttfa_ms[-1]})

    def finish(self, messages: list[dict], config: AgentConfig, out_dir: Path = CALLS_DIR) -> Path:
        spoken = sum(len(m.get("content") or "") for m in messages if m.get("role") == "assistant" and isinstance(m.get("content"), str))
        minutes = (time.time() - self.started) / 60
        self.events.append({"type": "messages", "messages": messages})
        self.events.append({
            "type": "summary",
            "duration_s": round(minutes * 60, 1),
            "ttfa_p50_ms": percentile(self.ttfa_ms, 0.5),
            "ttfa_p95_ms": percentile(self.ttfa_ms, 0.95),
            "speech_inr": round(minutes * config.voice.inr_stt_per_minute + spoken / 1000 * config.voice.inr_tts_per_1k_chars, 3),
        })
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"{self.call_id}.jsonl"
        with open(path, "w", encoding="utf-8") as f:
            for event in self.events:
                f.write(json.dumps(event, ensure_ascii=False, default=str) + "\n")
        return path


def tool_schemas(config: AgentConfig, session: Session, log: CallLog) -> list[FunctionSchema]:
    """The same tools and dispatch as the text loop, as Pipecat function schemas."""

    def handler_for(name: str):
        async def handler(params: FunctionCallParams) -> None:
            started = time.perf_counter()
            arguments = dict(params.arguments)
            result = dispatch(session, name, arguments, allowed=config.tools)
            log.tool(name, arguments, result, (time.perf_counter() - started) * 1000)
            await params.result_callback(result)

        return handler

    schemas = []
    for name in config.tools:
        parameters = parameters_schema(TOOLS[name])
        schemas.append(FunctionSchema(
            name=name,
            description=TOOLS[name].description,
            properties=parameters["properties"],
            required=parameters.get("required", []),
            handler=handler_for(name),
        ))
    return schemas


class SaathiLLMService(SarvamLLMService):
    """Sarvam LLM that sends the agent's model params verbatim.

    Pipecat drops reasoning_effort=None, and without an explicit null Sarvam-105B on /v1
    reasons silently: ~1,500 billed output tokens and ~15 s before the first word.
    """

    def __init__(self, *, model_params: dict, **kwargs):
        super().__init__(**kwargs)
        self._model_params = model_params

    def build_chat_completion_params(self, params_from_context) -> dict:
        params = super().build_chat_completion_params(params_from_context)
        params.update(self._model_params)
        return params


def detection_probability(result) -> float | None:
    data = result.get("data") if isinstance(result, dict) else None
    return data.get("language_probability") if isinstance(data, dict) else None


class LanguageFollower(FrameProcessor):
    """Switch Bulbul's language and voice once the caller has really changed language.

    Code-mixed callers drop English fragments ("my loan ID LN...") into Hindi, and Saaras
    labels those en-IN with high confidence, so one utterance is not enough to switch.
    """

    UTTERANCES_TO_SWITCH = 2

    def __init__(self, config: AgentConfig, language: str):
        super().__init__()
        self._languages = config.languages
        self._by_prefix = {spec.code.split("-")[0]: name for name, spec in config.languages.items()}
        self._min_probability = config.voice.language_switch_min_probability
        self.current = language
        self._candidate, self._streak = None, 0

    def switch_for(self, detected, probability: float | None = None, text: str = "x") -> TTSUpdateSettingsFrame | None:
        if not any(c.isalpha() for c in text):
            return None
        name = self._by_prefix.get(str(detected or "").split("-")[0])
        confident = probability is None or probability >= self._min_probability
        if not name or name == self.current or not confident:
            if name == self.current:
                self._candidate, self._streak = None, 0
            return None
        self._streak = self._streak + 1 if name == self._candidate else 1
        self._candidate = name
        if self._streak < self.UTTERANCES_TO_SWITCH:
            return None
        self.current, self._candidate, self._streak = name, None, 0
        spec = self._languages[name]
        return TTSUpdateSettingsFrame(delta=SarvamTTSService.Settings(language=spec.code, voice=spec.speaker))

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, TranscriptionFrame):
            update = self.switch_for(frame.language, detection_probability(frame.result), frame.text)
            if update:
                logger.info(f"Caller switched to {self.current}")
                await self.push_frame(update, direction)
        await self.push_frame(frame, direction)


async def run_bot(transport, transport_name: str, config: AgentConfig) -> None:
    rate = PHONE_RATE if transport_name in TELEPHONY else WEB_RATE
    api_key = os.environ["SARVAM_API_KEY"]
    language = os.environ.get("SAATHI_LANGUAGE", config.default_language)
    voice = config.languages[language]
    session = Session()
    log = CallLog(uuid.uuid4().hex[:12], transport_name, config)
    llm_spec = config.spec(config.voice.llm)

    stt = SarvamSTTService(api_key=api_key, sample_rate=rate, settings=SarvamSTTService.Settings(model=config.voice.stt_model))
    llm = SaathiLLMService(
        api_key=api_key,
        base_url=SARVAM_BASE_URLS[llm_spec.provider],
        model_params=llm_spec.params,
        settings=SarvamLLMService.Settings(
            model=llm_spec.resolved_name(),
            system_instruction=config.system_message(session.today)["content"],
        ),
    )
    tts = SarvamTTSService(
        api_key=api_key,
        sample_rate=rate,
        settings=SarvamTTSService.Settings(model=config.voice.tts_model, voice=voice.speaker, language=voice.code),
    )
    follower = LanguageFollower(config, language)
    context = LLMContext(tools=tool_schemas(config, session, log))
    user_aggregator, assistant_aggregator = LLMContextAggregatorPair(
        context,
        user_params=LLMUserAggregatorParams(
            vad_analyzer=SileroVADAnalyzer(),
            user_idle_timeout=config.voice.idle_timeout_s,
            # A local mic has no echo cancellation and hears the bot, which then interrupts itself;
            # shortcut: this turns barge-in off on local runs, use headphones + remove it to test barge-in.
            user_mute_strategies=[AlwaysUserMuteStrategy()] if transport_name == "local" else [],
        ),
    )
    pipeline = Pipeline([
        transport.input(),
        stt,
        follower,
        user_aggregator,
        llm,
        tts,
        transport.output(),
        assistant_aggregator,
    ])
    latency = UserBotLatencyObserver()
    worker = PipelineWorker(
        pipeline,
        params=PipelineParams(
            enable_metrics=True,
            enable_usage_metrics=True,
            audio_in_sample_rate=rate,
            audio_out_sample_rate=rate,
        ),
        observers=[latency],
        idle_timeout_secs=DEAD_CALL_S,
    )
    runner = WorkerRunner(handle_sigint=False)
    await runner.add_workers(worker)
    idle_prompts = 0

    @latency.event_handler("on_latency_measured")
    async def on_latency_measured(observer, seconds):
        log.latency(seconds)

    @transport.event_handler("on_client_connected")
    async def on_client_connected(transport, client):
        logger.info(f"Call {log.call_id} connected over {transport_name}")
        await worker.queue_frames([TTSSpeakFrame(voice.greeting)])

    @user_aggregator.event_handler("on_user_turn_started")
    async def on_user_turn_started(aggregator, *args):
        nonlocal idle_prompts
        idle_prompts = 0

    @user_aggregator.event_handler("on_user_turn_idle")
    async def on_user_turn_idle(aggregator, *args):
        nonlocal idle_prompts
        idle_prompts += 1
        spec = config.languages[follower.current]
        if idle_prompts > config.voice.max_idle_prompts:
            await worker.queue_frames([TTSSpeakFrame(spec.goodbye), EndWorkerFrame(reason="caller silent")])
        else:
            await worker.queue_frames([TTSSpeakFrame(spec.idle_prompt)])

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(transport, client):
        await runner.cancel()

    if transport_name == "local":  # no client connects to a local mic, so greet right away
        await worker.queue_frames([TTSSpeakFrame(voice.greeting)])

    try:
        await runner.run()
    finally:
        path = log.finish(context.get_messages(), config)
        save_memory(session, language=follower.current)
        logger.info(f"Call {log.call_id} ended; log at {path}")


async def bot(runner_args: RunnerArguments):
    """Pipecat runner entry point, one call per invocation."""
    load_env()
    config = load_config(os.environ.get("SAATHI_AGENT", "agents/saathi.yaml"))
    transport = await create_transport(runner_args, TRANSPORT_PARAMS)
    transport_name = getattr(runner_args, "transport_type", None) or "webrtc"
    await run_bot(transport, transport_name, config)


if __name__ == "__main__":
    from pipecat.runner.run import main

    main()
