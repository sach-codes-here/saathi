import asyncio
import base64
import json
from types import SimpleNamespace

from pipecat.frames.frames import InputAudioRawFrame, InterruptionFrame, OutputAudioRawFrame
from pipecat.runner.utils import _detect_transport_type_from_message
from pipecat.serializers.exotel import ExotelFrameSerializer

from agent.config import load_config
from tools.store import DATA_AS_OF, Session
from voice.bot import SARVAM_BASE_URLS, CallLog, LanguageFollower, SaathiLLMService, detection_probability, tool_schemas
from voice.phone_sim import FRAME_BYTES, handshake, media, stop

CONFIG = load_config()


def _result(probability):
    return {"type": "data", "data": {"transcript": "x", "language_code": "en-IN", "language_probability": probability}}


def test_language_follower_needs_two_confident_utterances():
    follower = LanguageFollower(CONFIG, "Hindi")
    assert follower.switch_for("en-IN", 0.98, "My loan ID LN") is None
    assert follower.switch_for("hi-IN", 0.9, "एल एन चौबीस हज़ार एक है") is None
    assert follower.switch_for("en-IN", 0.98, "date of birth") is None
    assert follower.switch_for("hi-IN", 0.9, "चौदह मार्च उन्नीस सौ इक्यानवे है") is None
    assert follower.current == "Hindi"

    assert follower.switch_for("en-IN", 0.95, "Can you speak English please") is None
    update = follower.switch_for("en-IN", 0.95, "I don't follow Hindi well")
    assert update is not None and follower.current == "English"
    assert update.delta.language == "en-IN" and update.delta.voice == CONFIG.languages["English"].speaker


def test_language_follower_ignores_low_confidence_and_digit_only_lines():
    follower = LanguageFollower(CONFIG, "Hindi")
    for _ in range(3):
        assert follower.switch_for("en-IN", 0.46, "Merlon Eddy") is None
        assert follower.switch_for("en-IN", 0.99, "24001") is None
    assert follower.current == "Hindi"
    assert follower.switch_for("fr-FR", 0.99, "bonjour") is None


def test_detection_probability_reads_the_saaras_result():
    assert detection_probability(_result(0.81)) == 0.81
    assert detection_probability("not a dict") is None
    assert detection_probability({"type": "error"}) is None


def test_llm_sends_reasoning_effort_null_on_v1():
    spec = CONFIG.spec(CONFIG.voice.llm)
    assert spec.provider == "sarvam" and SARVAM_BASE_URLS[spec.provider].endswith("/v1")
    llm = SaathiLLMService(
        api_key="test",
        base_url=SARVAM_BASE_URLS[spec.provider],
        model_params=spec.params,
        settings=SaathiLLMService.Settings(model=spec.resolved_name(), system_instruction="x"),
    )
    params = llm.build_chat_completion_params({"messages": [], "tools": [], "tool_choice": None})
    assert "reasoning_effort" in params and params["reasoning_effort"] is None
    assert params["temperature"] == spec.params["temperature"]


def test_tool_handlers_share_dispatch_and_log_calls(tmp_path):
    session = Session(today=DATA_AS_OF, memory_dir=None)
    log = CallLog("test", "exotel", CONFIG)
    handlers = {schema.name: schema.handler for schema in tool_schemas(CONFIG, session, log)}
    assert set(handlers) == set(CONFIG.tools)

    results = []

    async def result_callback(result, **_):
        results.append(result)

    async def call(name, arguments):
        await handlers[name](SimpleNamespace(arguments=arguments, result_callback=result_callback))
        return results[-1]

    async def scenario():
        assert (await call("get_account", {"loan_id": "LN-24001"}))["error"] == "not_verified"
        assert (await call("verify_customer", {"loan_id": "EDLN 24001", "dob": "1991-03-14"}))["verified"]
        return await call("get_account", {"loan_id": "LN-24001"})

    account = asyncio.run(scenario())
    assert account["emi_amount"] == 4250
    assert [e["name"] for e in log.events if e["type"] == "tool"] == ["get_account", "verify_customer", "get_account"]

    log.latency(1.2)
    log.latency(2.4)
    path = log.finish([{"role": "assistant", "content": "a" * 500}], CONFIG, out_dir=tmp_path)
    events = [json.loads(line) for line in path.read_text().splitlines()]
    summary = events[-1]
    assert summary["type"] == "summary" and summary["ttfa_p50_ms"] in (1200.0, 2400.0)
    assert summary["speech_inr"] >= 500 / 1000 * CONFIG.voice.inr_tts_per_1k_chars


def test_phone_sim_speaks_exotel():
    connected, start = (json.loads(m) for m in handshake("stream1", "call1"))
    assert connected == {"event": "connected"}
    assert _detect_transport_type_from_message(start) == "exotel"
    assert json.loads(stop("stream1", "call1"))["event"] == "stop"


def test_exotel_serializer_round_trip_at_8khz():
    serializer = ExotelFrameSerializer("stream1", "call1")

    async def round_trip():
        await serializer.setup(SimpleNamespace(audio_in_sample_rate=8000, audio_out_sample_rate=8000))
        pcm = (b"\x10\x00" * (FRAME_BYTES // 2))
        frame = await serializer.deserialize(media("stream1", pcm))
        out = json.loads(await serializer.serialize(OutputAudioRawFrame(audio=pcm, sample_rate=8000, num_channels=1)))
        clear = json.loads(await serializer.serialize(InterruptionFrame()))
        return pcm, frame, out, clear

    pcm, frame, out, clear = asyncio.run(round_trip())
    assert isinstance(frame, InputAudioRawFrame) and frame.sample_rate == 8000 and frame.audio == pcm
    assert out["event"] == "media" and out["stream_sid"] == "stream1"
    assert base64.b64decode(out["media"]["payload"]) == pcm
    assert clear == {"event": "clear", "stream_sid": "stream1"}
