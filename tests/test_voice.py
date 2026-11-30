import base64
import io
import json
import wave
from types import SimpleNamespace

from agent.voice import MISSED, run_voice_turn


def _wav_b64() -> str:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(16000)
        handle.writeframes(b"\x00\x00" * 160)
    return base64.b64encode(buffer.getvalue()).decode()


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


class FakeVoiceClient:
    def __init__(self, replies, transcript):
        self.replies = list(replies)
        self.transcript = transcript
        self.spoken = []
        self.chat = SimpleNamespace(completions=self.completions)
        self.speech_to_text = SimpleNamespace(transcribe=self.transcribe)
        self.text_to_speech = SimpleNamespace(convert=self.convert)

    def completions(self, **kwargs):
        return self.replies.pop(0)

    def transcribe(self, **kwargs):
        return SimpleNamespace(transcript=self.transcript)

    def convert(self, **kwargs):
        self.spoken.append(kwargs["text"])
        return SimpleNamespace(audios=[_wav_b64()])


def test_voice_turn_listens_answers_and_speaks(tmp_path):
    audio_in = tmp_path / "question.wav"
    audio_in.write_bytes(b"not-read")
    audio_out = tmp_path / "reply.wav"
    client = FakeVoiceClient(
        [
            _reply(
                tool_calls=[
                    _tool_call("get_account", json.dumps({"loan_id": "LN-24004"}))
                ]
            ),
            _reply(content="इस महीने आपकी EMI 15,200 रुपये है।"),
        ],
        transcript="इस महीने मेरा EMI कितना है?",
    )
    messages = [{"role": "system", "content": "You are Saathi."}]

    reply = run_voice_turn(
        messages, audio_in, audio_out, client=client, loan_id="LN-24004"
    )

    assert reply == "इस महीने आपकी EMI 15,200 रुपये है।"
    assert messages[1]["content"] == "Loan id LN-24004. इस महीने मेरा EMI कितना है?"
    assert client.spoken == [reply]
    assert audio_out.read_bytes().startswith(b"RIFF")


def test_empty_transcript_asks_the_caller_to_repeat(tmp_path):
    audio_in = tmp_path / "silence.wav"
    audio_in.write_bytes(b"not-read")
    audio_out = tmp_path / "reply.wav"
    client = FakeVoiceClient([], transcript="  ")
    messages = [{"role": "system", "content": "You are Saathi."}]

    reply = run_voice_turn(messages, audio_in, audio_out, client=client)

    assert reply == MISSED
    assert client.spoken == [MISSED]
    assert len(messages) == 1
    assert audio_out.read_bytes().startswith(b"RIFF")
