import asyncio
import base64
import io
import wave
from types import SimpleNamespace

from agent.stream import STT_CONNECT, pcm_from_audio, stream_reply, transcribe_turn


def _wav_b64(pcm: bytes) -> str:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(16000)
        handle.writeframes(pcm)
    return base64.b64encode(buffer.getvalue()).decode()


def _token(text: str):
    return SimpleNamespace(
        choices=[SimpleNamespace(delta=SimpleNamespace(content=text))]
    )


class FakeSTT:
    def __init__(self, events):
        self.events = list(events)
        self.sent = []
        self._ended = asyncio.Event()

    async def send_realtime_speech_start(self, message):
        self.sent.append(message)

    async def send_realtime_audio_input(self, message):
        self.sent.append(message)

    async def send_realtime_speech_end(self, message):
        self.sent.append(message)
        self._ended.set()

    async def recv(self):
        await self._ended.wait()
        if not self.events:
            raise RuntimeError("no more events")
        return self.events.pop(0)


class FakeTTS:
    def __init__(self, pcm: bytes):
        self.converted = []
        self.flushed = False
        self._messages = asyncio.Queue()
        self._pcm = pcm

    async def convert(self, text):
        self.converted.append(text)
        await self._messages.put(
            SimpleNamespace(
                type="audio",
                data=SimpleNamespace(audio=_wav_b64(self._pcm), content_type="audio/wav"),
            )
        )

    async def flush(self):
        self.flushed = True
        await self._messages.put(
            SimpleNamespace(type="event", data=SimpleNamespace(event_type="final"))
        )

    async def recv(self):
        return await self._messages.get()


class FakeChat:
    def __init__(self, pieces, played):
        self.pieces = pieces
        self.played = played
        self.models = []
        self.chat = SimpleNamespace(completions=self.completions)

    async def completions(self, **kwargs):
        self.models.append(kwargs["model"])

        async def generate():
            yield _token(self.pieces[0])
            for _ in range(10):
                if self.played:
                    break
                await asyncio.sleep(0)
            assert self.played, "speaker should start before the reply finishes"
            for piece in self.pieces[1:]:
                yield _token(piece)

        return generate()


def test_stt_connect_is_manual_and_not_vad():
    assert STT_CONNECT["endpointing"] == "manual"
    assert STT_CONNECT["sample_rate"] == "16000"
    assert STT_CONNECT["encoding"] == "linear16"
    assert "threshold" not in STT_CONNECT


def test_transcribe_ignores_vad_and_uses_final_after_speech_end():
    pcm = b"\x01\x00" * 800
    stt = FakeSTT(
        [
            SimpleNamespace(event="vad.speech_start"),
            SimpleNamespace(event="transcript.partial", text="इस"),
            SimpleNamespace(event="vad.speech_end"),
            SimpleNamespace(event="transcript.final", text="इस महीने मेरा EMI कितना है?"),
        ]
    )

    async def frames():
        yield pcm

    text = asyncio.run(transcribe_turn(stt, frames()))

    assert text == "इस महीने मेरा EMI कितना है?"
    assert stt.sent[0].event == "speech_start"
    assert stt.sent[1].event == "audio_input"
    assert stt.sent[1].audio == base64.b64encode(pcm).decode()
    assert stt.sent[-1].event == "speech_end"


def test_stream_reply_speaks_each_sentence_before_the_reply_ends():
    pcm = b"\x02\x00" * 160
    played = []
    tts = FakeTTS(pcm)
    client = FakeChat(
        ["नमस्ते। ", "आपकी EMI पंद्रह हजार है।"],
        played,
    )

    reply = asyncio.run(
        stream_reply(
            client,
            tts,
            [{"role": "user", "content": "नमस्ते"}],
            played.append,
        )
    )

    assert reply == "नमस्ते। आपकी EMI पंद्रह हजार है।"
    assert tts.converted == ["नमस्ते।", "आपकी EMI पंद्रह हजार है।"]
    assert tts.flushed
    assert played == [pcm, pcm]
    assert pcm_from_audio(_wav_b64(pcm)) == pcm
    assert client.models == ["sarvam-105b-conversations"]
