"""Live voice turn: mic PCM to Saaras, streaming chat, Bulbul audio on the speaker.

Turn end is manual. Press Enter to send speech_end. Sarvam VAD events are ignored.
"""

import asyncio
import base64
import contextlib
import os
import ssl
import sys
from pathlib import Path

import httpx
import truststore
from sarvamai import (
    AsyncSarvamAI,
    RealtimeAudioInput,
    RealtimeEnd,
    RealtimeSpeechEnd,
    RealtimeSpeechStart,
)

SAMPLE_RATE = 16000
FRAME_SAMPLES = SAMPLE_RATE // 20  # 50 ms
LANGUAGE = "hi-IN"
STT_MODEL = "saaras:v3-realtime"
TTS_MODEL = "bulbul:v4-flash"
SPEAKER = "aparna_hi_customer"
CHAT_MODELS = ("sarvam-105b-conversations", "sarvam-105b")
TRANSCRIPT_TIMEOUT = 15
TTS_RECV_TIMEOUT = 30

STT_CONNECT = {
    "language_code": LANGUAGE,
    "model": STT_MODEL,
    "stream_type": "fast",
    "mode": "transcribe",
    "endpointing": "manual",
    "encoding": "linear16",
    "sample_rate": str(SAMPLE_RATE),
}

SYSTEM = (
    "You are Saathi, an assistant for a fictional NBFC. "
    "Reply in spoken Hindi. Keep replies to two short sentences. "
    "Never use markdown, bullet points, or emoji."
)

_ENDINGS = ".!?।\n"


def load_env(path: Path = Path(".env")) -> None:
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


def sentence_boundary(text: str) -> int | None:
    for index, char in enumerate(text):
        if char in _ENDINGS:
            return index + 1
    return None


def pcm_from_audio(audio_b64: str) -> bytes:
    raw = base64.b64decode(audio_b64)
    if raw.startswith(b"RIFF"):
        marker = raw.find(b"data")
        if marker != -1:
            return raw[marker + 8 :]
    return raw


def chunk_text(chunk) -> str:
    choices = getattr(chunk, "choices", None) or []
    if not choices:
        return ""
    delta = getattr(choices[0], "delta", None)
    if delta is None:
        return ""
    return getattr(delta, "content", None) or ""


async def transcribe_turn(stt, pcm_chunks) -> str:
    """Send one manual utterance and return the final transcript."""
    final: asyncio.Future[str] = asyncio.get_running_loop().create_future()
    speech_ended = asyncio.Event()
    reader = asyncio.create_task(_read_until_final(stt, final, speech_ended))
    try:
        await stt.send_realtime_speech_start(RealtimeSpeechStart())
        async for chunk in pcm_chunks:
            if not chunk:
                continue
            await stt.send_realtime_audio_input(
                RealtimeAudioInput(audio=base64.b64encode(chunk).decode())
            )
        await stt.send_realtime_speech_end(RealtimeSpeechEnd())
        speech_ended.set()
        return await asyncio.wait_for(final, TRANSCRIPT_TIMEOUT)
    finally:
        reader.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await reader


async def _read_until_final(stt, final: asyncio.Future, speech_ended: asyncio.Event) -> None:
    while True:
        message = await stt.recv()
        event = getattr(message, "event", "") or ""
        if event.startswith("vad."):
            continue
        if event == "transcript.final":
            if not final.done():
                final.set_result((getattr(message, "text", "") or "").strip())
            if speech_ended.is_set():
                return
        elif event == "error" and getattr(message, "is_fatal", True):
            if not final.done():
                final.set_exception(RuntimeError(getattr(message, "message", "speech error")))
            return
        elif event == "session.end" and speech_ended.is_set() and not final.done():
            final.set_result("")
            return


async def stream_reply(client, tts, messages, play) -> str:
    """Stream the chat reply into Bulbul and play each audio chunk as it arrives."""
    pieces: list[str] = []
    flush_sent = asyncio.Event()

    async def produce() -> None:
        stream = await _open_chat(client, messages)
        buffer = ""
        async for chunk in stream:
            delta = chunk_text(chunk)
            if not delta:
                continue
            pieces.append(delta)
            buffer += delta
            while True:
                split = sentence_boundary(buffer)
                if split is None:
                    break
                sentence = buffer[:split].strip()
                buffer = buffer[split:].lstrip()
                if sentence:
                    await tts.convert(sentence)
        leftover = buffer.strip()
        if leftover:
            await tts.convert(leftover)
        flush_sent.set()
        await tts.flush()

    async def consume() -> None:
        while True:
            try:
                message = await asyncio.wait_for(tts.recv(), TTS_RECV_TIMEOUT)
            except asyncio.TimeoutError:
                if flush_sent.is_set():
                    return
                continue
            kind = getattr(message, "type", None)
            if kind == "audio":
                pcm = pcm_from_audio(message.data.audio)
                if pcm:
                    play(pcm)
            elif kind == "event" and getattr(message.data, "event_type", None) == "final":
                if flush_sent.is_set():
                    return
            elif kind == "error":
                detail = getattr(getattr(message, "data", None), "message", "speech synthesis failed")
                raise RuntimeError(detail)

    await asyncio.gather(produce(), consume())
    return "".join(pieces).strip()


async def _open_chat(client, messages):
    error = None
    for model in CHAT_MODELS:
        try:
            return await client.chat.completions(
                model=model,
                messages=messages,
                stream=True,
                reasoning_effort=None,
            )
        except Exception as exc:
            error = exc
    raise error


async def microphone(stop: asyncio.Event):
    """Yield 50 ms mono int16 frames until stop is set."""
    import sounddevice as sd

    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[bytes] = asyncio.Queue()

    def callback(indata, frames, time_info, status) -> None:
        loop.call_soon_threadsafe(queue.put_nowait, indata.copy().tobytes())

    stream = sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="int16",
        blocksize=FRAME_SAMPLES,
        callback=callback,
    )
    stream.start()
    try:
        while not stop.is_set():
            try:
                chunk = await asyncio.wait_for(queue.get(), timeout=0.1)
            except asyncio.TimeoutError:
                continue
            yield chunk
    finally:
        stream.stop()
        stream.close()


class Speaker:
    def __init__(self) -> None:
        import sounddevice as sd

        self._stream = sd.OutputStream(samplerate=SAMPLE_RATE, channels=1, dtype="int16")
        self._stream.start()

    def play(self, pcm: bytes) -> None:
        import numpy as np

        usable = len(pcm) - (len(pcm) % 2)
        if usable < 2:
            return
        samples = np.frombuffer(pcm[:usable], dtype=np.int16).copy()
        if samples.size:
            self._stream.write(samples)

    def close(self) -> None:
        self._stream.stop()
        self._stream.close()


async def wait_for_enter(stop: asyncio.Event) -> bool:
    line = await asyncio.get_running_loop().run_in_executor(None, sys.stdin.readline)
    stop.set()
    return line != ""


async def run_session(client, open_microphone, play) -> None:
    async with client.speech_to_text_realtime_streaming.connect(**STT_CONNECT) as stt:
        async with client.text_to_speech_streaming.connect(
            model=TTS_MODEL,
            send_completion_event=True,
        ) as tts:
            await tts.configure(
                target_language_code=LANGUAGE,
                speaker=SPEAKER,
                speech_sample_rate=SAMPLE_RATE,
                enable_preprocessing=True,
                output_audio_codec="wav",
                # Sarvam rejects a buffer smaller than 30 characters.
                min_buffer_size=30,
            )
            messages = [{"role": "system", "content": SYSTEM}]
            try:
                while True:
                    print("Listening. Press Enter when you finish speaking.", flush=True)
                    stop = asyncio.Event()
                    enter_task = asyncio.create_task(wait_for_enter(stop))
                    transcript = await transcribe_turn(stt, open_microphone(stop))
                    keep_going = await enter_task
                    if not transcript:
                        print("Heard nothing.", flush=True)
                    else:
                        print("Heard:", transcript, flush=True)
                        messages.append({"role": "user", "content": transcript})
                        reply = await stream_reply(client, tts, messages, play)
                        messages.append({"role": "assistant", "content": reply})
                        print("Reply:", reply, flush=True)
                    if not keep_going:
                        break
            finally:
                await stt.send_realtime_end(RealtimeEnd())


async def _main(api_key: str) -> None:
    http_client = httpx.AsyncClient(
        verify=truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT),
        timeout=60,
    )
    client = AsyncSarvamAI(api_subscription_key=api_key, httpx_client=http_client)
    speaker = Speaker()
    try:
        await run_session(client, microphone, speaker.play)
    finally:
        speaker.close()
        await http_client.aclose()


def main() -> None:
    load_env()
    truststore.inject_into_ssl()
    api_key = os.environ.get("SARVAM_API_KEY")
    if not api_key:
        raise SystemExit("Set SARVAM_API_KEY in the environment or in .env.")
    try:
        asyncio.run(_main(api_key))
    except KeyboardInterrupt:
        return
    except Exception as exc:
        raise SystemExit(str(exc).replace(api_key, "[redacted]")) from None


if __name__ == "__main__":
    main()
