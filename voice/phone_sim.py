"""Place a fake Exotel call against the running bot: Bulbul speaks the caller's lines, we record the bot.

    python -m voice.bot -t exotel &
    python -m voice.phone_sim --line "Mera loan id LN-24001 hai" --line "Date of birth 14 March 1991"

Speaks Exotel's Voicebot websocket protocol (connected, start, 8 kHz PCM media), so it exercises the
same endpoint and pipeline a real phone call does. Prints time to first audio per turn and saves the
bot's audio as a WAV file.
"""

import argparse
import asyncio
import base64
import json
import time
import uuid
import wave
from pathlib import Path

from websockets.asyncio.client import connect

from agent.env import http_client, load_env, require

RATE = 8000
FRAME_BYTES = RATE * 2 // 50  # 20 ms of 16-bit mono
QUIET_S = 1.5


def pcm_from_wav_b64(audio_b64: str) -> bytes:
    raw = base64.b64decode(audio_b64)
    marker = raw.find(b"data") if raw.startswith(b"RIFF") else -1
    return raw[marker + 8:] if marker != -1 else raw


def synthesize(lines: list[str], language: str, speaker: str) -> list[bytes]:
    from sarvamai import SarvamAI

    client = http_client()
    try:
        sarvam = SarvamAI(api_subscription_key=require("SARVAM_API_KEY"), httpx_client=client)
        return [
            pcm_from_wav_b64(sarvam.text_to_speech.convert(
                text=line, language_code=language, speaker=speaker, model="bulbul:v4-flash", speech_sample_rate=RATE,
            ).audios[0])
            for line in lines
        ]
    finally:
        client.close()


def handshake(stream_sid: str, call_sid: str) -> list[str]:
    return [
        json.dumps({"event": "connected"}),
        json.dumps({
            "event": "start",
            "stream_sid": stream_sid,
            "start": {
                "stream_sid": stream_sid,
                "call_sid": call_sid,
                "account_sid": "sim",
                "from": "+910000000000",
                "to": "+910000000001",
                "media_format": {"encoding": "base64", "sample_rate": str(RATE)},
            },
        }),
    ]


def media(stream_sid: str, pcm: bytes) -> str:
    return json.dumps({"event": "media", "stream_sid": stream_sid, "media": {"payload": base64.b64encode(pcm).decode()}})


def stop(stream_sid: str, call_sid: str) -> str:
    return json.dumps({"event": "stop", "stream_sid": stream_sid, "stop": {"call_sid": call_sid, "account_sid": "sim", "reason": "callended"}})


async def call(url: str, utterances: list[bytes], barge_in: bool, timeout_s: float) -> dict:
    stream_sid, call_sid = uuid.uuid4().hex, uuid.uuid4().hex
    bot_audio = bytearray()
    state = {"last_audio": 0.0, "first_audio_after": None, "clears": 0}

    async with connect(url) as ws:
        for message in handshake(stream_sid, call_sid):
            await ws.send(message)

        async def receive():
            async for raw in ws:
                event = json.loads(raw)
                if event.get("event") == "media":
                    now = time.monotonic()
                    if state["first_audio_after"] is None:
                        state["first_audio_after"] = now
                    state["last_audio"] = now
                    bot_audio.extend(base64.b64decode(event["media"]["payload"]))
                elif event.get("event") == "clear":
                    state["clears"] += 1

        async def send_audio(pcm: bytes):
            started = time.monotonic()
            for i in range(0, len(pcm), FRAME_BYTES):
                await ws.send(media(stream_sid, pcm[i:i + FRAME_BYTES].ljust(FRAME_BYTES, b"\0")))
                await asyncio.sleep(max(0.0, started + (i // FRAME_BYTES + 1) * 0.02 - time.monotonic()))

        async def wait_for_bot(done_speaking: bool):
            deadline = time.monotonic() + timeout_s
            while time.monotonic() < deadline:
                await send_audio(b"\0" * FRAME_BYTES * 5)  # Exotel streams silence between turns
                spoke = state["first_audio_after"] is not None
                if spoke and (not done_speaking or time.monotonic() - state["last_audio"] > QUIET_S):
                    return True
            return False

        receiver = asyncio.create_task(receive())
        ttfa = []
        await wait_for_bot(done_speaking=not barge_in)  # the greeting
        for pcm in utterances:
            state["first_audio_after"] = None
            await send_audio(pcm)
            ended = time.monotonic()
            if await wait_for_bot(done_speaking=not barge_in):
                ttfa.append(round((state["first_audio_after"] - ended) * 1000))
            else:
                ttfa.append(None)
        await wait_for_bot(done_speaking=True)
        await ws.send(stop(stream_sid, call_sid))
        receiver.cancel()
    return {"ttfa_ms": ttfa, "clears": state["clears"], "bot_audio": bytes(bot_audio)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="ws://localhost:7860/ws")
    parser.add_argument("--line", action="append", required=True, help="caller line (repeatable)")
    parser.add_argument("--language", default="hi-IN")
    parser.add_argument("--speaker", default="aditya_hi_conversational", help="Bulbul v4 persona for the caller")
    parser.add_argument("--barge-in", action="store_true", help="speak as soon as the bot starts talking")
    parser.add_argument("--timeout", type=float, default=30)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    load_env()
    utterances = synthesize(args.line, args.language, args.speaker)
    result = asyncio.run(call(args.url, utterances, args.barge_in, args.timeout))
    out = args.out or Path("runs") / "calls" / f"sim-{time.strftime('%Y%m%d-%H%M%S')}.wav"
    out.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(RATE)
        f.writeframes(result["bot_audio"])
    print(json.dumps({"ttfa_ms": result["ttfa_ms"], "clear_events": result["clears"], "bot_audio": str(out)}))


if __name__ == "__main__":
    main()
