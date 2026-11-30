"""One spoken turn: listen with Saaras, run the text agent, speak with Bulbul."""

import os
import ssl
import sys
from pathlib import Path

import httpx
import truststore
from sarvamai import SarvamAI
from sarvamai.play import save

from agent.loop import run_turn

STT_MODEL = "saaras:v3"
TTS_MODEL = "bulbul:v4-flash"
LANGUAGE = "hi-IN"
SPEAKER = "aparna_hi_customer"

SYSTEM = (
    "You are Saathi, an assistant for a fictional NBFC. "
    "You help customers check an EMI, record a part-payment promise, "
    "or raise a support ticket. You never give loan advice and you never "
    "share another person's data. "
    "Before you state any amount or date, call get_account or "
    "get_emi_schedule with the loan id the customer gave. "
    "Use only the numbers those tools return. "
    "Reply in the customer's preferred language. Keep it to two short sentences."
)

MISSED = "मुझे सुनाई नहीं दिया। कृपया दोबारा बोलिए।"


def listen(client, audio_path) -> str:
    with open(audio_path, "rb") as audio_file:
        response = client.speech_to_text.transcribe(
            file=audio_file,
            model=STT_MODEL,
            mode="transcribe",
            language_code=LANGUAGE,
        )
    return response.transcript


def speak(client, text, audio_path) -> None:
    audio = client.text_to_speech.convert(
        text=text,
        language_code=LANGUAGE,
        model=TTS_MODEL,
        speaker=SPEAKER,
        enable_preprocessing=True,
        speech_sample_rate=16000,
    )
    save(audio, str(audio_path))


def run_voice_turn(messages, audio_in, audio_out, *, client, loan_id=None) -> str:
    transcript = listen(client, audio_in).strip()
    if not transcript:
        speak(client, MISSED, audio_out)
        return MISSED

    heard = f"Loan id {loan_id}. {transcript}" if loan_id else transcript
    messages.append({"role": "user", "content": heard})
    reply = run_turn(messages, client=client) or MISSED
    speak(client, reply, audio_out)
    return reply


def load_env(path: Path = Path(".env")) -> None:
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


def main() -> None:
    load_env()
    api_key = os.environ.get("SARVAM_API_KEY")
    if not api_key:
        raise SystemExit("Set SARVAM_API_KEY in the environment or in .env.")
    if len(sys.argv) < 2:
        raise SystemExit("Usage: python -m agent.voice <question.wav> [loan_id] [reply.wav]")

    audio_in = Path(sys.argv[1])
    loan_id = sys.argv[2] if len(sys.argv) > 2 else "LN-24004"
    audio_out = Path(sys.argv[3]) if len(sys.argv) > 3 else audio_in.with_name(f"{audio_in.stem}.reply.wav")
    messages = [{"role": "system", "content": SYSTEM}]

    http_client = httpx.Client(
        verify=truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT),
        timeout=60,
    )
    client = SarvamAI(api_subscription_key=api_key, httpx_client=http_client)
    try:
        reply = run_voice_turn(
            messages, audio_in, audio_out, client=client, loan_id=loan_id
        )
    except Exception as exc:
        raise SystemExit(str(exc).replace(api_key, "[redacted]")) from None
    finally:
        http_client.close()

    print(reply)
    print(audio_out)


if __name__ == "__main__":
    main()
