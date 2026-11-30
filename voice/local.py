"""Talk to Saathi from the terminal: your mic and speakers, same pipeline and tools as voice.bot.

    python -m voice.local                 # Ctrl+C to hang up; use headphones so it doesn't hear itself
    SAATHI_LANGUAGE=English python -m voice.local

Needs PyAudio (brew install portaudio && pip install pyaudio); not in requirements.txt so CI stays light.
"""

import asyncio
import os

from pipecat.transports.local.audio import LocalAudioTransport, LocalAudioTransportParams

from agent.config import load_config
from agent.env import load_env
from voice.bot import WEB_RATE, run_bot


def main() -> None:
    load_env()
    config = load_config(os.environ.get("SAATHI_AGENT", "agents/saathi.yaml"))
    transport = LocalAudioTransport(LocalAudioTransportParams(
        audio_in_enabled=True,
        audio_out_enabled=True,
        audio_in_sample_rate=WEB_RATE,
        audio_out_sample_rate=WEB_RATE,
    ))
    try:
        asyncio.run(run_bot(transport, "local", config))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
