Saathi: a multilingual voice agent for loan and EMI servicing, built on Sarvam's own APIs.
it checks EMIs, records payment promises and raises tickets; it never gives loan advice or shares another person’s data.

All customer data in `data/customers.json` is synthetic and frozen at 28 Oct 2026 (`DATA_AS_OF` in `tools/store.py`), so "days overdue" stays stable for evals.

## Setup

```bash
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
echo 'SARVAM_API_KEY=...' > .env
.venv/bin/python -m pytest -q
```

Everything the agent is (prompt, model, tools, voices, disclosures) lives in `agents/saathi.yaml`. Code reads it through `agent/config.py`, which rejects unknown keys and tools.

## Text

```bash
.venv/bin/python app.py                      # Hindi greeting, sarvam-105b
.venv/bin/python app.py --language English --trace
.venv/bin/python app.py --model gemma4       # any key under models: in the YAML
```

Try loan `LN-24001`, date of birth 14 March 1991. A second call on the same loan remembers promises and tickets (`data/memory/`, gitignored).

The `closed` model needs `CLOSED_MODEL`, `CLOSED_BASE_URL` and `CLOSED_API_KEY` (any OpenAI-compatible endpoint).

## Voice

```bash
.venv/bin/python -m voice.bot                # browser client at http://localhost:7860, Exotel websocket at /ws
.venv/bin/python -m voice.bot -t exotel      # Exotel only
SAATHI_LANGUAGE=Tamil .venv/bin/python -m voice.bot
.venv/bin/python -m voice.local              # terminal mic and speakers; needs brew install portaudio && pip install pyaudio
```

Pipeline: Saaras v3 STT, Sarvam-105B with the same tools and dispatch as the text loop, Bulbul v4 TTS, Silero VAD for barge-in. The bot re-prompts after 8 s of silence and hangs up after two re-prompts. It switches voice when the caller speaks two confident utterances in another language.

Every call writes `runs/calls/<id>.jsonl`: tool calls with results, time to first audio per turn, the full transcript, and a summary with p50/p95 latency and speech cost.

### Fake phone call

`voice/phone_sim.py` dials the bot the way Exotel does (8 kHz PCM over the websocket), speaking lines synthesized with Bulbul:

```bash
.venv/bin/python -m voice.phone_sim \
  --line "Haan namaste, mera loan id LN-24001 hai" \
  --line "Meri date of birth chaudah March unnees sau ikyaanve hai" \
  --line "Mera EMI kitna baaki hai?"
```

It prints time to first audio per turn and saves the bot's audio as a WAV. Add `--barge-in` to talk over the bot.

### Exotel

1. Run the bot: `.venv/bin/python -m voice.bot -t exotel`.
2. Expose it: `cloudflared tunnel --url http://localhost:7860` (or `ngrok http 7860`). Note the `https://<host>` it prints.
3. In the Exotel dashboard, open App Bazaar, create a flow, and add a **Voicebot** applet with URL `wss://<host>/ws`. Attach the flow to an ExoPhone.
4. Call the ExoPhone. The runner recognizes Exotel's `start` event and uses Pipecat's `ExotelFrameSerializer` at 8 kHz.

The `/ws` endpoint has no authentication: anyone with the tunnel URL can open a call and spend API credit. That is fine for a dev tunnel. Before a public number, put it behind a reverse proxy or firewall that only admits Exotel's egress IPs. Pipecat's own options don't fit: `--allowed-origins` rejects connections without an `Origin` header, which includes Exotel's, and `--ws-auth token` issues single-use tokens through `POST /start`, which a static applet URL cannot call.

## Evals

```bash
.venv/bin/python -m scenarios.generate                    # writes scenarios/cases.jsonl and coverage.md
.venv/bin/python -m evals.run --subset smoke --out runs/x # 32 cases; --subset full for all 315
.venv/bin/python -m evals.run --case check_emi.none.current.hindi --no-judge
.venv/bin/python -m evals.diff evals/baseline runs/x --max-regressions 2
```

Each case is a simulated caller (an LLM playing a persona) talking to the agent. Results come from deterministic checks (expected and forbidden tools, forbidden strings, every number traced to a tool result or the caller, and the end state) plus an LLM judge. `runs/x/report.md` breaks the pass rate down by intent, edge case, account state and language.

`evals/baseline/` is the committed v0.1.0 run: 26/32 smoke cases pass.

## CI and rollback

`.github/workflows/agent-eval.yml` runs on PRs that touch the agent, tools, voice, scenarios, evals or data. It runs the unit tests, then the smoke eval on the PR and on the base branch, posts the case-by-case diff as a PR comment, and fails when more than two cases regress. It needs a `SARVAM_API_KEY` repository secret. Without one (for example on fork PRs), only the unit tests run.

Tag each shipped config, and roll back by tag:

```bash
git tag saathi-v0.1.0 && git push --tags
scripts/rollback.sh                  # list release tags
scripts/rollback.sh saathi-v0.1.0    # restore agents/saathi.yaml from the tag, validate, commit
```
