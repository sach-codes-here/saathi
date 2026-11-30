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

