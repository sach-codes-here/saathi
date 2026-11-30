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
