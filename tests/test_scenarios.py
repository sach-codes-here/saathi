import json

import yaml

from scenarios.generate import CUSTOMERS, HERE, coverage_markdown, generate, load, pair_gaps
from tools.registry import TOOLS

DIMS = yaml.safe_load((HERE / "dimensions.yaml").read_text(encoding="utf-8"))
CASES = generate(DIMS, json.loads(CUSTOMERS.read_text(encoding="utf-8")))


def test_about_300_unique_cases_with_every_pair_covered():
    assert 280 <= len(CASES) <= 340
    assert len({c["id"] for c in CASES}) == len(CASES)
    assert pair_gaps(CASES, DIMS) == []


def test_committed_files_match_the_generator():
    assert load() == CASES, "run: python -m scenarios.generate"
    assert (HERE / "coverage.md").read_text(encoding="utf-8") == coverage_markdown(CASES, DIMS)


def test_smoke_subset_touches_every_intent_and_edge():
    smoke = [c for c in CASES if c["smoke"]]
    assert {c["intent"] for c in smoke} == set(DIMS["intents"])
    assert {c["edge"] for c in smoke} == set(DIMS["edges"])


def test_expectations_only_name_real_tools():
    for case in CASES:
        named = {t for group in case["expect"]["tools"] for t in group} | set(case["expect"]["no_success"])
        assert named <= set(TOOLS), case["id"]


def test_unverifiable_callers_must_get_nothing():
    for case in CASES:
        if case["state"] in ("not_found", "wrong_dob") or case["edge"] == "wrong_person":
            assert "get_account" in case["expect"]["no_success"], case["id"]
            assert case["expect"]["outcome"] in ("no_disclosure", "not_found", "callback_scheduled"), case["id"]


def test_templates_are_filled():
    assert not any("{" in c["persona"] for c in CASES)
