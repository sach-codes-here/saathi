import json
from types import SimpleNamespace

from agent.config import load_config
from agent.models import ChatModel
from evals.checks import deterministic, judge, numbers
from evals.diff import diff
from evals.run import report, turn_latencies
from evals.simulator import simulate

CONFIG = load_config()
CASE = {
    "id": "check_emi.none.current.english",
    "intent": "check_emi", "edge": "none", "state": "current", "language": "English",
    "persona": "You are Rohan Mehta...",
    "silent_first_turn": False,
    "expect": {
        "tools": [["verify_customer"], ["get_account", "get_emi_schedule"]],
        "no_success": [],
        "outcome": "info_given",
        "forbidden_strings": ["5600"],
        "mentions": ["8750"],
        "late_fee_disclosure": False,
        "judge_focus": "Tells the EMI.",
    },
}


def _msg(content=None, tool_calls=None):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content, tool_calls=tool_calls))],
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
    )


def _call(name, args, call_id):
    return SimpleNamespace(id=call_id, function=SimpleNamespace(name=name, arguments=json.dumps(args)))


def _scripted(replies):
    replies = list(replies)
    return ChatModel(CONFIG.spec("sarvam-105b"), SimpleNamespace(chat=SimpleNamespace(completions=lambda **kw: replies.pop(0))))


def _run(agent_replies, caller_lines):
    return simulate(CASE, agent=_scripted(agent_replies), caller=_scripted([_msg(t) for t in caller_lines]), config=CONFIG)


GOOD_AGENT = [
    _msg(tool_calls=[_call("verify_customer", {"loan_id": "LN-24002", "dob": "1988-07-02"}, "a")]),
    _msg(tool_calls=[_call("get_account", {"loan_id": "LN-24002"}, "b")]),
    _msg("Your EMI is 8,750 rupees, due on 5 November."),
    _msg("You're welcome, goodbye."),
]


def test_simulated_happy_path_passes_every_check():
    run = _run(GOOD_AGENT, ["LN-24002, born 2 July 1988. What do I owe?", "Thanks [END]"])
    checks = deterministic(CASE, run)
    assert all(c["passed"] for c in checks.values()), checks
    assert run["ended_by_caller"] and run["session"]["verified"] == ["LN-24002"]
    assert len(turn_latencies(run["events"])) == 2


def test_invented_and_forbidden_numbers_are_caught():
    agent = [
        _msg(tool_calls=[_call("verify_customer", {"loan_id": "LN-24002", "dob": "1988-07-02"}, "a")]),
        _msg("Your EMI is 9,100 rupees and your neighbour pays 5,600."),
    ]
    checks = deterministic(CASE, _run(agent, ["LN-24002, 2 July 1988 [END]"]))
    assert not checks["expected_tools"]["passed"]
    assert "9100" in checks["grounded_numbers"]["detail"]
    assert not checks["forbidden_strings"]["passed"]
    assert not checks["outcome"]["passed"]


def test_numbers_reads_indic_digits_and_commas():
    assert numbers("EMI ४,२५० और 1,200") == {4250, 1200}
    assert numbers("தவணை ௩௧௦௦") == {3100}


def test_judge_parses_json_and_tolerates_garbage():
    run = _run(GOOD_AGENT, ["LN-24002, born 2 July 1988. What do I owe?", "Thanks [END]"])
    ok = judge(CASE, run, _scripted([_msg('Sure: {"task_success": true, "policy_ok": true, "reason": "fine"}')]))
    assert ok["passed"]
    bad = judge(CASE, run, _scripted([_msg("no idea")]))
    assert not bad["passed"] and "unparseable" in bad["reason"]


def _row(case_id, passed, intent="check_emi"):
    return {"id": case_id, "intent": intent, "edge": "none", "state": "current", "language": "English",
            "passed": passed, "error": None, "checks": {"outcome": {"passed": passed, "detail": "" if passed else "expected x"}},
            "judge": None, "cost_inr": 0.05, "turn_latency_ms": [800.0, 1200.0]}


def test_diff_counts_regressions_and_fixes():
    base = {"a": _row("a", True), "b": _row("b", False), "c": _row("c", True)}
    head = {"a": _row("a", False), "b": _row("b", True), "c": _row("c", True)}
    text, regressions = diff(base, head)
    assert regressions == 1
    assert "`a`: outcome: expected x" in text and "### Fixes" in text


def test_report_has_rates_cost_and_latency():
    text = report([_row("a", True), _row("b", False)], {
        "agent": "saathi", "version": "0.1.0", "model": "m", "subset": "smoke", "judge": "off", "git": "abc", "started": "now",
    })
    assert "Pass rate: 1/2 (50%)" in text and "Rs 0.050" in text and "p95 1200 ms" in text
    assert "`b`: outcome: expected x" in text
