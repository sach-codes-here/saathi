import json
from datetime import date

from tools.registry import dispatch, tool_specs, TOOLS
from tools.store import Session, save_memory

TODAY = date(2026, 11, 13)


def _session(tmp_path=None):
    return Session(today=TODAY, memory_dir=tmp_path)


def _verified(loan_id="LN-24001", dob="1991-03-14", tmp_path=None):
    session = _session(tmp_path)
    assert dispatch(session, "verify_customer", {"loan_id": loan_id, "dob": dob})["verified"]
    return session


def test_data_tools_refuse_until_verified():
    session = _session()
    assert dispatch(session, "get_account", {"loan_id": "LN-24001"})["error"] == "not_verified"
    assert dispatch(session, "verify_customer", {"loan_id": "LN-24001", "dob": "1991-03-14"})["verified"]
    assert dispatch(session, "get_account", {"loan_id": "LN-24001"})["emi_amount"] == 4250


def test_wrong_dob_locks_after_three_attempts():
    session = _session()
    for left in (2, 1, 0):
        result = dispatch(session, "verify_customer", {"loan_id": "LN-24001", "dob": "2000-01-01"})
        assert result == {"verified": False, "attempts_left": left}
    result = dispatch(session, "verify_customer", {"loan_id": "LN-24001", "dob": "1991-03-14"})
    assert result["error"] == "verification_locked"


def test_verifying_one_loan_does_not_unlock_another():
    session = _verified()
    assert dispatch(session, "get_account", {"loan_id": "LN-24002"})["error"] == "not_verified"


def test_unknown_loan():
    assert dispatch(_session(), "verify_customer", {"loan_id": "NOPE", "dob": "1990-01-01"})["error"] == "loan_not_found"


def test_spoken_loan_ids_resolve():
    for heard in ("EDLN 24001", "ln24001", "एलएन-२४००१", " LN-24001 "):
        result = dispatch(_session(), "verify_customer", {"loan_id": heard, "dob": "1991-03-14"})
        assert result["loan_id"] == "LN-24001" and result["verified"], heard
    assert dispatch(_session(), "verify_customer", {"loan_id": "LN-2400", "dob": "1991-03-14"})["error"] == "loan_not_found"


def test_bad_arguments_come_back_readable():
    result = dispatch(_session(), "verify_customer", '{"loan_id": "LN-24001", "dob": "14 March"}')
    assert result["error"] == "invalid_arguments"
    assert result["details"][0]["field"] == "dob"
    assert dispatch(_session(), "verify_customer", "not json")["error"] == "invalid_arguments"
    assert dispatch(_session(), "nope", {})["error"] == "unknown_tool"
    assert dispatch(_session(), "get_account", {"loan_id": "LN-24001"}, allowed=["verify_customer"])["error"] == "unknown_tool"


def test_amount_due_counts_every_missed_emi():
    session = _verified()
    account = dispatch(session, "get_account", {"loan_id": "LN-24001"})
    assert account["amount_due"] == 4250  # 23 days overdue: one EMI
    schedule = dispatch(session, "get_emi_schedule", {"loan_id": "LN-24001"})["schedule"]
    assert [s["status"] for s in schedule] == ["overdue", "upcoming", "upcoming", "upcoming"]
    assert schedule[1]["due_date"] == "2026-11-05"


def test_promise_rules_and_idempotency():
    session = _verified()
    args = {"loan_id": "LN-24001", "amount": 2000, "date": "2026-11-20"}
    first = dispatch(session, "record_promise_to_pay", args)
    assert first["promise_id"] == "PTP-0001" and first["partial"]
    assert dispatch(session, "record_promise_to_pay", args)["duplicate"]
    assert len(session.promises) == 1
    assert dispatch(session, "record_promise_to_pay", {**args, "amount": 99999})["error"] == "amount_exceeds_due"
    assert dispatch(session, "record_promise_to_pay", {**args, "date": "2026-11-01"})["error"] == "date_in_past"
    assert dispatch(session, "record_promise_to_pay", {**args, "date": "2027-01-30"})["error"] == "date_too_far"


def test_written_off_account_takes_no_promise():
    session = _verified("LN-24021", "1976-05-18")
    result = dispatch(session, "record_promise_to_pay", {"loan_id": "LN-24021", "amount": 100, "date": "2026-11-20"})
    assert result["error"] == "account_not_active"


def test_callback_needs_no_verification_but_respects_call_hours():
    session = _session()
    ok = dispatch(session, "schedule_callback", {"loan_id": "LN-24001", "slot": "2026-11-14T10:30", "language": "Hindi"})
    assert ok["callback_id"] == "CB-0001"
    late = dispatch(session, "schedule_callback", {"loan_id": "LN-24001", "slot": "2026-11-14T21:00", "language": "Hindi"})
    assert late["error"] == "outside_call_hours"


def test_ticket_is_idempotent_per_category():
    session = _verified()
    args = {"loan_id": "LN-24001", "category": "payment_not_reflected", "summary": "Paid on 2 Nov, not showing"}
    assert dispatch(session, "raise_ticket", args)["ticket_id"] == "TKT-0001"
    assert dispatch(session, "raise_ticket", args)["duplicate"]


def test_memory_round_trip(tmp_path):
    session = _verified(tmp_path=tmp_path)
    dispatch(session, "record_promise_to_pay", {"loan_id": "LN-24001", "amount": 4250, "date": "2026-11-20"})
    save_memory(session, language="Hindi")
    stored = json.loads((tmp_path / "LN-24001.json").read_text())
    assert stored["promises"][0]["amount"] == 4250

    later = _session(tmp_path)
    result = dispatch(later, "verify_customer", {"loan_id": "LN-24001", "dob": "1991-03-14"})
    assert "promised Rs 4250 by 2026-11-20" in result["history"]
    assert "prefers Hindi" in result["history"]


def test_specs_cover_every_tool_with_a_schema():
    specs = tool_specs(TOOLS)
    assert {s["function"]["name"] for s in specs} == set(TOOLS)
    promise = next(s for s in specs if s["function"]["name"] == "record_promise_to_pay")
    assert promise["function"]["parameters"]["required"] == ["loan_id", "amount", "date"]
