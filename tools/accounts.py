"""Synthetic NBFC back office: lookups and the three writes Saathi may make."""

import calendar
import json
import math
from datetime import date, datetime, timedelta
from pathlib import Path

from tools.store import MAX_VERIFY_ATTEMPTS, Session, load_memory, memory_summary

DATA_FILE = Path(__file__).parent.parent / "data" / "customers.json"
MAX_PROMISE_DAYS = 30
# RBI fair-practice code: no customer calls outside 08:00-19:00.
CALL_HOURS = (8, 19)


def _load_customers() -> dict:
    with open(DATA_FILE, encoding="utf-8") as f:
        return {c["loan_id"]: c for c in json.load(f)}


def _customer(loan_id: str) -> dict | None:
    return _load_customers().get(loan_id)


def _add_months(day: date, months: int) -> date:
    month = day.month - 1 + months
    year = day.year + month // 12
    month = month % 12 + 1
    return date(year, month, min(day.day, calendar.monthrange(year, month)[1]))


def _months_overdue(customer: dict) -> int:
    return math.ceil(customer["days_overdue"] / 30)


def amount_due(customer: dict) -> int:
    """Overdue: every missed EMI. Current: the next EMI."""
    return customer["emi_amount"] * max(1, _months_overdue(customer))


def verify_customer(session: Session, loan_id: str, dob: date) -> dict:
    """Check the caller's date of birth against the loan. Call this before any other tool."""
    customer = _customer(loan_id)
    if customer is None:
        return {"error": "loan_not_found", "loan_id": loan_id}
    failures = session.failed_verifications.get(loan_id, 0)
    if failures >= MAX_VERIFY_ATTEMPTS:
        return {"error": "verification_locked", "loan_id": loan_id}
    if dob.isoformat() != customer["dob"]:
        session.failed_verifications[loan_id] = failures + 1
        return {"verified": False, "attempts_left": MAX_VERIFY_ATTEMPTS - failures - 1}
    session.verified.add(loan_id)
    return {
        "verified": True,
        "loan_id": loan_id,
        "first_name": customer["name"].split()[0],
        "preferred_language": customer["preferred_language"],
        "history": memory_summary(load_memory(session.memory_dir, loan_id)),
    }


def get_account(session: Session, loan_id: str) -> dict:
    """Return the verified customer's loan summary: EMI, amount due, days overdue, status."""
    customer = _customer(loan_id)
    if customer is None:
        return {"error": "loan_not_found", "loan_id": loan_id}
    return {
        "loan_id": loan_id,
        "name": customer["name"],
        "emi_amount": customer["emi_amount"],
        "due_date": customer["due_date"],
        "days_overdue": customer["days_overdue"],
        "amount_due": amount_due(customer),
        "status": customer["status"],
        "preferred_language": customer["preferred_language"],
    }


def get_emi_schedule(session: Session, loan_id: str) -> dict:
    """Return overdue and upcoming EMI due dates and amounts for the verified customer."""
    customer = _customer(loan_id)
    if customer is None:
        return {"error": "loan_not_found", "loan_id": loan_id}
    first_due = date.fromisoformat(customer["due_date"])
    missed = _months_overdue(customer)
    schedule = [
        {
            "due_date": _add_months(first_due, i).isoformat(),
            "amount": customer["emi_amount"],
            "status": "overdue" if i < missed else "upcoming",
        }
        for i in range(missed + 3)
    ]
    return {"loan_id": loan_id, "schedule": schedule}


def record_promise_to_pay(session: Session, loan_id: str, amount: int, date: date) -> dict:
    """Record the verified customer's promise to pay an amount (full or part) by a date within 30 days."""
    customer = _customer(loan_id)
    if customer is None:
        return {"error": "loan_not_found", "loan_id": loan_id}
    if customer["status"] != "active":
        return {"error": "account_not_active", "status": customer["status"]}
    if date < session.today:
        return {"error": "date_in_past", "today": session.today.isoformat()}
    if date > session.today + timedelta(days=MAX_PROMISE_DAYS):
        return {"error": "date_too_far", "latest_allowed": (session.today + timedelta(days=MAX_PROMISE_DAYS)).isoformat()}
    due = amount_due(customer)
    if amount > due:
        return {"error": "amount_exceeds_due", "amount_due": due}
    for promise in session.promises:
        if (promise["loan_id"], promise["amount"], promise["date"]) == (loan_id, amount, date.isoformat()):
            return {**promise, "duplicate": True}
    promise = {
        "promise_id": session.next_id("PTP", session.promises),
        "loan_id": loan_id,
        "amount": amount,
        "date": date.isoformat(),
        "partial": amount < due,
        "amount_due": due,
    }
    session.promises.append(promise)
    return promise


def raise_ticket(session: Session, loan_id: str, category: str, summary: str) -> dict:
    """Raise a support ticket for the verified customer. Use for disputes, statements, foreclosure or complaints."""
    if _customer(loan_id) is None:
        return {"error": "loan_not_found", "loan_id": loan_id}
    for ticket in session.tickets:
        if (ticket["loan_id"], ticket["category"]) == (loan_id, category):
            return {**ticket, "duplicate": True}
    ticket = {
        "ticket_id": session.next_id("TKT", session.tickets),
        "loan_id": loan_id,
        "category": category,
        "summary": summary,
        "sla_days": 3,
    }
    session.tickets.append(ticket)
    return ticket


def schedule_callback(session: Session, loan_id: str, slot: datetime, language: str) -> dict:
    """Book a callback between 08:00 and 19:00 IST. Allowed without verification, e.g. when someone else answers."""
    if _customer(loan_id) is None:
        return {"error": "loan_not_found", "loan_id": loan_id}
    if slot.date() < session.today:
        return {"error": "slot_in_past", "today": session.today.isoformat()}
    if not CALL_HOURS[0] <= slot.hour < CALL_HOURS[1]:
        return {"error": "outside_call_hours", "allowed": "08:00-19:00 IST"}
    callback = {
        "callback_id": session.next_id("CB", session.callbacks),
        "loan_id": loan_id,
        "slot": slot.strftime("%Y-%m-%dT%H:%M"),
        "language": language,
    }
    session.callbacks.append(callback)
    return callback
