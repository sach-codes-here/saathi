import json
from pathlib import Path

DATA_FILE = Path(__file__).parent.parent / "data" / "customers.json"


def _load_customers() -> dict:
    with open(DATA_FILE, encoding="utf-8") as f:
        return {c["loan_id"]: c for c in json.load(f)}


def get_account(loan_id: str) -> dict:
    """Return the customer's loan summary, or an error the agent can read."""
    customer = _load_customers().get(loan_id)
    if customer is None:
        return {"error": "loan_not_found", "loan_id": loan_id}
    return {
        "loan_id": loan_id,
        "name": customer["name"],
        "emi_amount": customer["emi_amount"],
        "days_overdue": customer["days_overdue"],
        "preferred_language": customer["preferred_language"],
    }


def get_emi_schedule(loan_id: str) -> dict:
    """Return upcoming EMI due dates and amounts."""
    customer = _load_customers().get(loan_id)
    if customer is None:
        return {"error": "loan_not_found", "loan_id": loan_id}
    schedule = customer.get("emi_schedule")
    if not schedule:
        schedule = [
            {
                "due_date": customer["due_date"],
                "amount": customer["emi_amount"],
                "days_overdue": customer["days_overdue"],
            }
        ]
    return {"loan_id": loan_id, "schedule": schedule}