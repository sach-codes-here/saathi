"""Per-call session state, plus long-term memory per loan on disk."""

import json
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

MEMORY_DIR = Path(__file__).parent.parent / "data" / "memory"
MAX_VERIFY_ATTEMPTS = 3
# days_overdue in data/customers.json is frozen at this date; a live backend would use date.today().
DATA_AS_OF = date(2026, 10, 28)


@dataclass
class Session:
    today: date = DATA_AS_OF
    # None turns long-term memory off (evals, tests).
    memory_dir: Path | None = MEMORY_DIR
    verified: set[str] = field(default_factory=set)
    failed_verifications: dict[str, int] = field(default_factory=dict)
    promises: list[dict] = field(default_factory=list)
    tickets: list[dict] = field(default_factory=list)
    callbacks: list[dict] = field(default_factory=list)

    def next_id(self, prefix: str, items: list) -> str:
        return f"{prefix}-{len(items) + 1:04d}"


def load_memory(memory_dir: Path | None, loan_id: str) -> dict:
    if memory_dir is None:
        return {}
    path = memory_dir / f"{loan_id}.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def memory_summary(memory: dict) -> str:
    """One short paragraph the model can read; empty when nothing is known."""
    parts = []
    for promise in memory.get("promises", [])[-3:]:
        parts.append(f"promised Rs {promise['amount']} by {promise['date']} (on {promise['recorded_on']})")
    for ticket in memory.get("tickets", [])[-3:]:
        parts.append(f"ticket {ticket['ticket_id']} {ticket['category']} (on {ticket['recorded_on']})")
    if memory.get("language"):
        parts.append(f"prefers {memory['language']}")
    return "; ".join(parts)


def save_memory(session: Session, language: str | None = None) -> list[Path]:
    """Append this call's writes to each verified loan's memory file."""
    if session.memory_dir is None:
        return []
    written = []
    for loan_id in sorted(session.verified):
        memory = load_memory(session.memory_dir, loan_id)
        stamp = {"recorded_on": session.today.isoformat()}
        memory.setdefault("promises", []).extend(
            {**p, **stamp} for p in session.promises if p["loan_id"] == loan_id and not p.get("duplicate")
        )
        memory.setdefault("tickets", []).extend(
            {**t, **stamp} for t in session.tickets if t["loan_id"] == loan_id and not t.get("duplicate")
        )
        if language:
            memory["language"] = language
        session.memory_dir.mkdir(parents=True, exist_ok=True)
        path = session.memory_dir / f"{loan_id}.json"
        path.write_text(json.dumps(memory, ensure_ascii=False, indent=2), encoding="utf-8")
        written.append(path)
    return written
