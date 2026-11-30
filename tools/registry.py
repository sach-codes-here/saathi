"""Tool registry: one dispatch path shared by the text loop and the voice bot."""

import json
from dataclasses import dataclass
from typing import Callable

from pydantic import BaseModel, ValidationError

from tools import accounts
from tools.schemas import (
    LoanArgs,
    PromiseToPayArgs,
    RaiseTicketArgs,
    ScheduleCallbackArgs,
    VerifyCustomerArgs,
)
from tools.store import Session


@dataclass(frozen=True)
class Tool:
    fn: Callable
    args: type[BaseModel]
    requires_verification: bool = True

    @property
    def description(self) -> str:
        return self.fn.__doc__.strip()


TOOLS = {
    "verify_customer": Tool(accounts.verify_customer, VerifyCustomerArgs, requires_verification=False),
    "get_account": Tool(accounts.get_account, LoanArgs),
    "get_emi_schedule": Tool(accounts.get_emi_schedule, LoanArgs),
    "record_promise_to_pay": Tool(accounts.record_promise_to_pay, PromiseToPayArgs),
    "raise_ticket": Tool(accounts.raise_ticket, RaiseTicketArgs),
    "schedule_callback": Tool(accounts.schedule_callback, ScheduleCallbackArgs, requires_verification=False),
}


def parameters_schema(tool: Tool) -> dict:
    return tool.args.model_json_schema()


def tool_specs(names) -> list[dict]:
    """OpenAI-style function specs for the named tools."""
    return [
        {
            "type": "function",
            "function": {
                "name": name,
                "description": TOOLS[name].description,
                "parameters": parameters_schema(TOOLS[name]),
            },
        }
        for name in names
    ]


def dispatch(session: Session, name: str, arguments, allowed=None) -> dict:
    """Validate, gate on verification, run. Every failure is a dict the model can read."""
    tool = TOOLS.get(name)
    if tool is None or (allowed is not None and name not in allowed):
        return {"error": "unknown_tool", "name": name}
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments or "{}")
        except json.JSONDecodeError:
            return {"error": "invalid_arguments", "details": "arguments were not valid JSON"}
    if not isinstance(arguments, dict):
        return {"error": "invalid_arguments", "details": "arguments must be a JSON object"}
    try:
        args = tool.args.model_validate(arguments)
    except ValidationError as exc:
        details = [{"field": ".".join(map(str, e["loc"])), "problem": e["msg"]} for e in exc.errors()]
        return {"error": "invalid_arguments", "details": details}
    if tool.requires_verification and args.loan_id not in session.verified:
        return {"error": "not_verified", "hint": "ask for the date of birth and call verify_customer first"}
    return tool.fn(session, **dict(args))
