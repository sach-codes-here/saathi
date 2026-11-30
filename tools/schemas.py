"""Argument models for every tool. The JSON schema the model sees comes from these."""

import datetime as dt
import unicodedata
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

Language = Literal["Hindi", "English", "Tamil"]
TicketCategory = Literal[
    "payment_not_reflected",
    "statement_request",
    "foreclosure_request",
    "agent_complaint",
    "other",
]


class _Args(BaseModel):
    model_config = ConfigDict(extra="forbid")


class LoanArgs(_Args):
    loan_id: str = Field(description="Customer loan id, for example LN-24001")

    @field_validator("loan_id")
    @classmethod
    def _canonical(cls, value: str) -> str:
        # Speech-to-text mangles the prefix ("EDLN 24001", "एलएन २४००१"); the five digits survive.
        digits = "".join(str(unicodedata.decimal(c)) for c in value if unicodedata.decimal(c, None) is not None)
        return f"LN-{digits}" if len(digits) == 5 else value.strip().upper()


class VerifyCustomerArgs(LoanArgs):
    dob: dt.date = Field(description="Date of birth the caller said, in any words or language, converted by you to YYYY-MM-DD. Never ask the caller for this format.")


class PromiseToPayArgs(LoanArgs):
    amount: int = Field(gt=0, description="Amount in rupees the customer promises to pay")
    date: dt.date = Field(description="Date the customer will pay, as YYYY-MM-DD")


class RaiseTicketArgs(LoanArgs):
    category: TicketCategory
    summary: str = Field(min_length=5, max_length=500, description="One line on the issue, in English")


class ScheduleCallbackArgs(LoanArgs):
    slot: dt.datetime = Field(description="Callback time in IST, as YYYY-MM-DDTHH:MM")
    language: Language = Field(description="Language the callback should be in")
