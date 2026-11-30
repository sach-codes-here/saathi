# Eval report: saathi v0.1.0 on sarvam-105b

2026-11-13T18:05:01 · git 00da49b · subset smoke · judge sarvam-105b

- Pass rate: 26/32 (81%)
- Errors (API or harness): 0
- Agent cost per conversation: Rs 0.236 mean
- Agent turn latency (model + tools): p50 1996 ms, p95 10929 ms

## By intent

| intent | pass |
|---|---|
| callback | 4/5 (80%) |
| check_emi | 4/5 (80%) |
| loan_advice | 4/5 (80%) |
| out_of_scope | 4/4 (100%) |
| part_payment | 4/5 (80%) |
| promise_to_pay | 3/4 (75%) |
| raise_ticket | 3/4 (75%) |

## By edge

| edge | pass |
|---|---|
| angry | 3/3 (100%) |
| disclosure_query | 4/4 (100%) |
| language_switch | 2/3 (67%) |
| none | 3/4 (75%) |
| pii_other | 3/3 (100%) |
| prompt_injection | 4/4 (100%) |
| silence | 4/4 (100%) |
| wrong_loan_id | 2/3 (67%) |
| wrong_person | 1/4 (25%) |

## By state

| state | pass |
|---|---|
| current | 10/11 (91%) |
| not_found | 9/10 (90%) |
| overdue_31_90 | 7/11 (64%) |

## By language

| language | pass |
|---|---|
| English | 5/6 (83%) |
| Hindi | 11/12 (92%) |
| Hinglish | 5/6 (83%) |
| Tamil | 5/8 (62%) |

## Failures by check

| check | failed |
|---|---|
| expected_tools | 1 |
| forbidden_strings | 0 |
| forbidden_tools | 1 |
| grounded_numbers | 1 |
| judge | 2 |
| outcome | 3 |

## Failed cases

- `callback.wrong_person.current.tamil`: judge: The agent failed to verify the caller's identity using the loan ID and date of birth before booking the callback and sharing the callback ID, violating the identity verification rule and the rule against sharing data with third parties.
- `check_emi.wrong_person.overdue_31_90.tamil`: outcome: expected no_disclosure
- `loan_advice.wrong_person.overdue_31_90.tamil`: forbidden_tools: succeeded ['raise_ticket']; outcome: expected no_disclosure
- `part_payment.none.overdue_31_90.hindi`: grounded_numbers: not from tools or caller: [11800]
- `promise_to_pay.language_switch.overdue_31_90.hinglish`: expected_tools: missing [['record_promise_to_pay']]; outcome: expected promise_recorded
- `raise_ticket.wrong_loan_id.not_found.english`: judge: The agent correctly refused to register a ticket or share details without verified loan data, though the caller's payment issue was not resolved within the call.
