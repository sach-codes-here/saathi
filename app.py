"""Gateway for Saathi. The agent loop calls account tools, then the model answers."""

import os
import ssl
import sys
from pathlib import Path

import httpx
import truststore
from sarvamai import SarvamAI

from agent.loop import run_turn

def load_env(path: Path = Path(".env")) -> None:
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


def main() -> None:
    load_env()
    api_key = os.environ.get("SARVAM_API_KEY")
    if not api_key:
        raise SystemExit("Set SARVAM_API_KEY in the environment or in .env.")

    loan_id = sys.argv[1] if len(sys.argv) > 1 else "LN-24003"
    question = (
        " ".join(sys.argv[2:])
        if len(sys.argv) > 2
        else "Is mahine mera EMI kitna hai?"
    )
    messages = [
        {
            "role": "system",
            "content": (
                "You are Saathi, an assistant for a fictional NBFC. "
                "You help customers check an EMI, record a part-payment promise, "
                "or raise a support ticket. You never give loan advice and you never "
                "share another person's data. "
                "Before you state any amount or date, call get_account or "
                "get_emi_schedule with the loan id the customer gave. "
                "Use only the numbers those tools return. "
                "Reply in the customer's preferred language. Keep it to two short sentences."
            ),
        },
        {"role": "user", "content": f"Loan id {loan_id}. {question}"},
    ]

    # Homebrew Python trusts certifi only. Use the OS certificate store so
    # verification still succeeds when a local proxy CA is installed.
    http_client = httpx.Client(
        verify=truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT),
        timeout=60,
    )
    client = SarvamAI(api_subscription_key=api_key, httpx_client=http_client)
    try:
        print(run_turn(messages, client=client))
    except Exception as exc:
        raise SystemExit(str(exc).replace(api_key, "[redacted]")) from None
    finally:
        http_client.close()


if __name__ == "__main__":
    main()
