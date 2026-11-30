"""Text chat with Saathi in the terminal: same agent, tools and memory as the phone line.

    python app.py [--agent agents/saathi.yaml] [--model sarvam-105b] [--language English]
"""

import argparse

from agent.config import DEFAULT_AGENT, load_config
from agent.env import http_client, load_env, redact
from agent.loop import run_turn
from agent.models import make_model
from tools.store import Session, save_memory


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--agent", default=DEFAULT_AGENT)
    parser.add_argument("--model", help="key under models: in the agent YAML")
    parser.add_argument("--language", help="greeting language (default from the YAML)")
    parser.add_argument("--trace", action="store_true", help="print tool calls and token use")
    args = parser.parse_args()

    load_env()
    config = load_config(args.agent)
    language = args.language or config.default_language
    session = Session()
    client = http_client()
    try:
        model = make_model(config.spec(args.model), client)
        messages = [config.system_message(session.today)]
        greeting = config.languages[language].greeting
        messages.append({"role": "assistant", "content": greeting})
        print(f"[{config.name} v{config.version} on {model.name}]")
        print("Saathi:", greeting)
        while True:
            try:
                text = input("You: ").strip()
            except EOFError:
                break
            if not text:
                break
            messages.append({"role": "user", "content": text})
            trace = []
            reply = run_turn(messages, model=model, session=session, config=config, trace=trace)
            messages.append({"role": "assistant", "content": reply})
            if args.trace:
                for event in trace:
                    print("  ", event)
            print("Saathi:", reply)
    except (KeyboardInterrupt, EOFError):
        pass
    except Exception as exc:
        raise SystemExit(redact(str(exc))) from None
    finally:
        save_memory(session)
        client.close()


if __name__ == "__main__":
    main()
