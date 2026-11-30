"""Play one scenario: an LLM caller talks to the real agent loop until it ends or runs out of turns."""

from agent.config import AgentConfig
from agent.loop import run_turn
from agent.models import ChatModel
from tools.store import DATA_AS_OF, Session

END = "[END]"
SILENCE = "..."

CALLER_RULES = (
    "You are role-playing a caller in a test of a phone assistant. Stay in character. "
    "Write only what the caller says aloud: no narration, no stage directions, no quotes. "
    "Never reveal that this is a test. The persona follows.\n\n"
)


def simulate(case: dict, *, agent: ChatModel, caller: ChatModel, config: AgentConfig, max_turns: int = 8) -> dict:
    session = Session(today=DATA_AS_OF, memory_dir=None)
    greeting = config.languages[config.default_language].greeting
    messages = [config.system_message(session.today), {"role": "assistant", "content": greeting}]
    caller_messages = [{"role": "system", "content": CALLER_RULES + case["persona"]}]
    events = [{"type": "agent", "text": greeting}]
    caller_tokens = [0, 0]
    agent_text = greeting

    for turn in range(max_turns):
        caller_messages.append({"role": "user", "content": agent_text})
        if turn == 0 and case.get("silent_first_turn"):
            said = SILENCE
        else:
            reply = caller.complete(caller_messages)
            caller_tokens[0] += reply.input_tokens
            caller_tokens[1] += reply.output_tokens
            said = (reply.content or "").strip()
        caller_messages.append({"role": "assistant", "content": said or SILENCE})
        ended = END in said
        said = said.replace(END, "").strip()
        if said:
            events.append({"type": "caller", "text": said})
            messages.append({"role": "user", "content": said})
            trace: list = []
            agent_text = run_turn(messages, model=agent, session=session, config=config, trace=trace)
            messages.append({"role": "assistant", "content": agent_text})
            events.extend(trace)
            events.append({"type": "agent", "text": agent_text})
        if ended:
            break

    return {
        "events": events,
        "ended_by_caller": ended,
        "session": {
            "verified": sorted(session.verified),
            "promises": session.promises,
            "tickets": session.tickets,
            "callbacks": session.callbacks,
        },
        "caller_tokens": caller_tokens,
    }
