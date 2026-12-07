"""An LLM that plays the caller, one turn at a time."""
from . import llm
from .spec import Scenario

PROMPT = """You are role-playing a caller on a phone call with a customer-support voice agent. Stay in character; never mention that you are an AI.
Who you are: {name}. Mood: {mood}.
Language: {language}. Write it the way people type it, in Latin script.
Your goal: {goal}
How you behave: {behaviours}
Speak like a real caller: one or two short sentences per turn, no stage directions, no emojis, no narration.
When your goal is done, or you give up, say a short goodbye and end that message with [END]."""


async def caller_turn(s: Scenario, turns: list[dict]) -> tuple[str, bool]:
    """Next caller line given the call so far. Returns (text, caller_is_done)."""
    p = s.persona
    system = PROMPT.format(name=p.name, mood=p.mood, language=p.language, goal=s.goal,
                           behaviours="; ".join(s.behaviours) or "nothing unusual")
    # From the caller model's point of view the agent is the "user".
    msgs = [{"role": "system", "content": system}]
    msgs += [{"role": "assistant" if t["role"] == "caller" else "user", "content": t["text"]} for t in turns]
    if len(msgs) == 1:
        msgs.append({"role": "user", "content": "(The call connects. Nobody has spoken yet.)"})
    text = (await llm.chat(msgs, temperature=0.9)).get("content") or ""
    return text.replace("[END]", "").strip(), "[END]" in text
