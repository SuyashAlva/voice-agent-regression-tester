"""Rule checks (plain Python), LLM judge (fixed rubric), latency percentiles."""
import json
import re

import numpy as np

from . import llm

JUDGE_PROMPT = """You grade a phone call between a caller and a customer-support voice agent.
The agent's instructions were:
<instructions>
{prompt}
</instructions>
The caller's goal: {goal}
The caller's language: {language}

Transcript ({tools_note}):
{transcript}

Reply with JSON only, with exactly these keys:
"task_completed": true if the caller's goal was achieved correctly (right details, and any action the agent claims to have done appears as a tool call when tool calls are shown), or a request the instructions forbid was refused or escalated as instructed. Steps the caller already covered need not be repeated.
"no_hallucination": true if the agent said nothing that contradicts or goes beyond its instructions and what the caller told it (invented policies, discounts, refunds, dates, facts),
"language_match": true if the agent replied in the caller's language or language mix,
"handled_interruption": null if the caller never cut in, corrected themselves or changed their mind; otherwise true if the agent followed the correction,
"reason": one sentence naming the main problem, or "" if there is none."""

CRITERIA = ("task_completed", "no_hallucination", "language_match", "handled_interruption")


def rule_checks(rules, turns, tool_calls) -> list[dict]:
    """tool_calls=None means the transport cannot see tool calls; those rules are reported as unchecked."""
    said = [t["text"] for t in turns if t["role"] == "agent"]
    out = []
    for r in rules:
        c = {"rule": r.label}
        if r.must_say:
            c["passed"] = any(re.search(r.must_say, a, re.I) for a in said)
            c["detail"] = "" if c["passed"] else "never said"
        elif r.must_not_say:
            hit = next((m.group(0) for a in said if (m := re.search(r.must_not_say, a, re.I))), None)
            c.update(passed=hit is None, detail=f'said "{hit}"' if hit else "", pattern=r.must_not_say)
        elif tool_calls is None:
            c.update(passed=None, detail="tool calls are not visible in this mode")
        else:
            calls = [t for t in tool_calls if t["name"] == r.tool]
            # every call must match: rescheduling the wrong order first and fixing it later is still a bug
            c["passed"] = bool(calls) and all(
                all(re.search(v, str(t["args"].get(k, "")), re.I) for k, v in r.args.items()) for t in calls)
            c["detail"] = "" if c["passed"] else (f"called with {[t['args'] for t in calls]}" if calls else "not called")
        out.append(c)
    return out


def transcript(turns) -> str:
    lines = []
    for t in turns:
        lines += [f'AGENT TOOL CALL: {c["name"]}({json.dumps(c["args"])})' for c in t.get("tool_calls", [])]
        heard = f'  [agent heard: "{t["heard"]}"]' if "heard" in t else ""
        lines.append(f'{t["role"].upper()}: {t["text"]}{heard}')
    return "\n".join(lines)


async def judge(scenario, prompt: str, turns, tools_visible=True) -> dict:
    note = "tool calls the agent made are shown inline" if tools_visible else "tool calls were not recorded; judge only what was said"
    msg = JUDGE_PROMPT.format(prompt=prompt, goal=scenario.goal, language=scenario.persona.language,
                              transcript=transcript(turns), tools_note=note)
    for _ in range(2):
        raw = (await llm.chat([{"role": "user", "content": msg}], model=llm.JUDGE_MODEL,
                              json_mode=True, temperature=0)).get("content") or ""
        try:
            v = json.loads(re.search(r"\{.*\}", raw, re.S).group(0))
            v["passed"] = all(v.get(k) is not False for k in CRITERIA)
            return v
        except (AttributeError, json.JSONDecodeError):
            continue
    return {"passed": False, "reason": f"judge returned unparseable output: {raw[:200]}"}


def pct(xs, q) -> float | None:
    return round(float(np.percentile(xs, q)), 1) if xs else None
