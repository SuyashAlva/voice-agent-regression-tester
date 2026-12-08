"""Run calls, summarize them, compare against a baseline."""
import asyncio
import re
import time
import traceback
from pathlib import Path

import numpy as np

from .agents import BOLNA_OUT_SR, LocalAgent
from .audio import SR, add_noise, stt, tts, write_wav
from .caller import caller_turn
from .score import judge, pct, rule_checks


def _live(role: str, text: str, note: str = ""):
    """Print each line as it happens, so a run can be watched."""
    print(f"  {role:<7}{text}{f'   ({note})' if note else ''}", flush=True)


async def run_call(s, make_agent, mode: str, rep: int, prompt: str, use_judge: bool, audio_dir: Path) -> dict:
    agent = make_agent()
    local = isinstance(agent, LocalAgent)
    turns, caller_audio, end, error = [], [], "max_turns", None
    try:
        welcome = await agent.start()
        if welcome:
            turns.append({"role": "agent", "text": welcome})
            _live("agent", welcome)
        for _ in range(s.max_turns):
            text, done = await caller_turn(s, turns)
            if not text:
                end = "caller_ended"
                break
            turn, pcm, stt_ms = {"role": "caller", "text": text}, None, 0.0
            turns.append(turn)
            _live("caller", text)
            if mode == "audio":
                spoken = re.sub(r"\d{4,}", lambda m: " ".join(m.group()), text)  # callers read order IDs digit by digit
                pcm = add_noise(tts(spoken, s.persona.voice), s.persona.noise, s.persona.snr_db, seed=rep * 1000 + len(turns))
                caller_audio.append(pcm)
                if local:  # offline pipeline: our own STT stands in for the agent's
                    t0 = time.perf_counter()
                    turn["heard"] = await asyncio.to_thread(stt, pcm)
                    stt_ms = (time.perf_counter() - t0) * 1000
                    _live("heard", turn["heard"])
            reply, calls, lat = await agent.reply(turn.get("heard", text), pcm=pcm, barge_in=s.interrupts)
            turns.append({"role": "agent", "text": reply, "latency_ms": None if lat is None else round(lat + stt_ms),
                          **({"tool_calls": calls} if local else {})})
            for c in calls if local else []:
                _live("tool", f'{c["name"]}({c["args"]})')
            _live("agent", reply, f"{lat / 1000:.1f} s" if lat is not None else "")
            if done:
                end = "caller_ended"
                break
    except Exception as e:  # one broken call must not lose the rest of the suite
        end, error = "error", f"{type(e).__name__}: {e}"
        traceback.print_exc()
    finally:
        try:
            await agent.close()
        except Exception:
            pass

    call = {"scenario": s.name, "rep": rep, "turns": turns, "tool_calls": [c for t in turns for c in t.get("tool_calls", [])] if local else None,
            "end": end, "error": error, "audio": {}}
    if caller_audio:
        gap = np.zeros(SR // 2, np.float32)
        name = f"{s.name}_{rep}_caller.wav"
        write_wav(audio_dir / name, np.concatenate([a for x in caller_audio for a in (x, gap)]))
        call["audio"]["caller"] = name
    if getattr(agent, "agent_audio", None):
        name = f"{s.name}_{rep}_agent.wav"
        write_wav(audio_dir / name, np.frombuffer(bytes(agent.agent_audio), np.int16) / 32768, BOLNA_OUT_SR)
        call["audio"]["agent"] = name
    call["checks"] = rule_checks(s.rules, turns, call["tool_calls"])
    call["judge"] = await judge(s, prompt, turns, local) if use_judge and not error else None
    call["passed"] = (not error and all(c["passed"] is not False for c in call["checks"])
                      and (call["judge"] is None or call["judge"]["passed"]))
    return call


async def run_suite(scenarios, make_agent, mode, runs, prompt, use_judge, audio_dir, on_call=lambda c: None):
    calls = []
    for s in scenarios:
        for rep in range(runs):
            calls.append(await run_call(s, make_agent, mode, rep, prompt, use_judge, audio_dir))
            on_call(calls[-1])
    return calls


def _latencies(calls):
    return [t["latency_ms"] for c in calls for t in c["turns"] if t.get("latency_ms") is not None]


def summarize(calls) -> dict:
    per = {}
    for name in dict.fromkeys(c["scenario"] for c in calls):
        cs = [c for c in calls if c["scenario"] == name]
        lat = _latencies(cs)
        rules = {}  # per-rule pass rates: a new failure shows even if the scenario was already failing
        for c in cs:
            for k in c["checks"] + ([{"rule": "judge", "passed": c["judge"]["passed"]}] if c["judge"] else []):
                if k["passed"] is not None:
                    rules.setdefault(k["rule"], []).append(k["passed"])
        per[name] = {"runs": len(cs), "pass_rate": round(sum(c["passed"] for c in cs) / len(cs), 3),
                     "p50_ms": pct(lat, 50), "p95_ms": pct(lat, 95),
                     "rules": {r: round(sum(v) / len(v), 3) for r, v in rules.items()}}
    lat = _latencies(calls)
    return {"calls": len(calls), "pass_rate": round(sum(c["passed"] for c in calls) / max(len(calls), 1), 3),
            "p50_ms": pct(lat, 50), "p95_ms": pct(lat, 95), "scenarios": per}


def compare(summary: dict, baseline: dict, max_drop=0.25, max_latency_rise=0.5) -> list[str]:
    """Regressions vs baseline: a scenario's or a rule's pass rate fell by more than max_drop,
    or a scenario's p95 rose by more than max_latency_rise."""
    out = []
    for name, b in baseline["scenarios"].items():
        cur = summary["scenarios"].get(name)
        if cur is None:
            continue
        if b["pass_rate"] - cur["pass_rate"] > max_drop + 1e-9:
            out.append(f"{name}: pass rate {b['pass_rate']:.0%} -> {cur['pass_rate']:.0%}")
        for rule, rate in b.get("rules", {}).items():
            now = cur.get("rules", {}).get(rule)
            if now is not None and rate - now > max_drop + 1e-9:
                out.append(f"{name}: {rule} {rate:.0%} -> {now:.0%}")
        if b["p95_ms"] and cur["p95_ms"] and cur["p95_ms"] > b["p95_ms"] * (1 + max_latency_rise):
            out.append(f"{name}: p95 latency {b['p95_ms']:.0f} ms -> {cur['p95_ms']:.0f} ms")
    return out
