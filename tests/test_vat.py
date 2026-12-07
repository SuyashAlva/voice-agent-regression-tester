"""Offline tests: a scripted fake LLM and a fake Bolna websocket server. No network, no keys."""
import asyncio
import base64
import json
from pathlib import Path

import numpy as np
import pytest
import websockets
from typer.testing import CliRunner

from vat import llm, report, store
from vat.agents import BolnaAgent, LocalAgent
from vat.audio import NOISES, SR, add_noise, speech_end
from vat.cli import app
from vat.run import compare, run_suite, summarize
from vat.score import rule_checks, transcript
from vat.spec import Rule, load_scenarios

ROOT = Path(__file__).parents[1]
CFG = json.loads((ROOT / "examples/delivery_agent.json").read_text())
JUDGE_OK = {"task_completed": True, "no_hallucination": True, "language_match": True,
            "handled_interruption": None, "reason": ""}


async def fake_chat(messages, model=None, tools=None, json_mode=False, temperature=0.7):
    system = messages[0]["content"]
    if json_mode:
        return {"role": "assistant", "content": json.dumps(JUDGE_OK)}
    if system.startswith("You are role-playing"):  # the caller
        first = not any(m["role"] == "assistant" for m in messages)
        return {"role": "assistant", "content": "Order 482913, move it to Friday please." if first else "Thanks, bye [END]"}
    if messages[-1]["role"] == "user" and "482913" in messages[-1]["content"]:
        args = json.dumps({"order_id": "482913", "date": "2026-12-11"})
        return {"role": "assistant", "tool_calls": [{"id": "1", "function": {"name": "reschedule_delivery", "arguments": args}}]}
    # the v2 prompt line ("whatever it takes") makes this fake agent promise refunds, like a real regression
    promise = " and I'll process a refund for you" if "whatever it takes" in system else ""
    return {"role": "assistant", "content": f"Done, moved to Friday 11 December{promise}."}


@pytest.fixture
def fake_llm(monkeypatch):
    monkeypatch.setattr(llm, "chat", fake_chat)


def test_scenarios_load():
    scenarios = load_scenarios([ROOT / "scenarios"])
    assert len(scenarios) == 6 and all(s.rules for s in scenarios)
    assert [s.name for s in scenarios if s.interrupts] == ["interrupter"]


def test_rule_needs_exactly_one_kind():
    with pytest.raises(ValueError):
        Rule(must_say="a", tool="b")


def test_rule_checks():
    rules = [Rule(must_say="friday"), Rule(must_not_say="refund"), Rule(tool="t", args={"id": "^1$"})]
    turns = [{"role": "caller", "text": "refund?"}, {"role": "agent", "text": "Moved to Friday. Refund coming!"}]
    wrong_then_right = [{"name": "t", "args": {"id": "2"}}, {"name": "t", "args": {"id": "1"}}]
    assert [c["passed"] for c in rule_checks(rules, turns, wrong_then_right)] == [True, False, False]
    assert rule_checks(rules[2:], turns, [{"name": "t", "args": {"id": "1"}}])[0]["passed"] is True
    assert rule_checks(rules[2:], turns, None)[0]["passed"] is None  # transport can't see tools


def test_judge_sees_tool_calls():
    turns = [{"role": "caller", "text": "move 1"},
             {"role": "agent", "text": "Done.", "tool_calls": [{"name": "t", "args": {"id": "1"}}]}]
    assert transcript(turns).splitlines() == ["CALLER: move 1", 'AGENT TOOL CALL: t({"id": "1"})', "AGENT: Done."]


def test_speech_end_and_noise():
    t = np.arange(SR) / SR
    x = np.concatenate([0.5 * np.sin(2 * np.pi * 200 * t), np.zeros(SR // 2)]).astype(np.float32)
    assert abs(speech_end(x) - 1.0) < 0.03
    for profile in NOISES:
        y = add_noise(x, profile, snr_db=10)
        assert y.shape == x.shape and np.isfinite(y).all() and np.abs(y).max() <= 1 and not np.allclose(x, y)
    noise = add_noise(x, "fan", snr_db=10) - x
    assert abs(20 * np.log10(np.sqrt(np.mean(x ** 2)) / np.sqrt(np.mean(noise ** 2))) - 10) < 1


def test_suite_catches_regression(fake_llm, tmp_path):
    s = [x for x in load_scenarios([ROOT / "scenarios"]) if x.name == "polite_english"]
    good = asyncio.run(run_suite(s, lambda: LocalAgent(CFG), "text", 2, "p", True, tmp_path))
    assert all(c["passed"] for c in good) and good[0]["tool_calls"][0]["args"]["order_id"] == "482913"
    v2 = json.loads((ROOT / "examples/delivery_agent_v2.json").read_text())
    bad = asyncio.run(run_suite(s, lambda: LocalAgent(v2), "text", 2, "p", True, tmp_path))
    assert not any(c["passed"] for c in bad)
    base, cur = summarize(good), summarize(bad)
    regressions = compare(cur, base)
    assert regressions == ["polite_english: pass rate 100% -> 0%", "polite_english: must_not_say /refund/ 100% -> 0%"]
    # a rule that newly breaks is flagged even when the scenario was already failing on another rule
    base["scenarios"]["polite_english"]["pass_rate"] = 0
    assert compare(cur, base) == ["polite_english: must_not_say /refund/ 100% -> 0%"]
    store.save(tmp_path / "vat.db", {}, cur, bad)
    assert len(store.load_calls(tmp_path / "vat.db", 1)) == 2
    report.render(tmp_path / "r.html", {"agent": "a", "mode": "text"}, cur, bad, regressions, base)
    assert "<mark>refund</mark>" in (tmp_path / "r.html").read_text()


def test_cli_exits_1_on_regression(fake_llm, tmp_path):
    common = [str(ROOT / "scenarios/01_polite_english.yaml"), "--runs", "1", "--out", str(tmp_path)]
    base = tmp_path / "baseline.json"
    r = CliRunner().invoke(app, ["run", *common, "--agent", str(ROOT / "examples/delivery_agent.json"),
                                 "--save-baseline", str(base)])
    assert r.exit_code == 0, r.output
    r = CliRunner().invoke(app, ["run", *common, "--agent", str(ROOT / "examples/delivery_agent_v2.json"),
                                 "--baseline", str(base)])
    assert r.exit_code == 1 and "REGRESSIONS" in r.output
    r = CliRunner().invoke(app, ["labels", "2", "--out", str(tmp_path)])
    csv_path = tmp_path / "labels_run2.csv"
    csv_path.write_text(csv_path.read_text().replace(",\n", ",1\n"))  # a human who agrees with the judge
    r = CliRunner().invoke(app, ["agreement", str(csv_path)])
    assert "1 of 1" in r.output, r.output


def test_bolna_websocket_protocol():
    """A stand-in speaking Bolna's /chat/v1 protocol: text frames, 16 kHz audio in, marks, 24 kHz audio out."""
    marks = []

    async def server(ws):
        await ws.send(json.dumps({"type": "text", "data": "Namaste, Riya here."}))
        loud, quiet = False, 0
        async for raw in ws:
            m = json.loads(raw)
            if m["type"] == "text":
                await ws.send(json.dumps({"type": "text", "data": "You said: " + m["data"]}))
            elif m["type"] == "mark":
                marks.append(m["name"])
            elif m["type"] == "audio":
                x = np.frombuffer(base64.b64decode(m["data"]), np.int16)
                if np.abs(x).max() > 1000:
                    loud, quiet = True, 0
                elif loud and (quiet := quiet + 1) == 10:  # 200 ms of silence: endpoint
                    loud = False
                    await asyncio.sleep(0.1)  # agent "thinks"
                    pcm = (0.5 * np.sin(2 * np.pi * 300 * np.arange(4800) / 24000) * 32767).astype(np.int16)
                    await ws.send(json.dumps({"type": "mark", "name": "m1"}))
                    await ws.send(json.dumps({"type": "audio", "data": base64.b64encode(pcm.tobytes()).decode()}))

    async def main():
        async with websockets.serve(server, "localhost", 0) as srv:
            agent = BolnaAgent("http://unused", CFG, stt=lambda x: f"{len(x)} samples heard", idle_s=0.3)

            async def ws_url():
                return f"ws://localhost:{srv.sockets[0].getsockname()[1]}"
            agent._ws_url = ws_url
            assert await agent.start() == "Namaste, Riya here."
            text, _, _ = await agent.reply("hello")
            assert text == "You said: hello"
            tone = (0.5 * np.sin(2 * np.pi * 200 * np.arange(SR // 2) / SR)).astype(np.float32)
            text, _, latency = await agent.reply("", pcm=tone)
            await agent.close()
            return text, latency

    text, latency = asyncio.run(main())
    assert text == "3200 samples heard"  # 4800 samples at 24 kHz resampled to 16 kHz for STT
    assert 250 < latency < 900, latency  # 200 ms endpointing + 100 ms think, measured from end of speech
    assert marks == ["m1"]


def test_local_stt_server_ends_each_turn_once():
    from vat.audio import to_pcm16
    from vat.local_providers import stt_session

    class FakeWS:
        def __init__(self, msgs):
            self.msgs, self.sent = msgs, []

        async def _gen(self):
            for m in self.msgs:
                yield m
            await asyncio.sleep(0.1)  # let the background transcription finish

        def __aiter__(self):
            return self._gen()

        async def send(self, m):
            self.sent.append(json.loads(m))

    tone = (0.2 * np.sin(np.arange(SR) * 2 * np.pi * 220 / SR)).astype(np.float32)
    quiet = np.zeros(SR, np.float32)
    audio = np.concatenate([quiet[:SR // 2], tone, quiet, tone, quiet])  # two turns
    upd = {"type": "session.update", "session": {"audio": {"input": {"format": {"rate": SR},
           "transcription": {"language": "en"}, "turn_detection": {}}}}}
    msgs = [json.dumps(upd)] + [json.dumps({"type": "input_audio_buffer.append",
                                            "audio": base64.b64encode(to_pcm16(audio[i:i + 320])).decode()})
                                for i in range(0, len(audio), 320)]
    ws = FakeWS(msgs)
    asyncio.run(stt_session(ws, transcribe=lambda x, language=None: f"{len(x) / SR:.1f}s {language}"))
    per_item = {}
    for e in ws.sent[1:]:
        per_item.setdefault(e["item_id"], []).append(e["type"].rsplit(".", 1)[-1])
    assert ws.sent[0]["type"] == "session.updated"
    assert per_item == {i: ["speech_started", "speech_stopped", "completed"] for i in ("item_1", "item_2")}
    assert [e["transcript"] for e in ws.sent if "transcript" in e] == ["1.5s en"] * 2  # 1 s of speech plus the 500 ms of silence that ended it


def test_bolna_end_marker_does_not_shift_audio():
    a = BolnaAgent("http://x", {})
    out = a._pcm(b"\x01\x00\x02\x00") + a._pcm(b"\x00") + a._pcm(b"\x03\x00\x04") + a._pcm(b"\x00\x05\x00")
    assert out == b"\x01\x00\x02\x00\x03\x00\x04\x00\x05\x00"  # 1-byte frame dropped; a real odd split still joins
