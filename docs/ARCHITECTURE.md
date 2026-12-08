# Architecture

The system map: what each part is, what it owns, and what it must not touch. Read this before changing anything.

## One sentence

`vat` runs simulated phone calls against a voice agent, scores each call, and compares the run with a saved baseline so a CI job can fail on a regression.

## The parts

```
 scenarios/*.yaml ──▶ spec.py            Scenario, Persona, Rule (validated)
                         │
 vat run ...  ──▶ cli.py ──▶ run.py       run_suite → run_call (one call at a time)
                              │
          ┌───────────────────┼───────────────────┐
          ▼                   ▼                   ▼
     caller.py           agents.py            score.py
     LLM plays the       LocalAgent or        rules, judge,
     caller              BolnaAgent           percentiles
          │                   │                   │
          └──── llm.py: one chat() over any OpenAI-compatible endpoint ────┘
                audio.py: say TTS, noise, Whisper STT, WAV (used by run.py and agents.py)

 after the run: run.summarize → store.save (SQLite) → run.compare (baseline) → report.render (HTML) → exit code
```

`local_providers.py` is separate: a small server that stands in for Bolna's STT, TTS and LLM providers so a real Bolna server runs on a laptop with no keys. vat itself never imports it.

## Module responsibilities

| Module | Owns | Must not |
| --- | --- | --- |
| `spec.py` | The scenario file format and its validation (a rule has exactly one of `must_say`, `must_not_say`, `tool`) | Know how calls run |
| `caller.py` | The caller prompt; returns the next caller line and whether the caller is done (`[END]`) | Score, or see tool calls |
| `llm.py` | HTTP to the LLM, retries on 429/5xx, the reasoning switch | Hold conversation state |
| `agents.py` | The agent under test. `LocalAgent`: prompt + tools on an LLM, tools always succeed. `BolnaAgent`: Bolna's websocket protocol (real-time audio, marks, end-of-response marker) | Score calls |
| `audio.py` | `say` TTS (cached), noise profiles, end-of-speech detection, Whisper STT, WAV and PCM conversion | Know about scenarios or agents |
| `run.py` | One call's turn loop, the suite loop, live printing, `summarize`, `compare` (the gate) | Talk HTTP or websockets directly |
| `score.py` | Rule checks, the judge prompt and rubric, percentiles | Change what a call contains |
| `store.py` | SQLite: `runs` and `calls`, each call stored whole as JSON | Compute anything |
| `report.py` + `report.html` | The static HTML report, with broken-rule words highlighted | Decide pass/fail |
| `cli.py` | Commands `run`, `baseline`, `labels`, `agreement`; wires everything; sets the exit code | Contain scoring logic |
| `local_providers.py` | Keyless STT websocket (:8765) and TTS + LLM pass-through HTTP (:8766) for Bolna | Be imported by vat |

## Interfaces that hold it together

- **Agent interface** (both agents): `start() -> welcome | None`, `reply(text, pcm=None, barge_in=False) -> (reply, tool_calls, latency_ms | None)`, `close()`. `run.py` only talks to this. A new backend (another platform, a real phone number) means a new class with these three methods.
- **A call** is a plain dict: `scenario, rep, turns[], tool_calls (None means not visible), end, error, audio{}, checks[], judge, passed`. That dict is what gets stored, scored and rendered.
- **A turn**: `{"role": "caller" | "agent", "text", "heard"?, "latency_ms"?, "tool_calls"?}`.
- **A summary (and a baseline file)**: `{calls, pass_rate, p50_ms, p95_ms, scenarios: {name: {runs, pass_rate, p50_ms, p95_ms, rules: {label: rate}}}}`.

## Where state lives

| What | Where | Committed? |
| --- | --- | --- |
| Scenarios, agent configs, baselines | `scenarios/`, `examples/`, `*baseline.json` | yes |
| Every call ever run | `.vat/vat.db` | no (`.gitignore`) |
| Reports and WAVs | `.vat/runs/<timestamp>/` | no |
| TTS cache | `.vat/tts/` | no |

## External dependencies

- An OpenAI-compatible LLM endpoint (`VAT_BASE_URL`, default Ollama on :11434, model `qwen3.5`).
- macOS `say` for TTS (audio mode only).
- faster-whisper `small` for STT (audio mode only).
- A Bolna server (only with `--bolna`).

## Tests

`tests/test_vat.py`: 10 offline tests with a fake LLM and a fake Bolna websocket. Run with `.venv/bin/python -m pytest -q`. They cover scenario loading and validation, rule checks, that the judge sees tool calls, end-of-speech detection and noise, the gate and the CLI's exit code 1, the Bolna websocket protocol and its end-of-response byte, and the local STT server's turn logic. They do not cover the real LLM, Whisper or Bolna.

See also: [FLOW.md](FLOW.md) (one call, step by step), [DECISIONS.md](DECISIONS.md), [BUGS.md](BUGS.md), [HANDOVER.md](HANDOVER.md).
