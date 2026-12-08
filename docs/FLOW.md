# Flow: one call, file by file

This follows the real call from run 21 (8 December 2026), from the command you type to the exit code:

```bash
.venv/bin/vat run scenarios/05_interrupter.yaml --agent examples/delivery_agent.json --runs 1
```

Text mode, local agent, judge on. The audio and Bolna branches are covered at the end.

## 1. Start-up: `cli.py` → `run()`

1. Typer parses the options. `mode` must be `text` or `audio`.
2. `spec.load_scenarios(paths)` reads each YAML file into a `Scenario` (Pydantic validates it: a rule with zero or two kinds is an error).
3. The agent config JSON is loaded; the system prompt comes from `agent_prompts.task_1.system_prompt`.
4. `make_agent` is chosen: `LocalAgent(cfg)` by default, `BolnaAgent(url, cfg, stt=stt)` if `--bolna` is given. It's a factory because every call gets a fresh agent.
5. A run folder is created: `.vat/runs/<YYYYMMDD-HHMMSS>/`.
6. `asyncio.run(run_suite(...))` starts the calls. `show` is passed in as the per-call callback that prints `PASS`/`FAIL`.

## 2. The suite: `run.py` → `run_suite()`

For each scenario, for `rep` in `range(runs)`: `await run_call(...)`, then `on_call(call)` (the `PASS  interrupter #1` line). Calls run one at a time.

## 3. One call: `run.py` → `run_call()`

```
agent = make_agent()
welcome = await agent.start()                    → agents.py LocalAgent.start()
   _live("agent", welcome)                       prints: agent  Namaste, this is Riya from QuickKart...
loop up to scenario.max_turns (10):
   text, done = await caller_turn(s, turns)      → caller.py
   _live("caller", text)                         prints: caller Arjun... order number 902148 hai kya? ... 902184
   [audio mode only: tts → add_noise → (local) stt → turn["heard"]]
   reply, calls, lat = await agent.reply(...)    → agents.py LocalAgent.reply()
   _live("tool", ...) for each tool call         prints: tool   reschedule_delivery({'order_id': '902184', ...})
   _live("agent", reply, lat)                    prints: agent  Aapka order 902184 successfully rescheduled...  (3.6 s)
   if done: break
finally: await agent.close()
```

### 3a. The caller's line: `caller.py` → `caller_turn()`

- Builds a system prompt from the persona (name, mood, language), the goal and the behaviours ("gives the wrong order number first, then corrects it").
- Flips roles: to the caller model, the agent's lines are `user` messages and its own lines are `assistant`.
- First turn only: adds `"(The call connects. Nobody has spoken yet.)"` if there is no welcome.
- `llm.chat(msgs, temperature=0.9)`. High temperature on purpose, so repeated calls differ.
- Returns `(text without [END], "[END]" in text)`. In run 21 the caller said bye with `[END]` on its second line, so the loop stopped after that agent reply.

### 3b. The agent's reply: `agents.py` → `LocalAgent.reply()`

- Appends the caller's text as a `user` message.
- Up to 3 rounds: `llm.chat(msgs, tools=self.tools)`. If the model asks for tools, each call is recorded as `{"name", "args"}` and answered with `{"status": "success"}`; then the model is asked again for the spoken reply.
- Returns `(reply text, tool calls, ms from first request to final reply)`.

### 3c. Every LLM request: `llm.py` → `chat()`

- POST `{VAT_BASE_URL}/chat/completions` with model, messages, temperature, optional tools / JSON mode, and `reasoning_effort: "none"` on Ollama.
- Retries 429/500/502/503 up to 4 times with back-off 2, 4, 8 s.
- Returns only `role`, `content`, `tool_calls`.

## 4. After the conversation, still in `run_call()`

1. Builds the call dict. `tool_calls` is the flat list for a local agent, `None` for Bolna (not visible).
2. Writes WAVs if there was audio (caller turns joined with 0.5 s gaps; Bolna's agent audio at 24 kHz).
3. `score.rule_checks(s.rules, turns, tool_calls)`. For the interrupter: `tool reschedule_delivery(order_id~^902184$, ...)` passed because the **only** call used 902184.
4. `score.judge(...)` unless `--no-judge` or the call errored: one LLM request at temperature 0, JSON mode, the four-criterion rubric, one retry on unparseable output.
5. `passed` = no error, no rule `False` (unchecked `None` is ignored), judge passed or absent.

## 5. After all calls: back in `cli.py` → `run()`

1. `run.summarize(calls)` → pass rate and p50/p95 per scenario, and a pass rate per rule (the judge counts as a rule).
2. `store.save(".vat/vat.db", meta, summary, calls)` → one `runs` row, one `calls` row per call (whole call as JSON). Prints `run 21`.
3. With `--baseline`: `run.compare(summary, baseline, max_drop, max_latency_rise)` → a list of regression strings.
4. `report.render(...)` → `report.html` in the run folder. Words matching a broken `must_not_say` are wrapped in `<mark>`.
5. With `--save-baseline`: the summary is written as JSON.
6. Prints the summary and the report path. **If there are regressions: prints them and exits 1.** That exit code is what fails CI.

## Audio mode differences (`--mode audio`)

In `run_call()`, each caller line also goes through:

1. `re.sub(r"\d{4,}", ...)` spaces out long numbers so `say` reads them digit by digit.
2. `audio.tts(text, voice)` → macOS `say`, cached in `.vat/tts/`.
3. `audio.add_noise(pcm, profile, snr_db, seed)` → fan, traffic or bad line; seeded per call and turn so reruns sound the same.
4. **Local agent:** `audio.stt(pcm)` (Whisper) → `turn["heard"]`, printed as `heard`. The agent gets what Whisper heard, and the STT time is added to latency.
5. **Bolna agent:** the PCM itself goes to Bolna (below); Bolna does its own STT.

## Bolna differences (`--bolna http://host:5001`): `agents.py` → `BolnaAgent`

1. `start()`: POST the config to `/agent`, open the websocket `/chat/v1/{agent_id}`, start two background tasks, then collect the welcome message.
   - `_line()`: every 20 ms send 20 ms of 16 kHz PCM, either the current caller audio (`self.say`) or silence. It also marks the moment the caller stops speaking.
   - `_read()`: receives frames. Audio is decoded by `_pcm()` (drops Bolna's 1-byte end-of-response frame, carries an odd byte forward) and extends `_played_until`. Each `mark` is acknowledged when its audio would finish playing. A `clear` (Bolna stopped talking because of barge-in) is counted.
2. `reply()`: drain leftovers, hand the caller audio to `_line()`, then `_collect()`.
3. `_collect()`: waits for the reply to start after the caller's end of speech; latency = caller end of speech → first frame louder than 0.02. The turn ends 1.5 s after the agent's audio would finish playing. With barge-in it stops listening 0.8 s in. The collected 24 kHz audio is resampled to 16 kHz and transcribed with Whisper so the rules and judge can read it.
4. Tool calls happen inside Bolna and never reach the websocket: tool rules show `–`.

For running Bolna with no keys, `local_providers.py` sits behind Bolna (not behind vat): Bolna's STT connects to its websocket on :8765, and Bolna's TTS and LLM call its HTTP server on :8766. See the README.
