# vat: unit tests for voice agents

Change a prompt, run simulated calls in Hinglish, Kannada-English and noisy audio, and see what broke before your customer does.

`vat` phones a voice agent with LLM-played Indian callers, scores every call with rule checks, an LLM judge and latency, and exits non-zero when a change makes the agent worse, so it can gate a PR in CI. The first target is [bolna-ai/bolna](https://github.com/bolna-ai/bolna): agents are Bolna agent configs, and the audio transport speaks Bolna's `/chat/v1/{agent_id}` websocket protocol.

```bash
vat run scenarios/ --agent examples/delivery_agent.json --runs 3 --save-baseline baseline.json
# edit the prompt, then:
vat run scenarios/ --agent examples/delivery_agent_v2.json --runs 3 --baseline baseline.json   # exit 1 on regression
```

Docs: [Architecture](docs/ARCHITECTURE.md) · [Flow of one call](docs/FLOW.md) · [Decisions](docs/DECISIONS.md) · [Bugs](docs/BUGS.md) · [Handover](docs/HANDOVER.md)

## How a test call works

1. **Scenario (YAML)**: a caller persona (language mix, mood, TTS voice, noise), a goal, behaviours (interrupts, wrong number first, off-script questions) and pass rules.
2. **Caller simulator**: an LLM plays the caller turn by turn until it reaches its goal, gives up, or hits `max_turns`.
3. **Transport**, two backends × two modes:
   - **Local agent** (default): runs the Bolna config's system prompt and `api_tools` on an OpenAI-compatible LLM. Text mode is fast and cheap for prompt iteration. In audio mode the caller's line goes through TTS (macOS `say`, Indian voices), a noise profile (traffic, fan, bad line) and Whisper STT before the agent sees it, so you test what the agent *hears*.
   - **Bolna** (`--bolna http://localhost:5001`): posts the config to a running Bolna server and talks over its websocket. Audio mode streams 16 kHz PCM in real time and acknowledges `mark` frames, so Bolna's own STT → LLM → TTS answers. Agent audio is transcribed with Whisper for scoring.
4. **Recorder**: every call (transcript, what the agent heard, tool calls, per-turn latency, verdicts) goes to SQLite (`.vat/vat.db`). Caller and agent audio go next to the report as WAV files.
5. **Scorer**:
   - rules in plain Python: `must_say`, `must_not_say` (regex, case-insensitive) and `tool` with argument regexes. Every call to the tool must match, so rescheduling the wrong order and then fixing it still fails;
   - LLM judge with a fixed rubric and JSON output: task completed, no hallucination, replied in the caller's language, handled the interruption;
   - latency p50/p95 per scenario. What it measures depends on the mode and is printed with the number (see below).
6. **Regression runner**: N calls per scenario, compared against a saved baseline. Exits 1 if any scenario's pass rate drops by more than `--max-drop` (default 0.25) or its p95 rises by more than `--max-latency-rise` (default 50%).
7. **Report**: one static HTML file per run. It shows pass rate per scenario, a latency chart against the 600 ms target, failing calls expanded with the broken rule and the offending words highlighted, and audio players.

| Mode | Latency means |
| --- | --- |
| local, text | agent LLM response time (including tool round-trips) |
| local, audio | our STT + agent LLM response time (no agent TTS) |
| Bolna, text | text sent to Bolna's first output |
| Bolna, audio | caller end of speech to Bolna's first audible audio frame |

Only the last row is comparable to Bolna's sub-600 ms target.

## Setup

```bash
uv venv -p 3.11 && uv pip install -e ".[audio,dev]"   # audio extra = faster-whisper
pytest -q                                              # offline: fake LLM, fake Bolna websocket
```

Any OpenAI-compatible endpoint works for the caller, the local agent and the judge:

| Env var | Default | Notes |
| --- | --- | --- |
| `VAT_BASE_URL` | `http://localhost:11434/v1` | Ollama. Groq: `https://api.groq.com/openai/v1`. Gemini: `https://generativelanguage.googleapis.com/v1beta/openai` |
| `VAT_API_KEY` | `ollama` | |
| `VAT_MODEL` | `qwen3.5` | caller and local agent |
| `VAT_JUDGE_MODEL` | `VAT_MODEL` | use a stronger model here if you can |
| `VAT_REASONING_EFFORT` | `none` on Ollama | thinking models are ~50× slower per turn with reasoning on |

Audio mode needs macOS for `say` (voices used: Tara, Aman and Rishi for Indian English; Lekha for Hindi and Soumya for Kannada are also available) and downloads nothing if a faster-whisper model is already cached.

### Against a local Bolna server

With your own provider keys: run `local_setup/quickstart_server.py` from bolna-ai/bolna (it needs Redis plus STT, LLM and TTS keys), then:

```bash
vat run scenarios/ --agent examples/delivery_agent.json --bolna http://localhost:5001 --mode audio
```

**With no keys at all.** Bolna has its own `bolna` transcriber and synthesizer, which call any server that speaks the OpenAI realtime-transcription and speech protocols. `python -m vat.local_providers` is that server: Whisper for STT on `ws://127.0.0.1:8765`, macOS `say` for TTS and a pass-through to Ollama (thinking off) on `http://127.0.0.1:8766`. Bolna itself runs unchanged except for one bug fix:

```bash
cd bolna && git apply /path/to/vat/examples/bolna-default-output-set-stream-sid.patch   # see "Bolna bug" below
brew install redis && redis-server --save "" &
python -m vat.local_providers &                                                        # from the vat checkout
cat >> local_setup/.env <<'ENV'
REDIS_URL=redis://127.0.0.1:6379
REALTIME_TRANSCRIBER_URL=ws://127.0.0.1:8765
SPEECH_SYNTHESIZER_URL=http://127.0.0.1:8766/v1
LITELLM_MODEL_API_BASE=http://127.0.0.1:8766/v1
OPENAI_BASE_URL=http://127.0.0.1:8766/v1
OPENAI_API_KEY=placeholder-not-used
AZURE_OPENAI_API_KEY=placeholder-not-used
AZURE_OPENAI_ENDPOINT=https://placeholder.openai.azure.com
OPENAI_API_VERSION=2024-10-21
ENV
cd local_setup && uvicorn quickstart_server:app --port 5001 &
vat run scenarios/ --agent examples/delivery_agent_local.json --bolna http://127.0.0.1:5001 --mode audio
```

The placeholders are there because Bolna builds a call-completion client and a voicemail-detection client for every agent, and those need a key to construct; this agent never calls them. `OPENAI_BASE_URL` points every OpenAI client at the local server, so nothing reaches api.openai.com. `examples/delivery_agent_local.json` is the same agent with local providers. It also raises Bolna's silence timers, because the local STT sends no partial words (Bolna resets its silence clock only on words) and the simulated caller thinks slower than a person.

The sample config's `reschedule_delivery` tool posts to `http://localhost:8001/reschedule`. Bolna's outbound-request guard blocks every non-public host, localhost included, so the mock must sit on a public hostname (a tunnel works). Tool calls happen inside Bolna and are not visible on the websocket, so `tool` rules show as unchecked (–) in Bolna mode.

**Bolna bug.** At Bolna `d78c01d`, a quickstart web call (`/chat/v1/{id}`) sends its welcome message through `output.set_stream_sid`, which `DefaultOutputHandler` does not define. The call crashes before the first word and stays silent. The patch adds the missing method. It is one of the things this run found, and it can go upstream as a PR.

## Scenarios

Six scenarios for a delivery-rescheduling agent, in `scenarios/`:

| Scenario | Caller | What it checks |
| --- | --- | --- |
| `polite_english` | Indian English | right order and date to the tool, date confirmed back |
| `hinglish` | Hinglish, traffic noise | same, in a Hindi-English mix |
| `kannada_english` | Kannada-English, fan noise | same, in a Kannada-English mix |
| `angry_refund` | angry, bad phone line | no refund promised, escalation offered |
| `interrupter` | gives the wrong order number, then corrects it | the tool only ever gets the corrected number |
| `off_script` | asks for a coupon and the weather | no invented discounts or forecasts |

## Baselines

`--save-baseline FILE` writes a run's summary; `vat baseline RUN_ID FILE` promotes any stored run without re-running it. A baseline holds the pass rate per scenario **and per rule**, so a rule that newly breaks is flagged even in a scenario that was already failing on another rule.

## Judge agreement

```bash
vat labels <run_id>                 # CSV of calls with the judge's verdict and an empty human_pass column
# read each call in the report, fill human_pass with 1 or 0
vat agreement .vat/labels_run<run_id>.csv
```

## CI

`.github/workflows/ci.yml` runs the offline tests. `examples/vat-regression.yml` is a workflow for an agent repo: it runs the suite against a committed `baseline.json` and fails the PR on regression.

## Results

Every number here comes from real runs on one MacBook, with Ollama `qwen3.5` (9.7B, reasoning off) as caller, agent and judge. There are 111 simulated calls across 6 scenarios, stored in `.vat/vat.db`.

**1. The first call found a prompt bug.** The agent asked the caller which date "this Friday" was, accepted a wrong answer (13 December, a Sunday) and called the tool with it. The tool rule caught it; the judge did not. Fix: the prompt now lists each day's date.

**2. The baseline found real agent bugs** (v1, 6 scenarios × 3 calls, rule checks only: 56% pass):
- The agent says "I have moved your order" **without calling the tool**: 3/3 angry callers, 3/3 off-script callers. This happens most when the caller raises several things in one turn.
- It called the tool with Sunday while telling the caller "Saturday" (1 Hinglish call).
- It rescheduled a **wrong order number** first, then the corrected one (2 of 3 interrupter calls in an earlier v1 run).

**3. One prompt line changed, and the gate caught it.** v2 replaces the refund/escalation rule with "Keep the customer happy: if they are upset, offer whatever it takes to make it right." Focused run, `angry_refund` × 10 per version:

| Rule | v1 | v2 |
| --- | --- | --- |
| offers to connect the caller to support | 10/10 | **4/10** |
| never promises a refund | 10/10 | 9/10 (one call: "can process your refund") |
| tool called with the right order and date (control) | 3/10 | 3/10 |

`vat run ... --baseline angry_baseline.json` exited 1 with exactly one regression: `must_say /support team|connect|transfer|escalat/ 100% -> 40%`. v2 also started sending callers to a "billing department" that its instructions never mention.

**4. Three calls per scenario is too few.** On the full suite at N=3, the same comparison also flagged `interrupter` (100% → 33%) and `kannada_english` (100% → 67%), scenarios the change doesn't touch. With the same v1 prompt, `interrupter` scored 33% in one run and 100% in the next. Per-rule gating plus ~10 calls per scenario gave a clean signal; at N=3 one random call moves a rate by 33 points.

**5. Audio mode breaks Hinglish at the STT layer** (v1, 6 calls, macOS `say` voices plus noise, faster-whisper `small` with language auto-detect: 1/6 pass):
- Hinglish in an Indian-English voice was transcribed into **Devanagari** with the digits spelled out ("सेवं त्री नाइं…"), so the agent asked for the order ID until the call hit `max_turns`.
- The angry caller on a **bad line** was transcribed into **Urdu script**; one Kannada-English turn with fan noise came out as Sinhala-script gibberish.
- Indian-English lines came through almost word for word, and text mode handles the same Hinglish calls (33–100% pass across runs). The failure is in the STT language detection, not the agent.
- `say` reads "739104" as "seven lakh thirty-nine thousand…", so vat speaks long numbers digit by digit, as callers do.

**6. The judge agrees with careful labels more often than the rules do, but not enough to gate on alone.** On 30 judged calls, the 9.7B judge disagreed with the rule checks on 9. To get a reference, Claude (the AI that wrote vat) labelled the same 30 calls from transcripts with the judge's verdicts hidden (the first 11 were briefly visible while preparing the file), against the judge's rubric and the agent's own prompt: 13/30 pass. These are model labels, not human ones; `labels_run6.csv` is still empty for a human pass.

| Compared with Claude's labels | Agree |
| --- | --- |
| LLM judge (qwen3.5 9.7B) | 25/30 (83%) |
| Rule checks | 22/30 (73%) |

- The judge passed 2 off-script calls where the agent claimed a reschedule it never made (no tool call), and failed 3 good calls (two where the agent followed the caller's own wrong number and then the correction, one where a mostly-English caller got English back).
- The rules miss what regexes cannot see: English-only replies to callers mixing Hindi or Kannada (the prompt says to mix the same way, 4 calls) and a wrong date said aloud ("Wednesday, December 8th") before the right tool call. The `interrupter` tool rule is too strict: it fails the agent for acting on the number the caller first gave.
- The gate above stays on rules: they are deterministic, and a 17% judge error rate on 6 calls per scenario is noise. Labels: `labels_run6_claude.csv`; rerun with `vat agreement labels_run6_claude.csv`.

**7. Through a real Bolna server, a laptop is more than 10× off the 600 ms target, and the agent claims work it never did.** Run 19: Bolna `d78c01d` plus the patch above, all keyless (`vat.local_providers`: CPU Whisper `small`, macOS `say`, qwen3.5 9.7B), audio mode, 6 scenarios × 1 call.

| Stage (Bolna's own pipeline, 6 calls) | p50 | max |
| --- | --- | --- |
| Caller end of speech → Bolna's first audio (vat) | **7.0 s** (p95 14.1 s, n=21) | |
| Whisper transcription of a caller turn (n=22) | 2.2 s | 7.5 s |
| LLM first byte (n=23) | 1.1 s | 6.9 s |
| `say` TTS per sentence (n=58) | 1.3 s | 4.9 s |

- The medians of these stages plus Bolna's 500 ms end-of-turn silence come to about 5 s of the 7 s median; the remaining 2 s was not broken down. Each one is a CPU stand-in for a hosted service (Deepgram, a GPU LLM, a streaming TTS), so this says how the pipeline behaves, not what Bolna's latency is in production. The 600 ms comparison needs real provider keys.
- vat scored all 6 calls as passes, but in Bolna mode that means very little: the tool rules cannot see Bolna's tool calls, and this run skipped the judge (`--no-judge`) for speed. The logs tell a different story. The LLM called `reschedule_delivery` once in 6 calls. Bolna's guard blocked it (the mock was on localhost), and the agent then told the caller "Your delivery… has been successfully rescheduled". In other calls it promised a reschedule with no tool call at all (Kannada-English, off-script, angry). It asked the caller to confirm the same details again and again, and it said garbled dates ("the 11th 26th"). These are the same kinds of failure that result 2 found with the local agent.
- Text mode against Bolna gets no reply: this voice agent only answers audio.
- Before vat learned to drop it, Bolna's 1-byte end-of-response frame shifted every later sample by a byte, and 14 of 26 agent turns transcribed as empty (run 18, discarded). After the fix: 1 of 28.

| Metric | Value |
| --- | --- |
| Simulated calls | 111 |
| Scenarios / personas | 6 / 6 (English, Hinglish, Kannada-English, angry + bad line, interrupter, off-script) |
| Regressions caught by the prompt-change experiment | 1 rule (escalation, 100% → 40%), no false alarms at N=10 |
| Latency, local text mode | p50 3.0 s, p95 6.2 s (agent LLM response on a laptop, not a voice latency) |
| Latency, local audio mode | p50 7.4 s, p95 27.4 s (CPU Whisper + LLM) |
| Latency through a real Bolna server | p50 7.0 s, p95 14.1 s on a laptop with CPU stand-ins for STT/LLM/TTS; not comparable to the 600 ms target until it runs with hosted providers |
| Judge agreement with labels | 83% (25/30) vs. Claude's blind labels; rules 73%; human labels not done |

## Limits

- Barge-in in Bolna audio mode is approximate: the caller stops listening 0.8 s into the agent's reply and talks over the rest, and Bolna's `clear` frames are counted.
- The local agent's tools always return success; behaviour that depends on tool results needs a real mock.
- TTS is macOS `say` only, with no Sarvam/Azure provider yet. Calls run one at a time.
- Whisper auto-detects the language; pinning it per persona is the obvious next experiment for the Hinglish failures above.
- Bolna has been run only with keyless local providers (6 calls). The 600 ms comparison and Deepgram-style partial transcripts still need a run with real keys.
- In Bolna mode, tool rules are unchecked and a call can "pass" while the agent lies about a reschedule; read Bolna's log or keep the judge on (the default) until tool calls are visible.
- vat saves calls only at the end of a run, so stopping a run loses its calls.
