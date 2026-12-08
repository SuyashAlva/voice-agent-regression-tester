# Decisions

Why vat is the way it is. Each entry: the decision, the reason, what it costs, and what would change it. vat was written by Claude (an AI) under your direction, so this log is how a human keeps control of choices an AI made. Add an entry whenever a choice isn't obvious from the code.

Format: **D-number. Decision** · date · *status*

---

## Scoring and gating

**D1. Gate on rule checks, not the LLM judge** · 2026-12-06 · *active*
- Why: rules are deterministic and explainable (a regex matched or it didn't). The judge disagreed with careful labels on 17% of calls (5/30), which is noise at 6–10 calls per scenario.
- Cost: rules miss meaning: English replies to a Hinglish caller, a wrong date said aloud, a claimed transfer with no tool.
- Revisit when: a stronger judge model agrees with human labels on 95%+.

**D2. Keep the judge as a second signal anyway** · 2026-12-06 · *active*
- Why: it catches what regexes can't. Run 20: every rule passed, but the judge failed the call because the agent claimed "I am initiating the transfer" with no transfer tool.
- Cost: an extra LLM call per call, and its own errors (it passed 2 calls with false reschedule claims).

**D3. Baselines store a pass rate per rule, not just per scenario** · 2026-12-06 · *active*
- Why: a scenario already failing on one rule would hide a new failure on another. The prompt-change experiment was caught at the rule level (escalation 100% → 40%).
- Cost: more numbers, more chances of noise at small N.

**D4. A regression is a drop of more than 25 points (or p95 latency +50%)** · 2026-12-06 · *active*
- Why: at N=3 one random call moves a rate by 33 points, so a lower threshold flags noise. With N=10 the real regression (60 points) clears it easily.
- Revisit when: running 20+ calls per scenario; then a statistical test beats a fixed threshold.

**D5. Every tool call must match its rule, not just the last one** · 2026-12-06 · *active*
- Why: rescheduling the wrong order and then fixing it already moved a real customer's parcel.
- Cost: too strict when the caller themselves gave the wrong number first (seen in 3 interrupter calls). Known false failures.

**D6. Unchecked rules count as neither pass nor fail** · 2026-12-06 · *active*
- Why: in Bolna mode tool calls aren't visible; failing them would make every Bolna call fail.
- Cost: a Bolna call can "pass" while the agent lies about a reschedule (run 19). Keep the judge on in Bolna mode.

**D7. Latency has a different meaning per mode, and the meaning is always printed** · 2026-12-06 · *active*
- Why: an LLM-only response time must never be compared with Bolna's 600 ms voice target. Only Bolna audio mode (caller end of speech → first audible frame) is comparable.

## Simulation

**D8. An LLM plays the caller, at temperature 0.9** · 2026-12-06 · *active*
- Why: samples many different conversations, like real traffic. Scripts would replay one path.
- Cost: non-deterministic; needs ~10 calls per scenario for a stable rate.

**D9. In audio mode the agent gets what Whisper heard, not what the caller meant** · 2026-12-06 · *active*
- Why: tests what the agent actually hears. This found the Hinglish → Devanagari and Urdu-script failures.
- Cost: slower, and adds Whisper's own errors on purpose.

**D10. Speak numbers of 4+ digits digit by digit** · 2026-12-06 · *active*
- Why: `say` reads "739104" as "seven lakh thirty-nine thousand…"; real callers read order IDs digit by digit.

**D11. Seed the noise per call and turn** · 2026-12-06 · *active*
- Why: a rerun sounds the same, so a change in results comes from the agent, not the noise.

## Infrastructure

**D12. Any OpenAI-compatible endpoint; Ollama `qwen3.5` by default** · 2026-12-06 · *active*
- Why: runs free and offline; Groq, Gemini or OpenAI work by changing one env var.
- Cost: a 9.7B local judge is weaker than a frontier model.

**D13. Reasoning off on Ollama (`reasoning_effort: "none"`)** · 2026-12-06 · *active*
- Why: qwen3.5 with thinking on took 50–98 s per reply, about 50× slower; replies were no better for this task. The `/no_think` prompt tag did not work; the API field did.

**D14. SQLite + one static HTML file per run** · 2026-12-06 · *active*
- Why: no server, no accounts; a report can be attached to a PR.
- Cost: calls are saved only at the end of a run, so stopping a run loses its calls.

**D15. Local agent tools always return success** · 2026-12-06 · *active*
- Why: tests what the agent decides and says, without a mock server.
- Cost: can't test how it handles a failing tool.

## Bolna

**D16. Talk to Bolna over its own web-call websocket, not a phone line** · 2026-12-07 · *active*
- Why: `/chat/v1/{agent_id}` runs Bolna's real STT → LLM → TTS pipeline with no telephony account.

**D17. Send a continuous real-time audio stream, silence included** · 2026-12-07 · *active*
- Why: sending only speech left gaps that stalled Bolna's voice activity detection. A phone line never goes quiet at the byte level.

**D18. Acknowledge each `mark` when its audio would have finished playing** · 2026-12-07 · *active*
- Why: Bolna uses marks to know the caller heard the audio; acking early or never changes its turn-taking.

**D19. Build keyless local providers instead of using paid keys** · 2026-12-07 · *active*
- Why: lets anyone run a real Bolna server on a laptop; found a real Bolna bug.
- Cost: latency is a laptop's (p50 7.0 s), not comparable to 600 ms.

**D20. Send `speech_stopped` together with the transcript** · 2026-12-07 · *active*
- Why: Bolna drops a turn 4 s after `speech_stopped`, and CPU Whisper can take longer. `speech_end_ms` still records where the caller really stopped.

**D21. Placeholder OpenAI/Azure keys and `OPENAI_BASE_URL` pointed locally** · 2026-12-07 · *active*
- Why: Bolna builds call-completion and voicemail clients for every agent, which need a key to construct; the base URL guarantees nothing reaches api.openai.com.

**D22. Raise Bolna's silence timers in the local agent config** · 2026-12-07 · *active*
- Why: Bolna resets its silence clock only on transcribed words; the local STT sends no partial words and the simulated caller is slow, so Bolna hung up after 10 s.

**D23. LLM route `openai/qwen3.5` through LiteLLM** · 2026-12-07 · *active*
- Why: LiteLLM's Ollama route rejects the `parallel_tool_calls` parameter Bolna sends.

## Process

**D24. Judge agreement measured against Claude's labels for now** · 2026-12-07 · *temporary*
- Why: you asked Claude to label; a model is not a human reference, so this is stated wherever the 83% appears.
- Replace with: your own labels in `labels_run6.csv`.

**D25. Print every call line live** · 2026-12-08 · *active*
- Why: so a run can be watched, not just read afterwards.
- Cost: CI logs carry every conversation; there is no flag to turn it off.
