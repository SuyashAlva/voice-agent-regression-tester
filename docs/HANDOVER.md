# Handover

Where things stand, so the next session (yours or an AI's) doesn't start from zero. Update the top section at the end of every session; keep the log short.

## Current state (8 December 2026)

- **Code:** works. 10 offline tests pass (`.venv/bin/python -m pytest -q`). Committed on `main`, 2 commits plus the docs. **Not pushed:** there's no GitHub remote yet, and the `gh` CLI isn't installed.
- **Model:** Ollama `qwen3.5` (7.6 GB), re-downloaded on 8 December after it had gone missing. Without it no live run works.
- **Last runs:** run 20 (angry caller, failed by the judge), runs 21 and 22 (interrupter), both text mode, local agent.
- **Data:** 135 calls in `.vat/vat.db`; reports in `.vat/runs/`. Neither is committed (they're in `.gitignore`), so they exist only on this machine.

## How to pick it up

```bash
.venv/bin/python -m pytest -q                       # offline, ~3 s
ollama list                                         # qwen3.5 must be listed
.venv/bin/vat run scenarios/05_interrupter.yaml --agent examples/delivery_agent.json --runs 1
```

Run commands from the project folder (`.venv/bin/vat` is a relative path). Read in this order: [ARCHITECTURE.md](ARCHITECTURE.md) → [FLOW.md](FLOW.md) → [DECISIONS.md](DECISIONS.md) → [BUGS.md](BUGS.md).

The Bolna setup (Redis, the patched Bolna checkout, `vat.local_providers`, uvicorn) was in a temporary folder and is not running now. Rebuild it from the README section "Against a local Bolna server".

## Open items

| Item | Who | Notes |
| --- | --- | --- |
| Hand-label the 30 calls in `labels_run6.csv`, then `vat agreement labels_run6.csv` | you | Until then, the 83% figure is against Claude's labels |
| Bolna run with real provider keys | you | The only way to compare with the 600 ms target |
| Pull request to bolna-ai/bolna with the `set_stream_sid` patch | you | B1 in BUGS.md |
| Push to GitHub | you | Decide public or private; install `gh` or create the repo on github.com |
| Mock tool on a public host for Bolna runs | either | B11 |
| Save each call as it finishes | either | B12 |
| Pin Whisper's language per persona | either | Next experiment for the Hinglish STT failures |
| Demo video | you | The live line printing makes a run easy to film |

## Things that are easy to get wrong

- **Latency:** 7.0 s through Bolna is a laptop with CPU stand-ins, not Bolna's speed. See D7 and D19.
- **"All passed" in Bolna mode** means little: tool rules are unchecked (D6). Read the Bolna log or keep the judge on.
- **Run 18** is invalid (B2). Don't quote it.
- **Authorship:** Claude wrote the code; you designed and directed it. Say so on the resume and in interviews.

## Session log

- **2026-12-06:** v1 built (local agent, text and audio, judge, gate, report). Experiments 1–5.
- **2026-12-07:** judge agreement vs Claude's labels (result 6); real Bolna server with keyless providers, Bolna bug found (result 7); PDFs written; first commit.
- **2026-12-08:** `qwen3.5` re-downloaded; live line printing added (D25); runs 20–22; docs folder (this file, ARCHITECTURE, FLOW, DECISIONS, BUGS).
