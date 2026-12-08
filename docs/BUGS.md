# Bugs

A start-to-finish trail for every real bug found while building and running vat: symptom, cause, fix, how it's checked, and status. Anyone should be able to pick one up cold. Add new bugs at the top with the same headings.

Agent bugs (in the delivery agent under test) are results, not vat bugs; they're in the README.

---

## B1. Bolna web calls stay silent (bug in Bolna, not vat)
- **Symptom:** a quickstart web call on `/chat/v1/{id}` connects, but the agent never says its welcome message.
- **Cause:** at Bolna `d78c01d`, the quickstart path sends the welcome through `output.set_stream_sid(...)`, and `DefaultOutputHandler` doesn't define that method. The call crashes with an `AttributeError` before the first word.
- **Fix:** `examples/bolna-default-output-set-stream-sid.patch` adds a 3-line `set_stream_sid` that stores the id.
- **Check:** after the patch, run 19's 6 calls all got welcome messages.
- **Status:** patched locally. **Open: send upstream as a pull request to bolna-ai/bolna.**

## B2. Bolna agent audio turned into noise after the first reply
- **Symptom:** run 18: 14 of 26 agent turns transcribed as empty; one error "buffer size must be a multiple of element size".
- **Cause:** Bolna ends each response with a 1-byte frame. vat treated it as audio, so every later 16-bit sample was shifted by one byte.
- **Fix:** `BolnaAgent._pcm()` drops 1-byte frames and carries any odd trailing byte to the next chunk. An earlier guess (stripping a WAV header) was wrong and removed.
- **Check:** `test_bolna_end_marker_does_not_shift_audio`. Run 19: 1 of 28 turns empty.
- **Status:** fixed. Run 18 is discarded and must not be quoted.

## B3. Bolna never heard the caller finish
- **Symptom:** Bolna waited forever after the caller's line.
- **Cause:** vat sent audio only while the caller spoke; the gaps stalled Bolna's voice activity detection.
- **Fix:** `BolnaAgent._line()` sends 20 ms of audio every 20 ms, silence included.
- **Check:** `test_bolna_websocket_protocol`; run 19.
- **Status:** fixed.

## B4. Local STT ended the same turn many times
- **Symptom:** Bolna received the same caller turn several times.
- **Cause:** in `local_providers.stt_session`, the background transcription task was created before the turn was cleared, so each new silent frame ended it again.
- **Fix:** clear the turn first, synchronously, then start transcription.
- **Check:** `test_local_stt_server_ends_each_turn_once`.
- **Status:** fixed.

## B5. Bolna dropped turns: "Realtime turn not settled after 4.0s"
- **Cause:** Bolna drops a turn 4 s after `speech_stopped`; CPU Whisper sometimes took longer.
- **Fix:** send `speech_stopped` together with the transcript, with `speech_end_ms` marking where the caller really stopped.
- **Status:** fixed.

## B6. Bolna hung up after 10 seconds
- **Symptom:** "Hey, are you still there?" at 10 s, then a hang-up mid-call.
- **Cause:** Bolna resets its silence clock only on transcribed words. The local STT sends no partial words, and the simulated caller takes seconds to think.
- **Fix:** `examples/delivery_agent_local.json` raises `hangup_after_silence` to 30 and `trigger_user_online_message_after` to 25.
- **Status:** worked around for local runs.

## B7. Bolna failed to start an agent: missing OpenAI/Azure credentials
- **Cause:** Bolna builds a call-completion client and a voicemail-detection client for every agent; both need keys to construct, even if never used. Azure also requires an `https://*.openai.azure.com` endpoint.
- **Fix:** placeholder values in Bolna's `.env`, plus `OPENAI_BASE_URL` pointing at the local server.
- **Status:** worked around.

## B8. LLM requests went to api.openai.com
- **Symptom:** with the placeholder key, a request reached OpenAI and failed (only synthetic data was sent).
- **Cause:** some Bolna OpenAI clients ignore the agent's base URL.
- **Fix:** set `OPENAI_BASE_URL`, `OPENAI_API_BASE` and `LITELLM_MODEL_API_BASE` to the local server.
- **Status:** fixed.

## B9. LiteLLM refused Bolna's LLM request
- **Symptom:** `UnsupportedParamsError` for `parallel_tool_calls`.
- **Cause:** LiteLLM's Ollama route doesn't accept that parameter, which Bolna always sends.
- **Fix:** use the OpenAI-compatible route, model `openai/qwen3.5`, through the local pass-through (which also switches reasoning off).
- **Status:** fixed.

## B10. Local TTS crashed on punctuation-only text
- **Cause:** `say` produced no audio for a chunk like "." and `np.interp` failed on the empty array.
- **Fix:** return empty audio when there is none.
- **Status:** fixed.

## B11. Bolna's tool call never reached the mock
- **Symptom:** run 19: the LLM called `reschedule_delivery` once, the mock logged 0 calls, and the agent told the caller it was "successfully rescheduled".
- **Cause:** Bolna's outbound-request guard blocks non-public hosts, localhost included: "Host 'localhost' is not a public domain name".
- **Fix:** none yet. The mock has to sit on a public hostname (for example, a tunnel).
- **Status:** **open.**

## B12. Stopping a run loses its calls
- **Symptom:** stopping a long suite lost 4 finished calls.
- **Cause:** `store.save` runs once, after the whole suite.
- **Fix:** none yet; save each call as it finishes.
- **Status:** **open.**

## B13. "This Friday" became a Sunday (a prompt bug in the agent under test)
- **Symptom:** run 1: the agent asked the caller what date "this Friday" was, accepted 13 December (a Sunday), and called the tool with it.
- **Cause:** the agent's prompt didn't give it a calendar.
- **Fix:** the prompt now lists each day's date.
- **Check:** caught by the `tool` rule; the judge missed it.
- **Status:** fixed in `examples/delivery_agent.json`.
