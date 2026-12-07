"""Keyless providers for a local Bolna server: python -m vat.local_providers

Bolna's own `bolna` transcriber and synthesizer call any server that speaks the OpenAI realtime-transcription and
speech protocols. This is that server, built from vat's Whisper and macOS `say`, plus a pass-through to Ollama that
switches thinking off, so a real Bolna server runs on a laptop with no provider keys. Latency is a laptop's.

Bolna .env:  REALTIME_TRANSCRIBER_URL=ws://127.0.0.1:8765  SPEECH_SYNTHESIZER_URL=http://127.0.0.1:8766/v1
Agent LLM:   provider "ollama", model "openai/qwen3.5", base_url "http://127.0.0.1:8766/v1" (LiteLLM's OpenAI route;
             its ollama_chat route refuses the parallel_tool_calls Bolna sends)
"""
import asyncio
import base64
import json
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import websockets

from .audio import SR, from_pcm16, stt, to_pcm16, tts

OLLAMA = "http://127.0.0.1:11434"
COMPLETED = "conversation.item.input_audio_transcription.completed"
LOUD_RMS = 0.01  # caller audio is speech plus noise, then digital silence, so plain energy is enough


async def stt_session(ws, transcribe=stt):
    """One Bolna call: energy VAD on 20 ms frames, a turn ends after silence_duration_ms of quiet, Whisper on each turn."""
    lang, silence_ms, turn, quiet_ms, pos_ms, n = None, 500, None, 0, 0.0, 0

    async def complete(item: str, audio: np.ndarray, end_ms: float, audio_end_ms: float):
        t0 = time.perf_counter()
        text = await asyncio.to_thread(transcribe, audio, language=lang)
        stt_ms = (time.perf_counter() - t0) * 1000
        # speech_stopped goes out with the transcript: Bolna drops a turn 4 s after speech_stopped, and CPU Whisper
        # can take longer; speech_end_ms still says where the caller stopped, so latency is measured from there
        await ws.send(json.dumps({"type": "input_audio_buffer.speech_stopped", "item_id": item,
                                  "audio_end_ms": round(audio_end_ms), "speech_end_ms": round(end_ms)}))
        await ws.send(json.dumps({"type": COMPLETED, "item_id": item, "transcript": text}))
        print(f"stt {item} {stt_ms:.0f} ms: {text!r}", flush=True)

    async def stop(done: dict, wait: bool):
        """The turn is already cleared by the caller, so it ends exactly once; Whisper runs while audio keeps coming."""
        task = asyncio.create_task(complete(done["id"], np.concatenate(done["audio"]), pos_ms - quiet_ms, pos_ms))
        if wait:
            await task

    async for msg in ws:
        ev = json.loads(msg)
        if ev.get("type") == "session.update":
            inp = ev["session"]["audio"]["input"]
            # shortcut: assumes 16 kHz linear16 (Bolna's web default), resample here before testing telephony
            assert inp["format"].get("rate", SR) == SR, "only 16 kHz input is supported"
            lang = (inp.get("transcription") or {}).get("language") or None
            lang = None if lang in ("multi", "auto") else lang
            silence_ms = (inp.get("turn_detection") or {}).get("silence_duration_ms") or 500
            await ws.send(json.dumps({"type": "session.updated"}))
            print(f"stt session: language={lang} silence={silence_ms} ms", flush=True)
        elif ev.get("type") == "input_audio_buffer.append":
            x = from_pcm16(base64.b64decode(ev["audio"]))
            for i in range(0, len(x), SR // 50):
                f = x[i:i + SR // 50]
                pos_ms += 1000 * len(f) / SR
                loud = float(np.sqrt(np.mean(f ** 2))) > LOUD_RMS
                if turn is None and loud:
                    n += 1
                    turn, quiet_ms = {"id": f"item_{n}", "audio": []}, 0
                    await ws.send(json.dumps({"type": "input_audio_buffer.speech_started", "item_id": turn["id"],
                                              "audio_start_ms": round(pos_ms)}))
                if turn is not None:
                    turn["audio"].append(f)
                    quiet_ms = 0 if loud else quiet_ms + 20
                    if quiet_ms >= silence_ms:
                        done, turn = turn, None
                        await stop(done, wait=False)
        elif ev.get("type") == "input_audio_buffer.commit" and turn is not None:
            done, turn = turn, None
            await stop(done, wait=True)
    print(f"stt session closed after {pos_ms / 1000:.1f} s of audio, {n} turns", flush=True)


class Http(BaseHTTPRequestHandler):
    def _forward(self, body: bytes | None):
        req = urllib.request.Request(OLLAMA + self.path, body, {"Content-Type": "application/json"},
                                     method=self.command)
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=300) as r:
            print(f"llm first byte {(time.perf_counter() - t0) * 1000:.0f} ms {self.path}", flush=True)
            self.send_response(r.status)
            self.send_header("Content-Type", r.headers.get("Content-Type", "application/json"))
            self.end_headers()
            for line in r:  # streamed replies pass through line by line; HTTP/1.0 close ends them
                self.wfile.write(line)
                self.wfile.flush()

    def do_GET(self):
        self._forward(None)

    def do_POST(self):
        raw = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        if self.path.endswith("/audio/speech"):
            body, t0 = json.loads(raw), time.perf_counter()
            x = tts(body["input"], body.get("voice") or "Tara")
            print(f"tts {(time.perf_counter() - t0) * 1000:.0f} ms: {body['input']!r}", flush=True)
            # 16 kHz -> Bolna's 24 kHz; a chunk of only punctuation gives no audio at all
            out = to_pcm16(np.interp(np.arange(0, len(x), 2 / 3), np.arange(len(x)), x)) if len(x) else b""
            self.send_response(200)
            self.send_header("Content-Type", "audio/pcm")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)
        elif self.path == "/v1/chat/completions":  # thinking off: ~50x faster per reply on qwen3.5
            self._forward(json.dumps({**json.loads(raw), "reasoning_effort": "none"}).encode())
        else:
            self._forward(raw)


async def main():
    stt(np.zeros(SR, np.float32))  # load Whisper before the first call
    threading.Thread(target=ThreadingHTTPServer(("127.0.0.1", 8766), Http).serve_forever, daemon=True).start()
    async with websockets.serve(stt_session, "127.0.0.1", 8765, max_size=None):
        print("ready: STT ws://127.0.0.1:8765, TTS and Ollama http://127.0.0.1:8766", flush=True)
        await asyncio.Future()


if __name__ == "__main__":
    asyncio.run(main())
