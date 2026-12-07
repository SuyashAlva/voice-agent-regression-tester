"""The agent under test. Both take a Bolna agent config (agent_config + agent_prompts).

LocalAgent: runs the config's system prompt and tools on an LLM directly (text mode, fast and cheap).
BolnaAgent: talks to a running bolna-ai/bolna server over /chat/v1/{agent_id}, so its real
STT -> LLM -> TTS pipeline answers.
"""
import asyncio
import base64
import json
import re
import time

import httpx
import numpy as np
import websockets

from . import llm
from .audio import SR, from_pcm16, speech_end, to_pcm16

BOLNA_OUT_SR = 24000  # bolna.constants.WEBCALL_TTS_SAMPLE_RATE


class LocalAgent:
    def __init__(self, cfg: dict):
        task = cfg["agent_config"]["tasks"][0]["tools_config"]
        self.prompt = cfg["agent_prompts"]["task_1"]["system_prompt"]
        self.welcome = cfg["agent_config"].get("agent_welcome_message")
        self.temperature = ((task.get("llm_agent") or {}).get("llm_config") or {}).get("temperature", 0.3)
        tools = (task.get("api_tools") or {}).get("tools") or []
        tools = json.loads(tools) if isinstance(tools, str) else tools
        self.tools = [t if "function" in t else {"type": "function", "function": t} for t in tools]

    async def start(self) -> str | None:
        self.msgs = [{"role": "system", "content": self.prompt}]
        if self.welcome:
            self.msgs.append({"role": "assistant", "content": self.welcome})
        return self.welcome

    async def reply(self, text: str, pcm=None, barge_in=False) -> tuple[str, list, float]:
        """Returns (reply, tool_calls, LLM response time in ms)."""
        self.msgs.append({"role": "user", "content": text})
        calls, t0 = [], time.perf_counter()
        for _ in range(3):  # allow a couple of tool round-trips before the spoken reply
            m = await llm.chat(self.msgs, tools=self.tools or None, temperature=self.temperature)
            self.msgs.append(m)
            if not m.get("tool_calls"):
                break
            for tc in m["tool_calls"]:
                args = tc["function"].get("arguments") or "{}"
                calls.append({"name": tc["function"]["name"], "args": json.loads(args) if isinstance(args, str) else args})
                # shortcut: every tool returns success; point tools at a real mock if replies depend on results
                self.msgs.append({"role": "tool", "tool_call_id": tc.get("id", ""), "content": '{"status": "success"}'})
        return m.get("content") or "", calls, (time.perf_counter() - t0) * 1000

    async def close(self):
        pass


class BolnaAgent:
    def __init__(self, url: str, cfg: dict, stt=None, idle_s=1.5):
        self.url, self.cfg, self.stt, self.idle_s = url.rstrip("/"), cfg, stt, idle_s
        self.frames: asyncio.Queue = asyncio.Queue()
        self.agent_audio = bytearray()  # everything the agent said, 24 kHz PCM16
        self.clears = 0  # "clear" frames: Bolna stopped talking because the caller barged in
        self._odd = b""  # a chunk can end mid-sample; the byte waits for the next chunk
        self._played_until = 0.0  # when the agent audio received so far finishes playing to the caller
        self.say = None  # caller audio the line is sending: [pcm, end-of-speech sample, out dict, position]

    async def _ws_url(self) -> str:
        async with httpx.AsyncClient(timeout=120) as c:
            r = await c.post(f"{self.url}/agent", json=self.cfg)
            r.raise_for_status()
        return re.sub(r"^http", "ws", self.url) + f"/chat/v1/{r.json()['agent_id']}"

    async def start(self) -> str | None:
        self.ws = await websockets.connect(await self._ws_url(), max_size=None)
        self.reader = asyncio.create_task(self._read())
        self.line = asyncio.create_task(self._line())
        text, _ = await self._collect(first_timeout=10)  # welcome message, if the agent has one
        return text or None

    async def _line(self, chunk_ms=20):
        """A live phone line: caller audio while there is some, silence otherwise, always in real time."""
        n, t0, sent = SR * chunk_ms // 1000, time.monotonic(), 0
        silence = np.zeros(n, np.float32)
        while True:
            chunk = silence
            if self.say is not None:
                pcm, end, out, pos = self.say
                chunk, self.say[3] = pcm[pos:pos + n], pos + n
                if pos + n >= end and "t" not in out:
                    out["t"] = time.monotonic()  # caller's end of speech has left the wire
                if pos + n >= len(pcm):
                    self.say = None
            await self.ws.send(json.dumps({"type": "audio", "data": base64.b64encode(to_pcm16(chunk)).decode()}))
            sent += 1
            await asyncio.sleep(max(0.0, t0 + sent * chunk_ms / 1000 - time.monotonic()))

    async def _ack(self, name: str, delay: float):
        await asyncio.sleep(delay)
        try:
            await self.ws.send(json.dumps({"type": "mark", "name": name}))
        except websockets.ConnectionClosed:
            pass  # the call ended while this audio was still "playing"

    async def _read(self):
        async for raw in self.ws:
            m, now = json.loads(raw), time.monotonic()
            if m["type"] == "mark":  # ack once the audio before it has played, as a real caller's device would
                asyncio.create_task(self._ack(m["name"], max(0.0, self._played_until - now)))
            elif m["type"] == "clear":
                self.clears += 1
                self._played_until = now
            else:
                if m["type"] == "audio":
                    m["pcm"] = self._pcm(base64.b64decode(m["data"]))
                    self._played_until = max(now, self._played_until) + len(m["pcm"]) / 2 / BOLNA_OUT_SR
                await self.frames.put((now, m))

    async def _collect(self, first_timeout=30.0, early_s=None, out=None) -> tuple[str, float | None]:
        """One agent turn: frames until idle_s of quiet after the caller has finished.
        Returns (text, time of the first audible frame after the caller's end of speech)."""
        texts, audio, first, timeout = [], bytearray(), None, first_timeout
        while True:
            try:
                t, m = await asyncio.wait_for(self.frames.get(), timeout)
            except asyncio.TimeoutError:
                if out is not None and "t" not in out:
                    continue  # the caller is still talking; whatever the agent said so far is not the reply yet
                break
            answered = out is None or ("t" in out and t >= out["t"])
            if m["type"] == "text" and m["data"]:
                texts.append(m["data"])
                first = first or (t if answered else None)
            elif m["type"] == "audio":
                audio += m["pcm"]
                if first is None and answered and np.abs(from_pcm16(m["pcm"])).max(initial=0) > 0.02:
                    first = t
            if first:  # once the reply has begun, it ends idle_s after its audio has finished playing
                timeout = max(self.idle_s, self._played_until - time.monotonic() + self.idle_s)
            if early_s and first and t - first > early_s:
                break  # barge-in: stop listening and let the caller talk over the agent
        self.agent_audio += audio
        if audio and self.stt:
            x = from_pcm16(bytes(audio))
            x16 = np.interp(np.arange(0, len(x), BOLNA_OUT_SR / SR), np.arange(len(x)), x).astype(np.float32)
            texts.append(await asyncio.to_thread(self.stt, x16))
        return " ".join(texts).strip(), first

    def _pcm(self, b: bytes) -> bytes:
        """Raw 24 kHz PCM16. Bolna ends each response with a 1-byte frame: a marker, not half a sample."""
        if len(b) == 1:
            return b""
        b, self._odd = self._odd + b, b""
        if len(b) % 2:
            b, self._odd = b[:-1], b[-1:]
        return b

    async def reply(self, text: str, pcm=None, barge_in=False) -> tuple[str, list, float | None]:
        """Returns (reply, tool_calls, ms from caller end of speech/text to agent's first output)."""
        while not self.frames.empty():  # leftovers of a turn the caller talked over
            self.frames.get_nowait()
        out = {}
        if pcm is None:
            await self.ws.send(json.dumps({"type": "text", "data": text}))
            out["t"] = time.monotonic()
        else:
            self.say = [pcm, int(speech_end(pcm) * SR), out, 0]
        reply, first = await self._collect(early_s=0.8 if barge_in and pcm is not None else None, out=out)
        # shortcut: tool calls happen inside Bolna and are not visible on the websocket, so none are reported
        return reply, [], (first - out["t"]) * 1000 if first else None

    async def close(self):
        self.line.cancel()
        await self.ws.close()
        self.reader.cancel()
