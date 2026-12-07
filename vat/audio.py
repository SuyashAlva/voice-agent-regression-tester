"""Caller audio: TTS, noise profiles, end-of-speech detection, STT. All 16 kHz mono float32."""
import hashlib
import subprocess
import wave
from pathlib import Path

import numpy as np

SR = 16000
NOISES = ("traffic", "fan", "bad_line")


def read_wav(path) -> tuple[np.ndarray, int]:
    with wave.open(str(path)) as w:
        assert w.getsampwidth() == 2, "16-bit WAV only"
        x = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
        return x.reshape(-1, w.getnchannels()).mean(axis=1), w.getframerate()


def write_wav(path, x: np.ndarray, sr=SR):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(sr)
        w.writeframes(to_pcm16(x))


def to_pcm16(x: np.ndarray) -> bytes:
    return (np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes()


def from_pcm16(b: bytes) -> np.ndarray:
    return np.frombuffer(b[: len(b) // 2 * 2], np.int16).astype(np.float32) / 32768


def tts(text: str, voice: str, cache_dir=".vat/tts") -> np.ndarray:
    """macOS `say`, cached per (voice, text) so repeat runs cost nothing."""
    path = Path(cache_dir) / (hashlib.sha1(f"{voice}|{text}".encode()).hexdigest()[:16] + ".wav")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["say", "-v", voice, "-o", str(path), "--file-format=WAVE",
                        "--data-format=LEI16@16000", text], check=True)
    return read_wav(path)[0]


def _filter(x, gain) -> np.ndarray:
    """Multiply the spectrum of x by gain(frequency_hz)."""
    return np.fft.irfft(np.fft.rfft(x) * gain(np.fft.rfftfreq(len(x), 1 / SR)), len(x))


def _rms(x) -> float:
    return float(np.sqrt(np.mean(x ** 2)) + 1e-9)


def add_noise(x: np.ndarray, profile: str | None, snr_db: float = 15, seed: int = 0) -> np.ndarray:
    if not profile:
        return x
    if profile not in NOISES:
        raise ValueError(f"noise must be one of {NOISES}")
    rng, n, t = np.random.default_rng(seed), len(x), np.arange(len(x)) / SR
    if profile == "fan":
        noise = _filter(rng.standard_normal(n), lambda f: 1 / (1 + (f / 300) ** 2)) + 0.3 * np.sin(2 * np.pi * 100 * t)
    elif profile == "traffic":
        noise = _filter(rng.standard_normal(n), lambda f: 1 / np.maximum(f, 30))  # brown rumble
        for start in rng.integers(0, max(n - SR // 2, 1), size=max(1, n // (3 * SR))):  # a horn every ~3 s
            seg = slice(start, start + int(0.4 * SR))
            noise[seg] += 3 * _rms(noise) * np.sign(np.sin(2 * np.pi * 420 * t[seg]) + np.sin(2 * np.pi * 520 * t[seg]))
    else:  # bad_line: narrowband speech, hiss, dropouts, clipping
        x = _filter(x, lambda f: ((f > 300) & (f < 3400)).astype(float))
        noise = rng.standard_normal(n)
    y = x + noise * (_rms(x) / _rms(noise)) / 10 ** (snr_db / 20)
    if profile == "bad_line":
        for start in rng.integers(0, max(n - SR // 10, 1), size=max(1, n // SR)):
            y[start:start + int(rng.uniform(0.06, 0.12) * SR)] = 0
        y = np.clip(y, -0.3, 0.3) / 0.3 * 0.9
    return np.clip(y, -1, 1).astype(np.float32)


def speech_end(x: np.ndarray, sr=SR, frame_ms=20) -> float:
    """Seconds at which the last frame louder than 10% of the peak frame ends."""
    f = int(sr * frame_ms / 1000)
    rms = np.sqrt(np.mean(x[: len(x) // f * f].reshape(-1, f) ** 2, axis=1))
    loud = np.nonzero(rms > 0.1 * rms.max())[0] if len(rms) and rms.max() > 0 else []
    return (loud[-1] + 1) * f / sr if len(loud) else 0.0


_whisper = None


def stt(x: np.ndarray, model="small", language=None) -> str:
    global _whisper
    if _whisper is None:
        from faster_whisper import WhisperModel  # optional dep: pip install vat[audio]
        _whisper = WhisperModel(model, device="cpu", compute_type="int8")
    segments, _ = _whisper.transcribe(x, beam_size=1, vad_filter=True, language=language)
    return " ".join(s.text.strip() for s in segments)
