"""Original 112 BPM electronic underscore synthesized from waveforms.

No samples, loops, recordings, or third-party compositions are used.
The score is deterministic so a later render reproduces the same mix.
"""

from __future__ import annotations

import math

import numpy as np

BPM = 112
RATE = 24000
BEAT = 60 / BPM


def hz(midi: int) -> float:
    return 440.0 * 2 ** ((midi - 69) / 12)


def render_music(seconds: float, scene_durations: list[float]) -> np.ndarray:
    n = round(seconds * RATE)
    out = np.zeros(n, dtype=np.float32)
    rng = np.random.default_rng(2017)
    borders = np.cumsum([0, *scene_durations])
    # Bm7, Gmaj9, Dadd9, Aadd9. Chord tones are played as a short arpeggio;
    # the pattern avoids a recognizable existing melody.
    chords = [
        (47, 59, 62, 66, 69),
        (43, 55, 59, 62, 69),
        (38, 57, 61, 64, 69),
        (45, 57, 61, 64, 71),
    ]

    def add(start: float, signal: np.ndarray) -> None:
        i = round(start * RATE)
        if i >= n or i + len(signal) <= 0:
            return
        lo = max(i, 0)
        hi = min(i + len(signal), n)
        out[lo:hi] += signal[lo - i : hi - i]

    total_beats = math.ceil(seconds / BEAT)
    for beat in range(total_beats):
        now = beat * BEAT
        scene = min(len(scene_durations) - 1, int(np.searchsorted(borders, now, side="right") - 1))
        sparse = scene in (3, 4)
        ending = scene == 7
        energy = [0.83, 1.04, 0.90, 0.76, 0.81, 1.02, 1.07, 0.86][scene]
        # Leave room for a final resolved chord over the paper credits.
        if now >= seconds - 3.0:
            break
        chord = chords[(beat // 16) % len(chords)]
        phase = beat % 4

        # Warm, short kick on beats one and three; denser during results.
        if scene in (1, 6) or phase == 0 or (phase == 2 and not sparse and not ending):
            t = np.arange(round(0.20 * RATE), dtype=np.float32) / RATE
            freq = 52 + 55 * np.exp(-27 * t)
            wave = np.sin(2 * np.pi * np.cumsum(freq) / RATE)
            add(now, energy * 0.25 * wave * np.exp(-24 * t))

        # Soft snare on beats two and four.
        if phase in (1, 3) and scene in (1, 2, 5, 6):
            t = np.arange(round(0.13 * RATE), dtype=np.float32) / RATE
            noise = rng.standard_normal(len(t)).astype(np.float32)
            high = noise - np.convolve(noise, np.ones(41) / 41, mode="same")
            add(now, energy * 0.042 * high * np.exp(-35 * t))

        # Quiet eighth-note hats provide motion without a sleepy slow pulse.
        hats = {1: (0, BEAT / 2, BEAT * 0.75), 6: (0, BEAT / 2), 5: (BEAT / 2,)}
        for offset in hats.get(scene, ()):
            t = np.arange(round(0.045 * RATE), dtype=np.float32) / RATE
            noise = rng.standard_normal(len(t)).astype(np.float32)
            high = noise - np.convolve(noise, np.ones(21) / 21, mode="same")
            add(now + offset, energy * 0.012 * high * np.exp(-75 * t))

        # Bouncy bass supports the harmony.
        if phase in (0, 2):
            t = np.arange(round(0.28 * RATE), dtype=np.float32) / RATE
            f = hz(chord[0])
            bass = np.sin(2 * np.pi * f * t) + 0.20 * np.sin(4 * np.pi * f * t)
            add(now, energy * 0.11 * bass * np.exp(-11 * t))

        # A simple plucked synth on offbeats.
        for step in (0,) if sparse or ending else (0, 1):
            note = chord[[1, 3, 2, 4, 3, 2, 1, 4][(beat * 2 + step) % 8]]
            if scene in (0, 5) and step == 1:
                note += 12
            t = np.arange(round(0.23 * RATE), dtype=np.float32) / RATE
            f = hz(note)
            pluck = np.sin(2 * np.pi * f * t) + 0.18 * np.sin(6 * np.pi * f * t)
            env = (1 - np.exp(-150 * t)) * np.exp(-18 * t)
            add(now + step * BEAT / 2, energy * (0.028 if sparse else 0.045) * pluck * env)

    t = np.arange(round(2.8 * RATE), dtype=np.float32) / RATE
    for i, note in enumerate((50, 57, 62, 66)):
        env = (1 - np.exp(-64 * t)) * np.exp(-2.2 * t)
        add(seconds - 3 + i * 0.055, 0.062 * np.sin(2 * np.pi * hz(note) * t) * env)
    out[-RATE:] *= np.linspace(1, 0, RATE)

    rms = float(np.sqrt(np.mean(out * out)))
    if rms:
        out *= 0.05 / rms  # nominal music stem −26 dBFS before voice ducking
    return out


def chime(strength: float = 0.018, pitch: float = 1.0) -> np.ndarray:
    """A short original two-tone 'ting' for chosen visual reveals."""
    t = np.arange(round(0.19 * RATE), dtype=np.float32) / RATE
    env = (1 - np.exp(-220 * t)) * np.exp(-25 * t)
    return (
        strength
        * env
        * (np.sin(2 * np.pi * 1047 * pitch * t) + 0.38 * np.sin(2 * np.pi * 1568 * pitch * t))
    )
