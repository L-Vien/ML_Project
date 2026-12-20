"""Render the eight scenes, mix the narration and music, and export MP4 and SRT."""

from __future__ import annotations

import json
import subprocess
import sys
import wave
from pathlib import Path
from tempfile import TemporaryDirectory

import av
import imageio_ffmpeg
import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d

from src.music import RATE, chime, render_music

ROOT = Path(__file__).resolve().parent
CUES = json.loads((ROOT / "assets" / "cues.json").read_text(encoding="utf-8"))
SCENES = list(CUES)
OUTPUT = ROOT / "build"


def run(args: list[str]) -> None:
    subprocess.run(args, cwd=ROOT, check=True)


def read_wav(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as wav:
        if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) != (1, 2, RATE):
            raise ValueError(f"{path.name} must be mono, 16-bit PCM at {RATE} Hz")
        if abs(wav.getnframes() - RATE * CUES[path.stem]["duration"]) > 1:
            raise ValueError(f"Audio duration mismatch in {path.name}")
        return np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2").copy()


def write_wav(path: Path, audio: np.ndarray) -> None:
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(RATE)
        wav.writeframes((np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes())


def create_mix(path: Path) -> None:
    """Duck an original upbeat score beneath one narrator; add selected chimes."""
    pcm = np.concatenate([read_wav(ROOT / "assets" / "audio" / f"{scene}.wav") for scene in SCENES])
    voice = pcm.astype(np.float32) / 32768
    voice *= 1.05
    music = render_music(len(voice) / RATE, [CUES[s]["duration"] for s in SCENES])
    block = RATE // 10
    padded = np.pad(voice, (0, (-len(voice)) % block))
    active = np.max(np.abs(padded.reshape(-1, block)), axis=1) > 0.012
    active = maximum_filter1d(active.astype(np.float32), size=7)
    smooth_active = gaussian_filter1d(active, sigma=2.0)
    gain = np.repeat(0.60 - 0.25 * smooth_active, block)[: len(voice)]
    music *= gain  # approximately −35 dBFS under speech; rises in pauses
    audio = voice + music
    chime_beats = {
        "Scene0_Hook": (2,),
        "Scene1_Problem": (5,),
        "Scene3_RankConstraint": (8,),
        "Scene4_HierarchicalSoftmax": (5, 11),
        "Scene5_NgramHashing": (5, 13),
        "Scene6_Experiments": (1,),
        "Scene7_Conclusion": (5,),
    }
    offset = 0
    for scene in SCENES:
        cues = CUES[scene]
        for index in chime_beats.get(scene, ()):
            # The chime lands as the memory counter reaches 122 MB.
            delay = 2.15 if scene == "Scene3_RankConstraint" else 0
            pos = round((offset + cues["sentences"][index]["start"] + delay) * RATE)
            sound = chime(strength=0.028)
            end = min(len(audio), pos + len(sound))
            audio[pos:end] += sound[: end - pos]
        if scene == "Scene5_NgramHashing":
            # Second, higher note as the two final bigrams stand out.
            pos = round((offset + cues["sentences"][5]["start"] + 0.22) * RATE)
            reply = chime(pitch=1.25, strength=0.023)
            audio[pos : pos + len(reply)] += reply
        if scene == "Scene1_Problem":
            start_tick = cues["sentences"][3]["start"]
            stop_tick = cues["sentences"][5]["start"]
            for t0 in np.arange(start_tick, stop_tick, 0.54):
                pos = round((offset + t0) * RATE)
                t = np.arange(round(0.035 * RATE), dtype=np.float32) / RATE
                tick = 0.006 * np.sin(2 * np.pi * 880 * t) * np.exp(-90 * t)
                audio[pos : pos + len(tick)] += tick
        offset += cues["duration"]
    peak = np.max(np.abs(audio))
    if peak > 0.708:
        audio *= 0.708 / peak  # ceiling about −3 dBFS
    write_wav(path, audio)


def timestamp(seconds: float) -> str:
    hours, remainder = divmod(round(seconds * 1000), 3600000)
    minutes, remainder = divmod(remainder, 60000)
    secs, ms = divmod(remainder, 1000)
    return f"{hours:02}:{minutes:02}:{secs:02},{ms:03}"


def subtitles() -> str:
    blocks = []
    offset = 0
    for name, cue in CUES.items():
        previous = 0
        for line in cue["sentences"]:
            start, end = line["start"], line["end"]
            if not previous <= start < end <= cue["speech_end"] <= cue["duration"]:
                raise ValueError(f"Invalid subtitle timing in {name}: {line}")
            times = f"{timestamp(offset + start)} --> {timestamp(offset + end)}"
            blocks.append(f"{len(blocks) + 1}\n{times}\n{line['text']}\n")
            previous = end
        offset += cue["duration"]
    return "\n".join(blocks)


def render(work: Path) -> None:
    """Render in a temporary directory, keeping the submitted video intact."""
    mix = work / "mix.wav"
    text = subtitles()
    create_mix(mix)
    run(
        [
            sys.executable,
            "-B",
            "-m",
            "manim",
            "-qh",
            "--fps",
            "60",
            "-v",
            "ERROR",
            "--progress_bar",
            "none",
            "--media_dir",
            str(work),
            "src/scenes.py",
            *SCENES,
        ]
    )
    clips = work / "videos" / "scenes" / "1080p60"
    playlist = clips / "concat.txt"
    parts = []
    for name, cue in CUES.items():
        part = clips / f"{name}.mp4"
        with av.open(str(part)) as container:
            video = container.streams.video[0]
            if video.frames != cue["duration"] * 60:
                raise ValueError(f"Unexpected frame count for {name}: {video.frames}")
        parts.append(f"file '{part.name}'")
    playlist.write_text("\n".join(parts) + "\n", encoding="utf-8")
    result = work / "fasttext_vi.mp4"
    run(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "concat",
            "-i",
            str(playlist),
            "-i",
            str(mix),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-movflags",
            "+faststart",
            str(result),
        ]
    )
    expected = sum(cue["duration"] for cue in CUES.values())
    with av.open(str(result)) as container:
        video = container.streams.video[0]
        audio = container.streams.audio[0]
        if (video.width, video.height, video.average_rate) != (1920, 1080, 60):
            raise ValueError("Expected 1080p60 video")
        for stream in (video, audio):
            if abs(float(stream.duration * stream.time_base) - expected) > 0.05:
                raise ValueError(f"{stream.type} duration differs from the script")
    result.replace(OUTPUT / result.name)
    (OUTPUT / "fasttext_vi.srt").write_text(text, encoding="utf-8")
    print(f"Exported {expected} seconds to {OUTPUT}")


if __name__ == "__main__":
    OUTPUT.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=OUTPUT) as folder:
        render(Path(folder))
