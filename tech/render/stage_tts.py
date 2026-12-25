"""T2. Kokoro text to speech on CPU. One audio track per character.

Each character track covers the whole scene length and is silent while other
characters speak, so mouth timings from every track share one clock.
"""
import json
import sys
import time

import numpy as np
import soundfile as sf

from common import folder, load_config, load_scene


def run(cfg=None):
    cfg = cfg or load_config()
    scene = load_scene(cfg)
    work = folder(cfg, "work_dir")
    audio = work / "audio"
    audio.mkdir(parents=True, exist_ok=True)
    models = folder(cfg, "models_dir")
    sr = cfg["tts"]["sample_rate"]
    gap = cfg["tts"]["gap_seconds"]

    t0 = time.perf_counter()
    from kokoro_onnx import Kokoro

    kokoro = Kokoro(str(models / cfg["tts"]["model_file"]), str(models / cfg["tts"]["voices_file"]))
    load_seconds = time.perf_counter() - t0

    t1 = time.perf_counter()
    clips = []
    cursor = 0.5
    for ln in scene["lines"]:
        ch = scene["characters"][ln["who"]]
        samples, rate = kokoro.create(
            ln["text"], voice=ch["voice"], speed=float(ch.get("speed", 1.0)), lang=ch.get("lang", "en-us")
        )
        if rate != sr:
            return {"ok": False, "error": f"model sample rate {rate} differs from config {sr}"}
        samples = np.asarray(samples, dtype=np.float32)
        dur = len(samples) / sr
        clips.append({"who": ln["who"], "text": ln["text"], "start": round(cursor, 3),
                      "end": round(cursor + dur, 3), "samples": samples})
        cursor += dur + gap
    synth_seconds = time.perf_counter() - t1

    total = cursor - gap + 0.5
    n = int(round(total * sr))
    tracks = {cid: np.zeros(n, dtype=np.float32) for cid in scene["characters"]}
    for c in clips:
        s = int(round(c["start"] * sr))
        tracks[c["who"]][s:s + len(c["samples"])] += c["samples"]
    mix = np.clip(sum(tracks.values()), -1.0, 1.0)
    for cid, arr in tracks.items():
        sf.write(str(audio / f"{cid}.wav"), arr, sr, subtype="PCM_16")
        text = " ".join(c["text"] for c in clips if c["who"] == cid)
        (audio / f"{cid}.txt").write_text(text, encoding="utf-8")
    sf.write(str(audio / "mix.wav"), mix, sr, subtype="PCM_16")
    lines = [{k: v for k, v in c.items() if k != "samples"} for c in clips]
    with open(audio / "lines.json", "w", encoding="utf-8") as f:
        json.dump({"total_seconds": round(total, 3), "lines": lines}, f, indent=2)

    return {
        "ok": True,
        "model_load_seconds": round(load_seconds, 2),
        "synth_seconds": round(synth_seconds, 2),
        "audio_seconds": round(total, 2),
        "speech_seconds": round(sum(c["end"] - c["start"] for c in clips), 2),
        "synth_seconds_per_speech_second": round(synth_seconds / sum(c["end"] - c["start"] for c in clips), 3),
        "lines": len(clips),
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
    sys.exit(0)
