"""T3. Whisper on CPU (faster-whisper). Writes an SRT and a word error rate."""
import json
import re
import sys
import time

import soundfile as sf

from common import folder, load_config, load_scene, run_cmd


def norm(s):
    return re.sub(r"[^a-z0-9' ]", " ", s.lower()).split()


def wer(ref, hyp):
    r, h = norm(ref), norm(hyp)
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = d[j]
            d[j] = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
            prev = cur
    return d[len(h)] / max(len(r), 1)


def stamp(t):
    ms = int(round(t * 1000))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def run(cfg=None):
    cfg = cfg or load_config()
    scene = load_scene(cfg)
    work = folder(cfg, "work_dir")
    audio = work / "audio"
    out_dir = work / "captions"
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    from faster_whisper import WhisperModel

    model = WhisperModel(cfg["whisper"]["model_size"], device="cpu",
                         compute_type=cfg["whisper"]["compute_type"],
                         download_root=str(folder(cfg, "models_dir") / "whisper"))
    load_seconds = time.perf_counter() - t0

    # Hand Whisper a 16 kHz mono float array made with FFmpeg. This avoids
    # faster-whisper's own decoder, which broke against PyAV 19.1.0
    # (unexpected keyword 'metadata_errors') when this harness was first run.
    wav16 = audio / "mix_16k.wav"
    code, so, se = run_cmd(["ffmpeg", "-y", "-loglevel", "error", "-i", audio / "mix.wav",
                            "-ac", "1", "-ar", "16000", wav16])
    if code != 0:
        return {"ok": False, "error": "ffmpeg resample failed", "stderr_tail": se[-300:]}
    samples, rate = sf.read(str(wav16), dtype="float32")

    t1 = time.perf_counter()
    segments, info = model.transcribe(samples, language="en", beam_size=1, word_timestamps=True)
    segs = list(segments)
    transcribe_seconds = time.perf_counter() - t1

    with open(out_dir / "captions.srt", "w", encoding="utf-8") as f:
        for i, s in enumerate(segs, 1):
            f.write(f"{i}\n{stamp(s.start)} --> {stamp(s.end)}\n{s.text.strip()}\n\n")
    hyp = " ".join(s.text for s in segs)
    ref = " ".join(ln["text"] for ln in scene["lines"])
    rate = wer(ref, hyp)
    audio_seconds = info.duration
    return {
        "ok": len(segs) > 0,
        "model": cfg["whisper"]["model_size"],
        "model_load_seconds": round(load_seconds, 2),
        "transcribe_seconds": round(transcribe_seconds, 2),
        "audio_seconds": round(audio_seconds, 2),
        "transcribe_seconds_per_audio_second": round(transcribe_seconds / audio_seconds, 3),
        "segments": len(segs),
        "word_error_rate_vs_script": round(rate, 3),
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
    sys.exit(0)
