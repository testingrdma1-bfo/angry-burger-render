"""Time the pilot stages on a long synthetic show.

Synthetic lines and plain shapes only. No show content, no uploads, no secrets.
Usage: python benchmark.py OUTPUT_DIR MINUTES CHARACTERS
"""
import json
import os
import platform
import random
import sys
import time
import zipfile
from pathlib import Path

import make_placeholder_art
import stage_assemble
import stage_captions
import stage_lipsync
import stage_tts
from common import load_config
from validate_runner import RHUBARB_ZIP, fetch

VOICES = [("am_adam", "en-us"), ("bm_george", "en-gb"), ("af_heart", "en-us")]
PARTS = [
    ["This test line", "The next sample", "Our timing run", "A plain example", "This made up sentence"],
    ["checks how long the machine needs", "measures the speed of each step", "gives the mouths something to say",
     "fills the clock with ordinary words", "keeps both captions and sound busy"],
    ["before anyone plans a show.", "while nothing creative is used.", "on a free public runner.",
     "from the first minute to the last.", "with plain shapes on the screen."],
]


def script(minutes, n):
    """About 2.9 words per second, including the gaps between lines."""
    rng = random.Random(1)
    ids = [f"char{i + 1}" for i in range(n)]
    lines, words, i = [], 0, 0
    while words < minutes * 60 * 2.9:
        text = " ".join(rng.choice(p) for p in PARTS)
        lines.append({"who": ids[i % n], "text": text})
        words += len(text.split())
        i += 1
    chars = {c: {"voice": VOICES[k][0], "lang": VOICES[k][1], "speed": 1.0} for k, c in enumerate(ids)}
    return {"title": "benchmark", "characters": chars, "lines": lines}


def main():
    out = Path(sys.argv[1]).resolve()
    minutes, n = float(sys.argv[2]), int(sys.argv[3])
    if not 0 < minutes <= 30 or n not in (1, 2, 3):
        raise SystemExit("minutes must be above 0 and at most 30, characters 1 to 3")
    cache = out / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    fetch(cache)
    with zipfile.ZipFile(cache / RHUBARB_ZIP) as z:
        z.extractall(cache)
    next(p for p in cache.rglob("rhubarb") if p.is_file()).chmod(0o755)
    download = time.perf_counter() - start

    scene_file = out / "scene.json"
    scene_file.write_text(json.dumps(script(minutes, n)))
    cfg = load_config()
    cfg.update(scene_file=str(scene_file), work_dir=str(out / "work"), tools_dir=str(cache), models_dir=str(cache))
    make_placeholder_art.load_config = lambda: cfg
    make_placeholder_art.main()

    res = {"host": {"platform": platform.platform(), "cpus": os.cpu_count()},
           "minutes_asked": minutes, "characters": n,
           "download_seconds": round(download, 1), "stages": {}, "passed": False}
    total = 0.0
    for name, mod in [("speech", stage_tts), ("mouth_timing", stage_lipsync),
                      ("captions", stage_captions), ("assembly", stage_assemble)]:
        t0 = time.perf_counter()
        r = mod.run(cfg)
        secs = time.perf_counter() - t0
        total += secs
        res["stages"][name] = {"seconds": round(secs, 1), "detail": r}
        print(f"{name}: ok={r['ok']} {secs:.1f} s", flush=True)
        if not r["ok"]:
            break
    else:
        video = res["stages"]["assembly"]["detail"]["video_seconds"]
        res.update(passed=True, video_seconds=video, compute_seconds=round(total, 1),
                   compute_per_video_second=round(total / video, 3))
    (out / "results.json").write_text(json.dumps(res, indent=2))
    print(json.dumps({k: v for k, v in res.items() if k != "stages"}, indent=2))
    return 0 if res["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
