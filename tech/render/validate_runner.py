"""Runner validation: prove the render tools start and run on a host, and time them.

Synthetic test lines and plain shapes only. No show content, no uploads, no secrets.
Usage: python validate_runner.py OUTPUT_DIR
"""
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

RHUBARB_ZIP = "Rhubarb-Lip-Sync-1.13.0-Linux.zip"
DOWNLOADS = {
    RHUBARB_ZIP: ("https://github.com/DanielSWolf/rhubarb-lip-sync/releases/download/v1.13.0/", "bd260905e88d0bdadbd4d7b452cae3b78a880fe27d10d51586772f84aac69f71"),
    "kokoro-v1.0.onnx": ("https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/", "7d5df8ecf7d4b1878015a32686053fd0eebe2bc377234608764cc0ef3636a6c5"),
    "voices-v1.0.bin": ("https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/", "bca610b8308e8d99f32e6fe4197e7ec01679264efed0cac9140fe9c29f1fbf7d"),
}
LINES = [
    ("a", "am_adam", "en-us", "This is a test of the render host, not a script."),
    ("b", "bm_george", "en-gb", "A second voice answers so we can check two mouths."),
    ("a", "am_adam", "en-us", "Each mouth should move only on its own line."),
    ("b", "bm_george", "en-gb", "That concludes the test."),
]
OPEN = {"X": 2, "A": 3, "B": 10, "C": 28, "D": 48, "E": 34, "F": 16, "G": 14, "H": 30}
W, H, FPS, SR, GAP = 1920, 1080, 24, 24000, 0.35


def run(cmd):
    r = subprocess.run([str(c) for c in cmd], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"{cmd[0]} failed: {r.stderr[-400:]}")
    return r.stdout


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch(cache):
    for name, (base, want) in DOWNLOADS.items():
        dest = cache / name
        if not dest.exists():
            tmp = cache / (name + ".part")
            urllib.request.urlretrieve(base + name, tmp)
            tmp.replace(dest)
        got = sha256(dest)
        if want is None or got != want:
            raise RuntimeError(f"hash mismatch or missing pin for {name}: {got}")


def main():
    out = Path(sys.argv[1]).resolve()
    cache = out / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    result = {"host": {"platform": platform.platform(), "cpus": os.cpu_count(),
                       "python": platform.python_version(),
                       "ffmpeg": run(["ffmpeg", "-version"]).splitlines()[0],
                       "disk_free_gb": round(shutil.disk_usage(out).free / 1e9, 1)},
              "seconds": {}, "checks": {}}
    mark = time.perf_counter()

    def step(name):
        nonlocal mark
        now = time.perf_counter()
        result["seconds"][name] = round(now - mark, 2)
        mark = now

    fetch(cache)
    with zipfile.ZipFile(cache / RHUBARB_ZIP) as z:
        z.extractall(cache)
    rhubarb = next(p for p in cache.rglob("rhubarb") if p.is_file())
    rhubarb.chmod(0o755)
    step("download_and_unpack")

    import cv2
    import numpy as np
    import soundfile as sf
    from kokoro_onnx import Kokoro

    kokoro = Kokoro(str(cache / "kokoro-v1.0.onnx"), str(cache / "voices-v1.0.bin"))
    clips, cursor = [], 0.5
    for who, voice, lang, text in LINES:
        samples, rate = kokoro.create(text, voice=voice, lang=lang)
        assert rate == SR
        clips.append((who, cursor, np.asarray(samples, dtype=np.float32)))
        cursor += len(samples) / SR + GAP
    total = cursor - GAP + 0.5
    tracks = {w: np.zeros(int(round(total * SR)), dtype=np.float32) for w in ("a", "b")}
    for who, start, samples in clips:
        s = int(round(start * SR))
        tracks[who][s:s + len(samples)] += samples
    for who, data in tracks.items():
        sf.write(out / f"{who}.wav", data, SR, subtype="PCM_16")
    sf.write(out / "mix.wav", np.clip(tracks["a"] + tracks["b"], -1, 1), SR, subtype="PCM_16")
    step("speech")

    cues = {}
    for who in tracks:
        run([rhubarb, "-f", "json", "--quiet", "-o", out / f"{who}.json", out / f"{who}.wav"])
        cues[who] = json.loads((out / f"{who}.json").read_text())["mouthCues"]
        result["checks"][f"mouth_cues_{who}"] = len(cues[who])
    step("mouth_timing")

    from faster_whisper import WhisperModel

    run(["ffmpeg", "-y", "-loglevel", "error", "-i", out / "mix.wav", "-ar", "16000", "-ac", "1", out / "mix16.wav"])
    audio16, _ = sf.read(out / "mix16.wav", dtype="float32")
    model = WhisperModel("tiny.en", device="cpu", compute_type="int8", download_root=str(cache / "whisper"))
    segments = list(model.transcribe(audio16, language="en", beam_size=1)[0])
    result["checks"]["caption_segments"] = len(segments)
    step("captions")

    video = out / "validation.mp4"
    enc = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
         "-r", str(FPS), "-i", "-", "-i", str(out / "mix.wav"), "-c:v", "libx264", "-preset", "veryfast",
         "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(video)], stdin=subprocess.PIPE)
    base = np.full((H, W, 3), (40, 60, 90), dtype=np.uint8)
    for x in (640, 1280):
        cv2.circle(base, (x, 480), 220, (230, 190, 140), -1, cv2.LINE_AA)
    for i in range(int(total * FPS)):
        t = i / FPS
        frame = base.copy()
        for who, x in (("a", 640), ("b", 1280)):
            letter = next((c["value"] for c in cues[who] if c["start"] <= t < c["end"]), "X")
            cv2.ellipse(frame, (x, 560), (80, OPEN[letter]), 0, 0, 360, (50, 20, 25), -1, cv2.LINE_AA)
        enc.stdin.write(frame.tobytes())
    enc.stdin.close()
    if enc.wait() != 0:
        raise RuntimeError("ffmpeg encode failed")
    step("assembly")

    length = float(run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", video]))
    result["video_seconds"] = round(length, 2)
    result["total_seconds"] = round(sum(result["seconds"].values()), 2)
    result["checks"]["duration_match"] = abs(length - total) <= 0.15
    result["passed"] = bool(result["checks"]["duration_match"] and result["checks"]["caption_segments"]
                            and result["checks"]["mouth_cues_a"] and result["checks"]["mouth_cues_b"])
    (out / "results.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
