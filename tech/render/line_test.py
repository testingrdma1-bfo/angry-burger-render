"""Test the drawn line style: one running line makes two talking figures and a scene.

Synthetic test lines and simple original shapes only. No show content, no uploads,
no secrets. Reuses the speech and mouth timing stages.
Usage: python line_test.py OUTPUT_DIR
"""
import json
import math
import os
import platform
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import cv2
import numpy as np

import stage_lipsync
import stage_tts
from common import ffprobe_duration, load_config, run_cmd
from validate_runner import RHUBARB_ZIP, fetch

W, H, FPS = 1920, 1080, 24
N = 1600  # points in the line, the same for every shape so shapes can morph
BASE = 800  # height of the resting line
BG, INK, ACCENT = (32, 24, 18), (235, 242, 245), (70, 180, 255)  # BGR
INTRO, OUTRO = 2.5, 4.0  # seconds of drawing before the talk and of scene after it
# mouth half width and half height for each Rhubarb letter
MOUTH = {"X": (30, 0), "A": (28, 0), "B": (34, 7), "C": (34, 16), "D": (38, 28),
         "E": (27, 20), "F": (15, 13), "G": (32, 6), "H": (30, 18)}
FACES = {"a": (560, 430), "b": (1360, 430)}  # head centres

TEST_SCENE = {
    "title": "line test",
    "characters": {"a": {"voice": "am_adam", "lang": "en-us"},
                   "b": {"voice": "bm_george", "lang": "en-gb"}},
    "lines": [
        {"who": "a", "text": "This is one line, drawn by code on an ordinary processor."},
        {"who": "b", "text": "Then the same line has to give me a mouth that moves."},
        {"who": "a", "text": "Each mouth should move only while its owner speaks."},
        {"who": "b", "text": "After that, the line turns into a place."},
    ],
}


def arc(cx, cy, r, a0, a1, steps=60):
    """Points on a circle, angles in degrees, y pointing down."""
    return [(cx + r * math.cos(math.radians(a)), cy + r * math.sin(math.radians(a)))
            for a in np.linspace(a0, a1, steps)]


def figures():
    """One stroke: ground, round headed figure, ground, square headed figure, ground."""
    a, y = FACES["a"]
    b, _ = FACES["b"]
    left = [(0, BASE), (a - 250, BASE), (a - 220, 690), (a - 160, 640), (a - 55, 615), (a - 50, 570)]
    left += arc(a, y, 150, 110, 430)
    left += [(a + 50, 570), (a + 55, 615), (a + 160, 640), (a + 220, 690), (a + 250, BASE)]
    right = [(b - 250, BASE), (b - 235, 660), (b - 60, 625), (b - 55, 575), (b - 130, 545),
             (b - 145, 330), (b - 100, 285), (b - 40, 300), (b + 10, 260), (b + 45, 295),
             (b + 115, 285), (b + 145, 340), (b + 130, 545), (b + 55, 575), (b + 60, 625),
             (b + 235, 660), (b + 250, BASE), (W, BASE)]
    return left + right


def place():
    """A sample scene: hill, house with a door, tree, sun."""
    pts = [(0, BASE), (120, BASE)]
    pts += [(x, BASE - 180 * math.sin(math.pi * (x - 120) / 520)) for x in range(130, 640, 10)]
    pts += [(760, BASE), (760, 520), (720, 520), (930, 340), (1140, 520), (1100, 520), (1100, BASE),
            (970, BASE), (970, 650), (890, 650), (890, BASE), (890, BASE), (1360, BASE), (1390, 600)]
    pts += arc(1400, 500, 120, 100, 440)
    pts += [(1410, 600), (1440, BASE), (1620, BASE), (1680, 360)]
    pts += arc(1680, 270, 90, 90, 450)
    pts += [(1700, 380), (1760, BASE), (W, BASE)]
    return pts


def resample(pts, n=N):
    p = np.asarray(pts, dtype=np.float64)
    d = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])
    s = np.linspace(0, d[-1], n)
    return np.stack([np.interp(s, d, p[:, 0]), np.interp(s, d, p[:, 1])], axis=1)


def ease(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def stroke(frame, pts, color=INK, width=7, closed=False):
    cv2.polylines(frame, [np.round(pts).astype(np.int32)], closed, color, width, cv2.LINE_AA)


def draw_frame(t, talk_end, cues, lines, shapes):
    flat, people, scene = shapes
    frame = np.full((H, W, 3), BG, dtype=np.uint8)
    if t < INTRO:  # the line runs across the screen and draws the figures
        k = max(2, int(N * ease(t / INTRO)))
        stroke(frame, people[:k])
        cv2.circle(frame, tuple(np.round(people[k - 1]).astype(int)), 14, ACCENT, -1, cv2.LINE_AA)
        return frame

    after = t - talk_end
    speaker = next((ln["who"] for ln in lines if ln["start"] <= t < ln["end"]), None)
    pts = people.copy()
    # a small living wobble everywhere, and a bounce for whoever is talking
    pts[:, 1] += 1.5 * np.sin(pts[:, 0] / 90 + t * 5)
    if speaker:
        cx = FACES[speaker][0]
        near = np.clip(1 - np.abs(pts[:, 0] - cx) / 260, 0, 1) * np.clip((BASE - pts[:, 1]) / 300, 0, 1)
        pts[:, 1] -= 14 * near * abs(math.sin(t * 7))
    if after > 0:  # figures melt into a flat line, then the line becomes the scene
        if after < 1.0:
            pts = pts + (flat - pts) * ease(after)
        else:
            pts = flat + (scene - flat) * ease((after - 1.0) / 1.5)
    stroke(frame, pts)

    if after <= 0:
        for who, (cx, cy) in FACES.items():
            for dx in (-48, 48):
                cv2.circle(frame, (cx + dx, cy - 35), 9, INK, -1, cv2.LINE_AA)
            letter = next((c["value"] for c in cues[who] if c["start"] <= t < c["end"]), "X")
            w, h = MOUTH[letter]
            if h == 0:
                stroke(frame, [(cx - w, cy + 55), (cx + w, cy + 55)], width=6)
            else:
                cv2.ellipse(frame, (cx, cy + 58), (w, int(h * 1.4)), 0, 0, 360, ACCENT, 6, cv2.LINE_AA)
    return frame


def main():
    out = Path(sys.argv[1]).resolve()
    cache = out / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    seconds = {}
    mark = time.perf_counter()

    def step(name):
        nonlocal mark
        now = time.perf_counter()
        seconds[name] = round(now - mark, 2)
        mark = now

    fetch(cache)
    with zipfile.ZipFile(cache / RHUBARB_ZIP) as z:
        z.extractall(cache)
    next(p for p in cache.rglob("rhubarb") if p.is_file()).chmod(0o755)
    step("download_and_unpack")

    scene_file = out / "scene.json"
    scene_file.write_text(json.dumps(TEST_SCENE), encoding="utf-8")
    cfg = load_config()
    cfg.update(scene_file=str(scene_file), work_dir=str(out / "work"), tools_dir=str(cache), models_dir=str(cache))
    for name, mod in (("speech", stage_tts), ("mouth_timing", stage_lipsync)):
        r = mod.run(cfg)
        if not r["ok"]:
            raise RuntimeError(f"{name} failed: {r}")
        step(name)

    audio = out / "work" / "audio"
    meta = json.loads((audio / "lines.json").read_text())
    cues = {who: json.loads((out / "work" / "cues" / f"{who}.json").read_text())["mouthCues"]
            for who in TEST_SCENE["characters"]}
    for items in cues.values():
        for c in items:
            c["start"] += INTRO
            c["end"] += INTRO
    lines = [{**ln, "start": ln["start"] + INTRO, "end": ln["end"] + INTRO} for ln in meta["lines"]]
    talk_end = INTRO + meta["total_seconds"]
    total = talk_end + OUTRO
    shapes = (resample([(0, BASE), (W, BASE)]), resample(figures()), resample(place()))

    video = out / "line_test.mp4"
    enc = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
         "-r", str(FPS), "-i", "-", "-i", str(audio / "mix.wav"),
         "-af", f"adelay={int(INTRO * 1000)}:all=1,apad", "-c:v", "libx264", "-preset", "veryfast",
         "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "160k", "-t", f"{total:.3f}",
         "-movflags", "+faststart", str(video)], stdin=subprocess.PIPE)
    for i in range(int(round(total * FPS))):
        enc.stdin.write(draw_frame(i / FPS, talk_end, cues, lines, shapes).tobytes())
    enc.stdin.close()
    if enc.wait() != 0:
        raise RuntimeError("ffmpeg encode failed")
    step("draw_and_encode")

    # stills for a person to look at
    marks = {"drawing": INTRO * 0.6, "talk_a": (lines[0]["start"] + lines[0]["end"]) / 2,
             "talk_b": (lines[1]["start"] + lines[1]["end"]) / 2, "scene": total - 0.5}
    for name, t in marks.items():
        run_cmd(["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{t:.3f}", "-i", video,
                 "-frames:v", "1", out / f"still_{name}.png"])

    # each mouth should open in its own lines and stay shut in the other's
    ts = np.arange(INTRO, talk_end, 0.02)
    checks = {}
    for who in cues:
        opened = np.array([any(c["start"] <= t < c["end"] and c["value"] not in "XA" for c in cues[who]) for t in ts])
        own = np.array([any(ln["who"] == who and ln["start"] <= t < ln["end"] for ln in lines) for t in ts])
        other = np.array([any(ln["who"] != who and ln["start"] <= t < ln["end"] for ln in lines) for t in ts])
        checks[who] = {"open_in_own_lines": round(float(opened[own].mean()), 3),
                       "open_in_other_lines": round(float(opened[other].mean()), 3)}
    length = ffprobe_duration(video)
    passed = (length is not None and abs(length - total) <= 0.15
              and all(c["open_in_own_lines"] >= 0.5 and c["open_in_other_lines"] <= 0.1 for c in checks.values()))
    compute = sum(v for k, v in seconds.items() if k != "download_and_unpack")
    result = {"host": {"platform": platform.platform(), "cpus": os.cpu_count()},
              "seconds": seconds, "video_seconds": length, "video_bytes": video.stat().st_size,
              "compute_per_video_second": round(compute / total, 3), "mouth_checks": checks, "passed": passed}
    (out / "results.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
