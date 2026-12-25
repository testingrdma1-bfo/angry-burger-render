"""T4. Assemble the cutout clip with OpenCV and FFmpeg.

Static layers (background, bodies, heads) are drawn once. Each distinct
combination of mouth shapes is drawn once as a still, and FFmpeg's concat
demuxer holds each still for its duration. One encode at the end.
"""
import bisect
import json
import sys
import time

import cv2
import numpy as np
import soundfile as sf

from common import ffprobe_duration, folder, load_config, load_scene, run_cmd

LETTERS = "ABCDEFGHX"
CHAR_W = 640


def load_rgba(path):
    im = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if im is None or im.ndim != 3 or im.shape[2] != 4:
        raise ValueError(f"layer is not a 4 channel PNG: {path}")
    return im


def crop_alpha(im):
    ys, xs = np.where(im[:, :, 3] > 0)
    if len(xs) == 0:
        return None
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    return im[y0:y1, x0:x1].copy(), int(x0), int(y0)


def paste(dst, rgba, x, y):
    h, w = rgba.shape[:2]
    H, W = dst.shape[:2]
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, W), min(y + h, H)
    if x1 <= x0 or y1 <= y0:
        return
    src = rgba[y0 - y:y1 - y, x0 - x:x1 - x]
    a = src[:, :, 3:4].astype(np.uint16)
    roi = dst[y0:y1, x0:x1].astype(np.uint16)
    dst[y0:y1, x0:x1] = ((src[:, :, :3].astype(np.uint16) * a + roi * (255 - a) + 127) // 255).astype(np.uint8)


class Cues:
    def __init__(self, items):
        self.items = sorted((c["start"], c["end"], c["value"]) for c in items)
        self.starts = [i[0] for i in self.items]

    def at(self, t):
        k = bisect.bisect_right(self.starts, t) - 1
        if k < 0:
            return "X"
        s, e, v = self.items[k]
        return v if t < e else "X"

    def boundaries(self):
        b = set()
        for s, e, _ in self.items:
            b.add(s)
            b.add(e)
        return b


def run(cfg=None):
    cfg = cfg or load_config()
    scene = load_scene(cfg)
    ids = list(scene["characters"])
    work = folder(cfg, "work_dir")
    art, audio, cue_dir = work / "art", work / "audio", work / "cues"
    frames = work / "frames"
    out_dir = work / "out"
    for d in (frames, out_dir):
        d.mkdir(parents=True, exist_ok=True)
    for old in frames.glob("*"):
        old.unlink()
    W, H, fps = cfg["video"]["width"], cfg["video"]["height"], cfg["video"]["fps"]

    t0 = time.perf_counter()
    base = cv2.imread(str(art / "background.png"), cv2.IMREAD_COLOR)
    if base is None or base.shape[:2] != (H, W):
        return {"ok": False, "error": f"background must be {W}x{H}"}
    x_start = (W - len(ids) * CHAR_W) // 2
    mouths = {}
    for i, cid in enumerate(ids):
        ox = x_start + i * CHAR_W
        for layer in ("body", "head"):
            im = load_rgba(art / cid / f"{cid}_{layer}.png")
            c = crop_alpha(im)
            if c:
                paste(base, c[0], ox + c[1], c[2])
        mouths[cid] = {}
        for letter in LETTERS:
            c = crop_alpha(load_rgba(art / cid / f"{cid}_mouth_{letter}.png"))
            mouths[cid][letter] = (c[0], ox + c[1], c[2])
    cues = {cid: Cues(json.loads((cue_dir / f"{cid}.json").read_text())["mouthCues"]) for cid in ids}
    lines = json.loads((audio / "lines.json").read_text())
    total = lines["total_seconds"]

    bounds = {0.0, total}
    for c in cues.values():
        bounds |= {min(max(b, 0.0), total) for b in c.boundaries()}
    bounds = sorted(bounds)
    segs = []
    for a, b in zip(bounds, bounds[1:]):
        if b - a < 1e-4:
            continue
        mid = (a + b) / 2
        state = tuple(cues[cid].at(mid) for cid in ids)
        if segs and segs[-1][2] == state:
            segs[-1][1] = b
        else:
            segs.append([a, b, state])

    names = {}
    for _, _, state in segs:
        if state in names:
            continue
        name = f"state_{len(names):04d}.png"
        names[state] = name
        img = base.copy()
        for cid, letter in zip(ids, state):
            m = mouths[cid][letter]
            paste(img, m[0], m[1], m[2])
        cv2.imwrite(str(frames / name), img, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    with open(frames / "list.txt", "w", encoding="utf-8") as f:
        for a, b, state in segs:
            f.write(f"file '{names[state]}'\nduration {b - a:.4f}\n")
        f.write(f"file '{names[segs[-1][2]]}'\n")
    render_seconds = time.perf_counter() - t0

    srt = work / "captions" / "captions.srt"
    out = out_dir / "pilot_test.mp4"
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", "list.txt",
           "-i", audio / "mix.wav"]
    if srt.exists():
        cmd += ["-i", srt]
    cmd += ["-map", "0:v", "-map", "1:a"]
    if srt.exists():
        cmd += ["-map", "2:s", "-c:s", "mov_text"]
    cmd += ["-vf", f"fps={fps},format=yuv420p", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
            "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart", "-t", f"{total:.3f}", out]
    t1 = time.perf_counter()
    code, so, se = run_cmd(cmd, cwd=frames)
    encode_seconds = time.perf_counter() - t1
    if code != 0 or not out.exists():
        return {"ok": False, "error": "ffmpeg failed", "stderr_tail": se[-500:]}

    # stills for a human to look at: middle of the first line of each character
    stills = []
    for cid in ids:
        first = next(ln for ln in lines["lines"] if ln["who"] == cid)
        mid = (first["start"] + first["end"]) / 2
        still = out_dir / f"still_{cid}.png"
        run_cmd(["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{mid:.3f}", "-i", out,
                 "-frames:v", "1", still])
        stills.append(still.name)

    # checks from the cues that drive the video
    chk = cfg["checks"]
    own = {cid: [(ln["start"], ln["end"]) for ln in lines["lines"] if ln["who"] == cid] for cid in ids}
    ts = np.arange(0, total, 0.02)
    per = {}
    passed = True
    for cid in ids:
        open_now = np.array([cues[cid].at(t) != "X" for t in ts])
        in_own = np.zeros(len(ts), dtype=bool)
        for a, b in own[cid]:
            in_own |= (ts >= a) & (ts < b)
        in_other = np.zeros(len(ts), dtype=bool)
        for oid in ids:
            if oid != cid:
                for a, b in own[oid]:
                    in_other |= (ts >= a) & (ts < b)
        own_open = float(open_now[in_own].mean()) if in_own.any() else 0.0
        other_open = float(open_now[in_other].mean()) if in_other.any() else 0.0
        letters = sorted({c[2] for c in cues[cid].items})
        ok = own_open >= chk["min_own_speech_open_fraction"] and other_open <= chk["max_other_speech_open_fraction"] \
            and len(letters) >= 4
        passed = passed and ok
        per[cid] = {"open_during_own_speech": round(own_open, 3),
                    "open_during_other_speech": round(other_open, 3),
                    "distinct_mouth_letters": "".join(letters), "ok": ok}
    vid_dur = ffprobe_duration(out)
    aud_dur = sf.info(str(audio / "mix.wav")).duration
    dur_ok = vid_dur is not None and abs(vid_dur - aud_dur) <= chk["max_duration_mismatch_seconds"]
    passed = passed and dur_ok
    return {
        "ok": bool(passed),
        "states_rendered": len(names),
        "segments": len(segs),
        "render_seconds": round(render_seconds, 2),
        "encode_seconds": round(encode_seconds, 2),
        "video_seconds": None if vid_dur is None else round(vid_dur, 2),
        "audio_seconds": round(aud_dur, 2),
        "duration_match": bool(dur_ok),
        "video_bytes": out.stat().st_size,
        "resolution": f"{W}x{H}",
        "captions_in_file": srt.exists(),
        "per_character_checks": per,
        "stills": stills,
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
    sys.exit(0)
