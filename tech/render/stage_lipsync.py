"""T1. Rhubarb Lip Sync, one run per character track."""
import json
import sys
import time

from common import folder, load_config, load_scene, rhubarb_exe, run_cmd


def run(cfg=None):
    cfg = cfg or load_config()
    scene = load_scene(cfg)
    work = folder(cfg, "work_dir")
    audio = work / "audio"
    cues_dir = work / "cues"
    cues_dir.mkdir(parents=True, exist_ok=True)
    exe = rhubarb_exe(cfg)
    if exe is None:
        return {"ok": False, "error": "rhubarb not found, run setup_tools.py"}
    per = {}
    ok = True
    for cid in scene["characters"]:
        out = cues_dir / f"{cid}.json"
        cmd = [exe, "-f", "json", "-r", cfg["rhubarb"]["recognizer"], "--quiet",
               "-d", audio / f"{cid}.txt", "-o", out, audio / f"{cid}.wav"]
        t0 = time.perf_counter()
        code, so, se = run_cmd(cmd)
        secs = time.perf_counter() - t0
        info = {"seconds": round(secs, 2), "returncode": code}
        if code == 0 and out.exists():
            data = json.loads(out.read_text(encoding="utf-8"))
            cues = data.get("mouthCues", [])
            info["cue_count"] = len(cues)
            info["letters_used"] = "".join(sorted({c["value"] for c in cues}))
            if len(cues) == 0:
                ok = False
        else:
            ok = False
            info["stderr_tail"] = (se or "")[-400:]
        per[cid] = info
    return {"ok": ok, "tracks": per,
            "total_seconds": round(sum(v["seconds"] for v in per.values()), 2)}


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
    sys.exit(0)
