"""Shared helpers for the ABS pilot harness. Placeholder tooling, proposal only."""
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def load_config():
    with open(ROOT / "config.json", encoding="utf-8") as f:
        return json.load(f)


def folder(cfg, key):
    d = ROOT / cfg[key]
    d.mkdir(parents=True, exist_ok=True)
    return d


def load_scene(cfg):
    with open(ROOT / cfg["scene_file"], encoding="utf-8") as f:
        return json.load(f)


def os_tag():
    return {"Windows": "Windows", "Darwin": "macOS", "Linux": "Linux"}.get(
        platform.system(), platform.system()
    )


def rhubarb_exe(cfg):
    names = ("rhubarb.exe",) if os_tag() == "Windows" else ("rhubarb",)
    tools = folder(cfg, "tools_dir")
    for n in names:
        for hit in tools.rglob(n):
            if hit.is_file():
                return hit
    return None


def run_cmd(cmd, cwd=None):
    """Run a command, return (returncode, stdout, stderr) as text."""
    r = subprocess.run(
        [str(c) for c in cmd],
        cwd=None if cwd is None else str(cwd),
        capture_output=True,
        text=True,
    )
    return r.returncode, r.stdout, r.stderr


def ffprobe_duration(path):
    code, out, err = run_cmd(
        [
            "ffprobe", "-v", "error", "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1", path,
        ]
    )
    if code != 0:
        return None
    try:
        return float(out.strip())
    except ValueError:
        return None


def machine_info():
    info = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "python": sys.version.split()[0],
    }
    try:
        import psutil  # optional

        info["ram_gb"] = round(psutil.virtual_memory().total / 2**30, 1)
    except Exception:
        try:
            pages = os.sysconf("SC_PHYS_PAGES")
            size = os.sysconf("SC_PAGE_SIZE")
            info["ram_gb"] = round(pages * size / 2**30, 1)
        except Exception:
            info["ram_gb"] = "unknown"
    return info
