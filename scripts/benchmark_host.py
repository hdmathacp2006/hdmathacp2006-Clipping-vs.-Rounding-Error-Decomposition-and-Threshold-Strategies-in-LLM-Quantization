"""Record machine and cache metadata beside CPU restoration timings."""

from __future__ import annotations

import json
import platform
from pathlib import Path
import subprocess

import numpy as np

from src.io import save_table


def cache_info() -> dict:
    if platform.system() == "Windows":
        command = (
            "Get-CimInstance Win32_Processor | Select-Object -First 1 "
            "Name,L2CacheSize,L3CacheSize | ConvertTo-Json -Compress"
        )
        try:
            completed = subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", command],
                                       check=True, capture_output=True, text=True, timeout=15)
            processor = json.loads(completed.stdout)
            return dict(cpu=processor["Name"], l2_kib=processor["L2CacheSize"], l3_kib=processor["L3CacheSize"])
        except (OSError, subprocess.SubprocessError, ValueError, KeyError):
            return {}
    levels = {}
    for directory in Path("/sys/devices/system/cpu/cpu0/cache").glob("index*"):
        try:
            level = (directory / "level").read_text().strip()
            size = (directory / "size").read_text().strip()
        except OSError:
            continue
        if level in {"2", "3"} and size.endswith("K"):
            levels[f"l{level}_kib"] = int(size[:-1])
    return levels


def record_restore_host(results: Path) -> None:
    row = dict(system=platform.system(), architecture=platform.machine(), python=platform.python_version(),
               numpy=np.__version__, cpu=platform.processor(), l2_kib="", l3_kib="")
    row.update(cache_info())
    save_table(results / "a3" / "restore_host.csv", [row])
