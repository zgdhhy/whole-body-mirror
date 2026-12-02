"""The desktop's own file dialog (zenity / kdialog) on the machine running the arena, for the web pages' import
dialogs when the browser is on the same desktop (the pages' in-page server file browser works from any browser).
Paths are always on the machine running the arena.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path


def native_backend() -> str | None:
    """'zenity' / 'kdialog' when a desktop dialog can be shown, else None."""
    if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        return None
    for tool in ("zenity", "kdialog"):
        if shutil.which(tool):
            return tool
    return None


def native_pick(tool: str, title: str, start: Path, folder: bool, patterns: list[str]) -> Path | None:
    """Blocks until the dialog is closed; None when cancelled."""
    if tool == "zenity":
        cmd = ["zenity", "--file-selection", f"--title={title}", f"--filename={start}/"]
        if folder:
            cmd.append("--directory")
        else:
            if patterns:
                cmd.append(f"--file-filter={' '.join(patterns)} | {' '.join(patterns)}")
            cmd.append("--file-filter=* | *")
    else:
        cmd = (["kdialog", "--title", title, "--getexistingdirectory", str(start)] if folder else
               ["kdialog", "--title", title, "--getopenfilename", str(start), " ".join(patterns) or "*"])
    r = subprocess.run(cmd, capture_output=True, text=True, check=False)
    out = r.stdout.strip()
    return Path(out) if r.returncode == 0 and out else None
