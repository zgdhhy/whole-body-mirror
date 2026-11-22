"""Pick a folder / file on the machine running the arena, for the web front ends' import dialogs.

Two back ends:
  - native: the desktop's own dialog (zenity / kdialog) on the machine running the arena -- for a browser on the same
    desktop;
  - web: a file browser drawn with viser widgets in a modal -- works from any browser, including a remote one.
Paths are always on the machine running the arena.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import threading
from collections.abc import Callable
from pathlib import Path

MAX_ENTRIES = 200
PICKER_ZH = {  # Chinese for the strings WebBrowser passes through its ``t``
    "Go": "前往",
    "⬆ Up": "⬆ 上一级",
    "🏠 Home": "🏠 主目录",
    "✕ Cancel": "✕ 取消",
    "✔ Use this folder": "✔ 使用这个文件夹",
    "Filter": "过滤",
    "Contents": "内容",
    "open a folder, then use it": "进入目标文件夹后点「使用这个文件夹」",
    "open folders, click a file to use it": "进入文件夹，点击文件即可选择",
}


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


class WebBrowser:
    """A modal file browser built from viser widgets. `on_pick(path)` is called once with the chosen path."""

    def __init__(self, gui, title: str, start: Path, folder: bool, patterns: list[str], on_pick: Callable[[Path], None],
                 t: Callable[[str], str]):
        self.gui, self.folder, self.on_pick, self.t = gui, folder, on_pick, t
        self.suffixes = tuple(p.lstrip("*").lower() for p in patterns)
        self.lock = threading.Lock()
        self.entries: list = []
        self._quiet = False
        self.cwd = start if start.is_dir() else Path.home()
        self.modal = gui.add_modal(title)
        with self.modal:
            self.md_path = gui.add_markdown("")
            keys = ["⬆ Up", "🏠 Home", "✕ Cancel"]
            nav = gui.add_button_group(t("Go"), [t(k) for k in keys])
            nav.on_click(lambda ev: self._nav(keys[[t(k) for k in keys].index(ev.target.value)]))
            self.tx_filter = gui.add_text(t("Filter"), "")
            self.tx_filter.on_update(lambda _: None if self._quiet else self.show(self.cwd))
            if folder:
                gui.add_button(t("✔ Use this folder"), color="green").on_click(lambda _: self._pick(self.cwd))
            self.box = gui.add_folder(t("Contents"))
        self.show(self.cwd)

    def _nav(self, key: str) -> None:
        if key == "✕ Cancel":
            self.modal.close()
        elif key == "⬆ Up":
            self.go(self.cwd.parent)
        else:
            self.go(Path.home())

    def go(self, path: Path) -> None:
        """Enter a directory (clears the filter)."""
        self._quiet = True
        try:
            self.tx_filter.value = ""
        finally:
            self._quiet = False
        self.show(path)

    def _pick(self, path: Path) -> None:
        self.modal.close()
        self.on_pick(path)

    def show(self, path: Path) -> None:
        with self.lock:
            try:
                items = sorted((p for p in path.iterdir() if not p.name.startswith(".")), key=lambda p: p.name.lower())
            except OSError as e:
                self.md_path.content = f"`{path}`  \n⚠ {e}"
                return
            self.cwd = path
            f = self.tx_filter.value.strip().lower()
            dirs = [p for p in items if p.is_dir() and f in p.name.lower()]
            files = [] if self.folder else [p for p in items if p.is_file() and f in p.name.lower()
                                            and (not self.suffixes or p.name.lower().endswith(self.suffixes))]
            shown = (dirs + files)[:MAX_ENTRIES]
            more = len(dirs) + len(files) - len(shown)
            hint = self.t("open a folder, then use it") if self.folder else self.t("open folders, click a file to use it")
            self.md_path.content = f"`{path}`  \n{hint}" + (f"  \n… +{more}" if more > 0 else "")
            for h in self.entries:
                h.remove()
            self.entries = []
            with self.box:
                for p in shown:
                    if p.is_dir():
                        b = self.gui.add_button(f"📁 {p.name}", color="gray")
                        b.on_click(lambda _, p=p: self.go(p))
                    else:
                        b = self.gui.add_button(f"📄 {p.name}", color="blue")
                        b.on_click(lambda _, p=p: self._pick(p))
                    self.entries.append(b)
