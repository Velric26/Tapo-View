"""Identity of this program: what it is, what version, and which build a page is looking at."""

import os
import sys
from pathlib import Path

APP = "TapoView"

VERSION = "1.2.1"

INSTALLED = bool(getattr(sys, "frozen", False))     # the built .exe, not the source code

# Settings, log, recordings, Review pictures and models. Source code gets a folder of its
# own: Python from the Microsoft Store sees a private copy of this place, and writing the
# installed app's databases from both sides would damage them.
APP_DIR = Path(os.environ.get("TAPOVIEW_DATA")
               or Path(os.environ.get("LOCALAPPDATA") or Path.home() / ".config")
               / (APP if INSTALLED else f"{APP}-dev"))


def build_id() -> str:
    """Identity of the running code, so an open page can tell it is out of date.

    A server restart does not reload a window that is already open, which is how a
    fixed viewer keeps running yesterday's JavaScript. The page compares this with
    the one it was served and reloads itself when they differ, so it covers the
    launcher and every module: an edit anywhere is a new build.
    """
    root = Path(__file__).resolve().parent
    newest, total = 0, 0
    for path in ([Path(sys.executable)] if INSTALLED else
                 [root.parent / "tapoview.py", *root.glob("*.py"), *root.glob("*/*.py")]):
        try:
            stats = path.stat()
        except OSError:
            continue
        newest = max(newest, int(stats.st_mtime))
        total += stats.st_size
    return f"{newest}-{total}"


BUILD_ID = build_id()
