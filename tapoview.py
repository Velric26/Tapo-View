#!/usr/bin/env python3
"""Tapo camera multiview for a PC - the start of the program.

Watch the Tapo cameras on the local network side by side in their own window:
RTSP in, MJPEG out, served from this machine. The code lives in the `tapo`
package next to this file. `build.bat` turns both into the installed app.

    tapoview.py run --window        the viewer (the default command)
    tapoview.py setup               find and add cameras
    tapoview.py stop                stop the running viewer
    tapoview.py probe --hosts ...   RTSP diagnostics
    tapoview.py events --watch      what collection has stored

`README.md` is the manual; `CONTRIBUTING.md` says how it is built and what is next.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from tapo.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
