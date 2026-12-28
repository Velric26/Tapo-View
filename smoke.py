"""Checks the whole app without cameras; safe to run at any time.

It never touches the real settings, recordings or events: everything runs in a
temporary folder and on a spare port.

    .venv\\Scripts\\python.exe smoke.py                  every check
    .venv\\Scripts\\python.exe smoke.py recording ptz    only one area, or checks with that word
    .venv\\Scripts\\python.exe smoke.py --live           also open one real camera
    .venv\\Scripts\\python.exe smoke.py --built          also start the built .exe
    .venv\\Scripts\\python.exe smoke.py --window         also freeze real windows; leave them alone for 4 minutes

The checks are in `tests/`, one file per area. Every function there called `check_...`
runs; one that takes an argument gets the temporary folder.
"""

import argparse
import importlib
import os
import pkgutil
import tempfile
from pathlib import Path

import tests
from tests.common import FAILED, PASSED, patch_globals


def main() -> int:
    parser = argparse.ArgumentParser(description="Checks the whole app without cameras")
    parser.add_argument("only", nargs="*", help="run only these areas, or checks with these words in their name")
    parser.add_argument("--live", action="store_true", help="also open one real camera")
    parser.add_argument("--built", action="store_true", help="also start the .exe that build.bat made")
    parser.add_argument("--window", action="store_true", help="also open windows and make their parts hang")
    args = parser.parse_args()
    on_request = {"check_live": args.live, "check_built": args.built}
    checks = {f"{area.name}.{name}": check
              for area in pkgutil.iter_modules(tests.__path__)
              for name, check in vars(importlib.import_module(f"tests.{area.name}")).items()
              if name.startswith("check_") and on_request.get(name, args.window or not name.startswith("check_real_"))}
    if args.only:
        checks = {name: check for name, check in checks.items() if any(word in name for word in args.only)}
    if not checks:
        parser.error("no check has such a name")
    with tempfile.TemporaryDirectory(prefix="tapo-smoke-", ignore_cleanup_errors=True) as folder:
        # Nothing a check does belongs in the real log: a made-up camera would read as a real event.
        # The recognition checks read the installed app's models, if there are any.
        patch_globals(LOG_PATH=Path(folder) / "smoke.log",
                      MODELS_DIR=Path(os.environ.get("LOCALAPPDATA", folder)) / "TapoView" / "models")
        for check in checks.values():
            check(*[Path(folder)] * check.__code__.co_argcount)

    print(f"\n{len(PASSED)} passed, {len(FAILED)} failed")
    for failure in FAILED:
        print(f"  FAILED: {failure}")
    return 1 if FAILED else 0


if __name__ == "__main__":
    raise SystemExit(main())
