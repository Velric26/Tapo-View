"""PyInstaller recipe: one folder with the app (no console) and its command line (console)."""

import sys
from importlib.metadata import distribution
from pathlib import Path

from PyInstaller.utils.win32.versioninfo import (
    FixedFileInfo,
    StringFileInfo,
    StringStruct,
    StringTable,
    VarFileInfo,
    VarStruct,
    VSVersionInfo,
)

ROOT = Path(SPECPATH).parent
sys.path.insert(0, str(ROOT))
from tapo import VERSION  # noqa: E402

numbers = tuple(map(int, VERSION.split("."))) + (0,)
version = VSVersionInfo(FixedFileInfo(numbers, numbers), [
    StringFileInfo([StringTable("040904B0", [       # Windows shows FileDescription as the app's name
        StringStruct("FileDescription", "Tapo Cameras"), StringStruct("ProductName", "Tapo Cameras"),
        StringStruct("LegalCopyright", "Copyright 2026 Velric26. GPL-3.0"),
        StringStruct("FileVersion", VERSION), StringStruct("ProductVersion", VERSION)])]),
    VarFileInfo([VarStruct("Translation", [0x0409, 1200])])])

# Whoever gets the program must also get the licences of what is in it.
licences = {(str(ROOT / name), "licenses") for name in ("LICENSE", "THIRD-PARTY-NOTICES.md", "installer/LGPL-3.0.txt")}
licences.add((str(Path(sys.base_prefix) / "LICENSE.txt"), "licenses/Python"))
for name in ("av", "bottle", "cffi", "clr_loader", "numpy", "onnxruntime-directml", "opencv-python", "pycparser",
             "pyinstaller", "pythonnet", "pywebview", "typing_extensions", "tzdata"):
    texts = [file for file in distribution(name).files or [] if file.suffix in ("", ".txt")
             and file.name.upper().startswith(("LICENSE", "COPYING", "THIRDPARTY"))]
    if not texts:
        raise SystemExit(f"{name} came without its licence")
    licences.update((str(file.locate()), Path("licenses", name, *file.parent.parts[2:]).as_posix()) for file in texts)

web = ROOT / "tapo" / "web"
analysis = Analysis(
    [str(ROOT / "tapoview.py")],
    pathex=[str(ROOT)],
    datas=[(str(ROOT / "tapoview-lens.ico"), "."), *sorted(licences),
           *((str(path), "tapo/web") for path in web.iterdir() if path.is_file() and path.suffix != ".py")],
    excludes=["tkinter", "sympy", "mpmath", "setuptools", "pip"])
pyz = PYZ(analysis.pure)


def program(name, console):
    return EXE(pyz, analysis.scripts, exclude_binaries=True, name=name, console=console,
               icon=str(ROOT / "tapoview-lens.ico"), version=version, upx=False)


COLLECT(program("Tapo Cameras", console=False), program("tapoview", console=True),
        analysis.binaries, analysis.datas, upx=False, name="Tapo Cameras")
