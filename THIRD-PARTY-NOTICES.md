# Third-party notices

Tapo View is under the [GPL-3.0](LICENSE). The installer also contains the work of others, under
their own licences. Their full texts are installed with the app, in the folder
`_internal\licenses`.

| Part | Licence | Source |
| --- | --- | --- |
| [Python](https://www.python.org) 3.13, with OpenSSL, SQLite and libffi | PSF-2.0, Apache-2.0, public domain, MIT | [python.org](https://www.python.org/downloads/source/) |
| [PyAV](https://github.com/PyAV-Org/PyAV) | BSD-3-Clause | [PyAV](https://github.com/PyAV-Org/PyAV/releases) |
| [FFmpeg](https://ffmpeg.org), inside PyAV | LGPL-3.0-or-later | [ffmpeg.org](https://ffmpeg.org/releases/) |
| [x264](https://www.videolan.org/developers/x264.html), inside PyAV | GPL-2.0-or-later | [videolan.org](https://code.videolan.org/videolan/x264) |
| [x265](https://www.x265.org), inside PyAV | GPL-2.0-or-later | [bitbucket.org](https://bitbucket.org/multicoreware/x265_git) |
| LAME (LGPL), libiconv (LGPL), Opus, libvpx, WebP, dav1d, SVT-AV1, oneVPL, OpenCORE AMR, zlib and the GCC runtime, inside PyAV | as named, else BSD, MIT, Apache-2.0, Zlib or GPL with the GCC exception | [pyav-ffmpeg](https://github.com/PyAV-Org/pyav-ffmpeg) |
| [OpenCV](https://opencv.org), with its own FFmpeg (LGPL-2.1-or-later) | Apache-2.0 | [opencv-python](https://github.com/opencv/opencv-python) |
| [ONNX Runtime](https://onnxruntime.ai) | MIT | [onnxruntime](https://github.com/microsoft/onnxruntime) |
| DirectML, inside ONNX Runtime | Microsoft's terms for DirectML; not open source | [DirectML](https://www.nuget.org/packages/Microsoft.AI.DirectML) |
| [NumPy](https://numpy.org), with OpenBLAS | BSD-3-Clause | [numpy](https://github.com/numpy/numpy) |
| [pywebview](https://pywebview.flowrl.com), with Microsoft's WebView2 libraries | BSD-3-Clause | [pywebview](https://github.com/r0x0r/pywebview) |
| Python.NET, clr_loader, cffi, pycparser, Bottle, proxy_tools, typing_extensions | MIT, BSD-3-Clause, PSF-2.0 | [pypi.org](https://pypi.org) |
| tzdata | Apache-2.0; the data is in the public domain | [tzdata](https://github.com/python/tzdata) |
| [PyInstaller](https://pyinstaller.org), its start program | GPL-2.0-or-later with an exception for programs made with it | [pyinstaller](https://github.com/pyinstaller/pyinstaller) |
| [Inno Setup](https://jrsoftware.org/isinfo.php), the installer itself | Inno Setup License | [issrc](https://github.com/jrsoftware/issrc) |

The exact versions are in [requirements.txt](requirements.txt). The recipes in pyav-ffmpeg name the
exact source of FFmpeg, x264, x265 and the other video libraries. Nothing was changed in any of them.

Recognition uses models of [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX) (Apache-2.0). They
are not part of the installer; you download them yourself.
