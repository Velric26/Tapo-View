"""Secrets at rest: Windows DPAPI, tied to the signed-in Windows account.

There is no key to store or type. Windows decrypts for the account that encrypted,
so another account, another PC or a copied backup cannot. A program running as that
same account can: this protects the file, not a session somebody else controls.
"""

import base64
import ctypes
import sys

AVAILABLE = sys.platform == "win32"

_UI_FORBIDDEN = 0x1  # fail rather than prompt: the viewer has no console to answer from


class _Blob(ctypes.Structure):
    _fields_ = [("size", ctypes.c_uint32), ("data", ctypes.c_void_p)]


def _crypt(function: str, data: bytes) -> bytes:
    crypt32 = ctypes.WinDLL("crypt32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.LocalFree.argtypes = [ctypes.c_void_p]
    kernel32.LocalFree.restype = ctypes.c_void_p
    call = getattr(crypt32, function)
    call.argtypes = [ctypes.POINTER(_Blob), ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                     ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(_Blob)]
    call.restype = ctypes.c_int
    buffer = ctypes.create_string_buffer(data, len(data))
    source, result = _Blob(len(data), ctypes.addressof(buffer)), _Blob()
    if not call(ctypes.byref(source), None, None, None, None, _UI_FORBIDDEN, ctypes.byref(result)):
        raise OSError(f"{function} failed (Windows error {ctypes.get_last_error()})")
    try:
        return ctypes.string_at(result.data, result.size)
    finally:
        kernel32.LocalFree(result.data)


def protect(text: str) -> str:
    """Encrypt for this Windows account. Raises OSError; never returns the plaintext."""
    return base64.b64encode(_crypt("CryptProtectData", text.encode())).decode()


def unprotect(token: str) -> str:
    """Decrypt what `protect` returned. Raises OSError on another account, or if damaged."""
    try:
        return _crypt("CryptUnprotectData", base64.b64decode(token, validate=True)).decode()
    except ValueError as exc:
        raise OSError("the stored value is damaged") from exc
