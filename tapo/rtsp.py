"""RTSP and the local network: stream URLs, digest auth, DESCRIBE, discovery. Standard library only."""

import concurrent.futures
import hashlib
import re
import secrets
import socket
import subprocess
import sys
from urllib.parse import quote

from tapo import APP, VERSION
from tapo.console import say
from tapo.constants import RTSP_PORT


def _md5(value: str) -> str:
    return hashlib.md5(value.encode()).hexdigest()

def parse_challenge(header: str) -> dict:
    """Split a WWW-Authenticate header into {'scheme': 'digest', 'realm': ...}."""
    scheme, _, rest = header.partition(" ")
    fields = {"scheme": scheme.strip().lower()}
    # group 2 is the whole value, quoted or not; group 3 holds only a quoted one,
    # so reading it made "realm=IPC" empty and the digest came back 401.
    for name, value, _ in re.findall(r'(\w+)\s*=\s*("([^"]*)"|[^,]+)', rest):
        fields[name.lower()] = value.strip('"')
    return fields

def authorization_header(method: str, uri: str, user: str, password: str, challenge: dict) -> str:
    """RFC 2617 (and RFC 7616-friendly) Authorization value for Digest/Basic."""
    if challenge.get("scheme") == "basic":
        import base64

        token = base64.b64encode(f"{user}:{password}".encode()).decode()
        return f"Basic {token}"

    realm = challenge.get("realm", "")
    nonce = challenge.get("nonce", "")
    ha1 = _md5(f"{user}:{realm}:{password}")
    ha2 = _md5(f"{method}:{uri}")
    fields = [f'username="{user}"', f'realm="{realm}"', f'nonce="{nonce}"', f'uri="{uri}"']
    qop = (challenge.get("qop") or "").split(",")[0].strip()
    if qop:
        nc = "00000001"
        cnonce = secrets.token_hex(8)
        response = _md5(f"{ha1}:{nonce}:{nc}:{cnonce}:{qop}:{ha2}")
        fields += [f"qop={qop}", f"nc={nc}", f'cnonce="{cnonce}"']
    else:
        response = _md5(f"{ha1}:{nonce}:{ha2}")
    fields.append(f'response="{response}"')
    return "Digest " + ", ".join(fields)

def _read_rtsp_response(sock: socket.socket) -> tuple[str, dict, bytes]:
    buffer = b""
    while b"\r\n\r\n" not in buffer:
        chunk = sock.recv(4096)
        if not chunk or len(buffer) > 65536:
            break
        buffer += chunk
    head, _, body = buffer.partition(b"\r\n\r\n")
    lines = head.decode("utf-8", "replace").split("\r\n")
    headers = {}
    for line in lines[1:]:
        name, _, value = line.partition(":")
        headers[name.strip().lower()] = value.strip()
    return (lines[0].strip() if lines else ""), headers, body

def rtsp_describe(host: str, path: str, user: str, password: str, *, port: int = RTSP_PORT,
                  timeout: float = 5.0) -> dict:
    """DESCRIBE one stream and report what the camera answered.

    Returns {'state': ..., 'detail': ...} where state is one of
    ok | denied | missing | not-rtsp | unreachable. `denied` still proves an
    RTSP server is present, so discovery never depends on the credentials.
    """
    uri = f"rtsp://{host}:{port}{path}"
    authorization = None
    last = {"state": "unreachable", "detail": "no response"}
    for attempt in (0, 1):
        try:
            with socket.create_connection((host, port), timeout=timeout) as sock:
                sock.settimeout(timeout)
                request = [f"DESCRIBE {uri} RTSP/1.0", "CSeq: 1", "Accept: application/sdp",
                           f"User-Agent: {APP}/{VERSION}"]
                if authorization:
                    request.append(f"Authorization: {authorization}")
                sock.sendall(("\r\n".join(request) + "\r\n\r\n").encode())
                status, headers, body = _read_rtsp_response(sock)
        except TimeoutError:
            return {"state": "unreachable", "detail": "timed out"}
        except OSError as exc:
            return {"state": "unreachable", "detail": str(exc)}

        code = status.split(" ")[1] if len(status.split(" ")) > 1 else "?"
        server = headers.get("server", "")
        challenge = parse_challenge(headers["www-authenticate"]) if "www-authenticate" in headers else None
        if not status.upper().startswith("RTSP/"):
            return {"state": "not-rtsp", "detail": status[:60] or "not an RTSP server"}
        last = {"state": "denied", "detail": f"HTTP {code}", "server": server}
        if code == "401" and attempt == 0 and challenge:
            authorization = authorization_header("DESCRIBE", uri, user, password, challenge)
            continue
        if code == "200":
            session = re.search(rb"a=control:(\S+)", body)
            return {"state": "ok", "detail": f"HTTP 200 {server}".strip(),
                    "sdp": body.decode("utf-8", "replace"), "control": session.group(1).decode()
                    if session else f"rtsp://{host}:{port}{path}"}
        if code in {"404", "400"}:
            return {"state": "missing", "detail": f"HTTP {code} for {path}", "server": server}
        if code == "401":
            return {"state": "denied", "detail": "wrong camera account username/password", "server": server}
        return {"state": "unreachable", "detail": f"HTTP {code}", "server": server}
    return last

def local_ipv4() -> str:
    """Primary LAN address of this PC (no packets are sent)."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.connect(("8.8.8.8", 53))
        return sock.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        sock.close()

def scan_subnet(prefix: str, ports=(RTSP_PORT, 2020), timeout: float = 0.4) -> dict:
    """TCP-connect scan of a /24; returns {host: sorted(open ports)}."""
    def probe(item):
        host, port = item
        sock = socket.socket()
        sock.settimeout(timeout)
        try:
            sock.connect((host, port))
            return host, port
        except OSError:
            return None
        finally:
            sock.close()

    targets = [(f"{prefix}.{n}", port) for n in range(1, 255) for port in ports]
    found: dict[str, list[int]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=256) as pool:
        for result in pool.map(probe, targets):
            if result:
                found.setdefault(result[0], []).append(result[1])
    return {host: sorted(ports) for host, ports in sorted(found.items())}

def discover(hosts: list[str] | None = None, quiet: bool = False) -> list[str]:
    """Hosts listening on RTSP (or ONVIF) on the local network."""
    if hosts:
        return hosts
    address = local_ipv4()
    if address == "127.0.0.1":
        return []
    prefix = address.rsplit(".", 1)[0]
    if not quiet:
        say(f"Scanning {prefix}.0/24 for cameras (port {RTSP_PORT}) ...")
    found = scan_subnet(prefix)
    rtsp = [host for host, ports in found.items() if RTSP_PORT in ports]
    if not quiet and not rtsp:
        onvif = [host for host, ports in found.items() if 2020 in ports]
        if onvif:
            say(f"Port 2020 (ONVIF) answered on {', '.join(onvif)} but no RTSP on {RTSP_PORT}.")
    return rtsp

def arp_table() -> dict:
    """ip -> mac from the OS ARP cache, which the scan just refreshed."""
    table: dict[str, str] = {}
    if sys.platform != "win32":
        return table
    try:
        output = subprocess.run(["arp", "-a"], capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        return table
    for line in output.splitlines():
        fields = line.split()
        if len(fields) >= 2 and re.match(r"^\d+\.\d+\.\d+\.\d+$", fields[0]):
            mac = fields[1].replace("-", ":").lower()
            if re.fullmatch(r"([0-9a-f]{2}:){5}[0-9a-f]{2}", mac):
                table[fields[0]] = mac
    return table

def report_probe(hosts: list[str], user: str, password: str, hi_path: str = "/stream1") -> list[dict]:
    results = []
    for host in hosts:
        result = rtsp_describe(host, hi_path, user, password)
        results.append({"host": host, **result})
        icon = {"ok": "OK  ", "denied": "AUTH", "missing": "PATH", "not-rtsp": "????", "unreachable": "FAIL"}[result["state"]]
        say(f"  [{icon}] {host:16} {result['detail']}")
    return results

def stream_url(camera: dict, lane: str) -> str:
    """Build the RTSP URL for one lane of one camera."""
    path = camera.get(f"{lane}_path") or ("/stream1" if lane == "hi" else "/stream2")
    port = int(camera.get("rtsp_port", RTSP_PORT))
    user = quote(str(camera.get("user", "")), safe="")
    password = quote(str(camera.get("password", "")), safe="")
    return f"rtsp://{user}:{password}@{camera['host']}:{port}{path}"

def redact(message) -> str:
    """A message with any URL credentials removed.

    PyAV appends the input URL to its errors and this tool's URLs carry the camera
    account password, so an exception string is a credential until it has been
    through here. Every place that stores or logs one uses this.
    """
    return re.sub(r"(rtsps?://)[^@\s/]+@", r"\1", str(message))

def public_url(camera: dict, lane: str) -> str:
    """Same URL with the password hidden, for logs and /status."""
    path = camera.get(f"{lane}_path") or ("/stream1" if lane == "hi" else "/stream2")
    return f"rtsp://{camera['host']}:{int(camera.get('rtsp_port', RTSP_PORT))}{path}"
