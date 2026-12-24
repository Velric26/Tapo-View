"""ONVIF: the SOAP client, what each camera says it is, and re-finding cameras after a DHCP move."""

import base64
import hashlib
import http.client
import os
import re
import socket
import threading
import time
from urllib.parse import urlsplit
from xml.etree import ElementTree

from tapo.console import log
from tapo.constants import ONVIF_PORT, RTSP_PORT
from tapo.rtsp import arp_table, discover, rtsp_describe

WSSE_NS = "http://docs.oasis-open.org/wss/2004/01/oasis-200401-wss-wssecurity-secext-1.0.xsd"

PASSWORD_DIGEST = ("http://docs.oasis-open.org/wss/2004/01/oasis-200401-wss-username-token-profile-1.0"
                   "#PasswordDigest")

NONCE_B64 = "http://docs.oasis-open.org/wss/2004/01/oasis-200401-wss-soap-message-security-1.0#Base64Binary"

_ONVIF_CACHE: dict[str, dict] = {}
_ONVIF_CACHE_LOCK = threading.Lock()
ONVIF_RESPONSE_LIMIT = 1024 * 1024
_ONVIF_READ_SIZE = 64 * 1024

def onvif_cache(camera: dict) -> dict:
    """Shared endpoint/profile metadata for this camera's current address and account."""
    identity = (str(camera["host"]), int(camera.get("onvif_port", ONVIF_PORT)),
                str(camera.get("user", "")),
                hashlib.sha256(str(camera.get("password", "")).encode()).digest())
    key = str(camera["id"])
    with _ONVIF_CACHE_LOCK:
        cache = _ONVIF_CACHE.get(key)
        if cache is None or ("_identity" in cache and cache["_identity"] != identity):
            cache = {"_identity": identity}
            _ONVIF_CACHE[key] = cache
        elif "_identity" not in cache:
            # Adopt explicitly seeded metadata on its first account-scoped access.
            cache["_identity"] = identity
        return cache

def capability_services(reply: str) -> dict[str, str] | None:
    """Advertised endpoints; None means failed/malformed capability discovery."""
    status, separator, payload = reply.partition("\r\n")
    if status != "HTTP/1.1 200" or not separator:
        return None
    try:
        root = ElementTree.fromstring(payload)
    except ElementTree.ParseError:
        return None
    if root.tag not in ("{http://www.w3.org/2003/05/soap-envelope}Envelope",
                        "{http://schemas.xmlsoap.org/soap/envelope/}Envelope"):
        return None
    body = next((child for child in root if child.tag.rsplit("}", 1)[-1] == "Body"), None)
    if body is None or len(body) != 1:
        return None
    response = next((child for child in body
                     if child.tag.rsplit("}", 1)[-1] == "GetCapabilitiesResponse"), None)
    if response is None:
        return None
    capabilities = next((child for child in response
                         if child.tag.rsplit("}", 1)[-1] == "Capabilities"), None)
    if capabilities is None:
        return None
    services = {}
    for block in capabilities:
        service = block.tag.rsplit("}", 1)[-1]
        if service == "Extension":
            continue
        address = next((child.text for child in block
                        if child.tag.rsplit("}", 1)[-1] == "XAddr"), None)
        if not address or any(character.isspace() for character in address.strip()):
            return None
        try:
            endpoint = urlsplit(address.strip())
        except ValueError:
            return None
        if endpoint.scheme not in ("", "http", "https") or not endpoint.path.startswith("/"):
            return None
        if endpoint.scheme and not endpoint.netloc:
            return None
        if endpoint.fragment:
            return None
        services[service] = endpoint.path + ("?" + endpoint.query if endpoint.query else "")
    return services

def onvif_call(camera: dict, service: str, action: str, body: str, timeout: float = 6.0) -> str:
    """One ONVIF SOAP call with WS-Security digest auth; '' when it fails.

    `service` is the ONVIF service name (PTZ, Media); successful capability
    discovery is cached for the camera's current address and account.
    """
    host = str(camera["host"])
    port = int(camera.get("onvif_port", ONVIF_PORT))
    cache = onvif_cache(camera)
    path = cache.get(service)
    if path is None:
        caps = _onvif_raw(host, port, "/onvif/device_service",
                          "http://www.onvif.org/ver10/device/wsdl/GetCapabilities",
                          "<GetCapabilities xmlns='http://www.onvif.org/ver10/device/wsdl'>"
                          "<Category>All</Category></GetCapabilities>", camera, timeout)
        services = capability_services(caps)
        if services is None:
            return ""
        path = services.get(service, "")
        cache[service] = path
    if not path:
        return ""
    return _onvif_raw(host, port, path, action, body, camera, timeout)

def _onvif_raw(host: str, port: int, path: str, action: str, body: str, camera: dict,
               timeout: float, quiet: bool = False) -> str:
    nonce = os.urandom(16)
    created = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    password = str(camera.get("password", ""))
    digest = base64.b64encode(hashlib.sha1(nonce + created.encode() + password.encode()).digest()).decode()
    envelope = (
        '<?xml version="1.0" encoding="UTF-8"?><s:Envelope xmlns:s="http://www.w3.org/2003/05/soap-envelope">'
        f'<s:Header><wsse:Security xmlns:wsse="{WSSE_NS}" s:mustUnderstand="1"><wsse:UsernameToken>'
        f"<wsse:Username>{camera.get('user', '')}</wsse:Username>"
        f'<wsse:Password Type="{PASSWORD_DIGEST}">{digest}</wsse:Password>'
        f'<wsse:Nonce EncodingType="{NONCE_B64}">{base64.b64encode(nonce).decode()}</wsse:Nonce>'
        f"<wsse:Created>{created}</wsse:Created></wsse:UsernameToken></wsse:Security></s:Header>"
        f"<s:Body>{body}</s:Body></s:Envelope>").encode()
    deadline = time.monotonic() + timeout
    connection = http.client.HTTPConnection(host, port, timeout=max(timeout, 0.001))
    timer = None
    transport = None
    response = None
    expired = threading.Event()

    def expire() -> None:
        expired.set()
        # close() alone does not reliably interrupt another thread's buffered read.
        if transport is not None:
            try:
                transport.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

    def remaining() -> float:
        left = deadline - time.monotonic()
        if expired.is_set() or left <= 0:
            raise TimeoutError("ONVIF total deadline exceeded")
        return left

    try:
        remaining()
        connection.connect()
        transport = connection.sock
        transport.settimeout(remaining())
        timer = threading.Timer(remaining(), expire)
        timer.daemon = True
        timer.start()
        connection.request("POST", path or "/onvif/device_service", body=envelope,
                           headers={"Content-Type": f'application/soap+xml; charset=utf-8; action="{action}"'})
        transport.settimeout(remaining())
        response = connection.getresponse()
        remaining()
        if response.length is not None and response.length > ONVIF_RESPONSE_LIMIT:
            raise http.client.HTTPException("ONVIF response size limit exceeded")
        payload = bytearray()
        while not response.isclosed():
            transport.settimeout(remaining())
            chunk = response.read1(min(_ONVIF_READ_SIZE, ONVIF_RESPONSE_LIMIT + 1 - len(payload)))
            remaining()
            if not chunk:
                if response.length not in (None, 0):
                    raise http.client.HTTPException("ONVIF response ended before Content-Length")
                break
            payload.extend(chunk)
            if len(payload) > ONVIF_RESPONSE_LIMIT:
                raise http.client.HTTPException("ONVIF response size limit exceeded")
        remaining()
        if response.length not in (None, 0):
            raise http.client.HTTPException("ONVIF response ended before Content-Length")
        return f"HTTP/1.1 {response.status}\r\n{payload.decode('utf-8', 'replace')}"
    except (OSError, http.client.HTTPException) as exc:
        if not quiet:              # never log response content or account credentials
            if expired.is_set() or time.monotonic() >= deadline:
                reason = "total deadline exceeded"
            elif isinstance(exc, http.client.HTTPException) and str(exc) == "ONVIF response size limit exceeded":
                reason = f"response exceeds {ONVIF_RESPONSE_LIMIT} bytes"
            else:
                reason = type(exc).__name__
            log(f"onvif {host} {action.rsplit('/', 1)[-1]} failed: {reason}")
        return ""
    finally:
        if timer is not None:
            timer.cancel()
        if response is not None:
            response.close()
        connection.close()

def device_identity(camera: dict) -> dict:
    """Model, serial and firmware from the camera itself - identity that outlives the IP.

    The address is only a DHCP lease and the MAC needs an ARP lookup, but the
    serial belongs to the device: it is what lets a camera that took a new
    address keep its name, its tile and its history.
    """
    reply = onvif_call(camera, "Device", "http://www.onvif.org/ver10/device/wsdl/GetDeviceInformation",
                       "<GetDeviceInformation xmlns='http://www.onvif.org/ver10/device/wsdl'/>")
    if not reply.startswith("HTTP/1.1 200\r\n"):
        return {}
    identity = {}
    for element, key in (("Manufacturer", "manufacturer"), ("Model", "model"),
                         ("SerialNumber", "serial"), ("FirmwareVersion", "firmware")):
        found = re.search(rf"<[^>]*{element}>([^<]*)<", reply)
        if found and found.group(1).strip():
            identity[key] = found.group(1).strip()
    return identity

def identify(config: dict, host: str, cache: dict) -> dict:
    """Identity of whatever camera answers at `host`, trying the stored credentials.

    Accounts are stored per camera, so every distinct pair is tried until one is
    accepted - these three share one, but nothing enforces that.
    """
    if host not in cache:
        cache[host] = {}
        for camera in config.get("cameras", []):
            probe = {"id": f"probe-{host}", "host": host,
                     "onvif_port": camera.get("onvif_port", ONVIF_PORT),
                     "user": camera.get("user", ""), "password": camera.get("password", "")}
            identity = device_identity(probe)
            if identity.get("model") or identity.get("serial"):
                cache[host] = identity
                break
    return cache[host]

def rescan(config: dict) -> dict:
    """Re-find configured cameras whose DHCP address changed.

    A camera is matched by serial number first: that is the device itself, while
    an address is only a lease and a MAC needs the ARP cache to be warm. MAC
    comes second, and a camera that was never seen may claim one unclaimed host
    that accepts its credentials; hosts another camera already uses are never
    taken. Whatever a camera answers about itself is stored on its entry, so a
    name survives everything except replacing the camera.
    """
    found = sorted(discover(quiet=True))
    macs = arp_table()
    cameras = config.get("cameras", [])
    claimed = {str(camera.get("mac", "")) for camera in cameras if camera.get("mac")}
    spare = [ip for ip in found if macs.get(ip, "") not in claimed]
    used: set[str] = set()
    identities: dict[str, dict] = {}
    report = {"found": found, "present": [], "moved": [], "learned": [], "missing": []}
    for camera in cameras:
        host = str(camera.get("host", ""))
        wanted_mac = str(camera.get("mac", ""))
        wanted_serial = str(camera.get("serial", ""))
        address = ""
        if wanted_serial:
            address = next((ip for ip in found if ip not in used
                            and identify(config, ip, identities).get("serial") == wanted_serial), "")
        if not address and host in found and host not in used and (not wanted_mac or macs.get(host) == wanted_mac):
            address = host
        if not address and wanted_mac:
            address = next((ip for ip in found if ip not in used and macs.get(ip) == wanted_mac), "")
        if not address and not wanted_mac and not wanted_serial:
            for candidate in [ip for ip in spare if ip not in used]:
                probe = rtsp_describe(candidate, camera.get("hi_path", "/stream1"),
                                      str(camera.get("user", "")), str(camera.get("password", "")),
                                      port=int(camera.get("rtsp_port", RTSP_PORT)), timeout=4.0)
                if probe["state"] == "ok":
                    address = candidate
                    break
        if not address:
            report["missing"].append({"id": camera["id"], "host": host})
            continue
        used.add(address)
        if address != host:
            report["moved"].append({"id": camera["id"], "from": host, "to": address})
            camera["host"] = address
        learned = False
        mac = macs.get(address, "")
        if mac and camera.get("mac") != mac:
            camera["mac"] = mac
            learned = True
        identity = identify(config, address, identities)
        for key in ("model", "serial", "firmware"):
            if identity.get(key) and camera.get(key) != identity[key]:
                camera[key] = identity[key]
                learned = True
        if learned:
            report["learned"].append(camera["id"])
        report["present"].append(camera["id"])
    return report
