"""Setup: find the cameras, check the camera account, and add or update them."""

import argparse
import sys

from tapo import INSTALLED
from tapo.config import CONFIG_PATH, back_up_config, load_config, save_config
from tapo.console import fatal, say
from tapo.launch import cmd_run, start_program, viewer_url
from tapo.onvif import device_identity
from tapo.rtsp import arp_table, discover, local_ipv4, report_probe, rtsp_describe


def ask(prompt: str, default: str = "") -> str:
    if sys.stdout is None:
        fatal("setup needs a console window")
    suffix = f" [{default}]" if default else ""
    try:
        answer = input(f"{prompt}{suffix}: ").strip()
    except EOFError:  # piped/scripted setup: keep the default instead of crashing
        say(f"{prompt}{suffix}: {default}")
        return default
    return answer or default

def read_password() -> str:
    import getpass

    if sys.stdout is None:
        fatal("setup needs a console window")
    while True:
        try:
            password = getpass.getpass("Camera account password (from the Tapo app): ")
        except EOFError:
            fatal("no password available - pass --password for a scripted setup")
        if password:
            return password
        say("Password cannot be empty.")

def accepted_account(result: dict, entered: tuple[str, str], existing: list[dict]) -> tuple[str, str] | None:
    """The account this camera takes: the one just entered, else one already saved.

    Cameras can have different accounts, and setup asks for only one.
    """
    if result["state"] != "denied":
        return entered
    saved = {(str(camera.get("user", "")), str(camera["password"])) for camera in existing
             if camera.get("password")}
    for user, password in sorted(saved - {entered}):
        if rtsp_describe(result["host"], "/stream1", user, password)["state"] == "ok":
            say(f"  [OK  ] {result['host']:16} accepts an account that is already saved")
            return user, password
    return None


def merge_cameras(config: dict, found: list[dict], *, replace: bool = False) -> None:
    """Put setup's results into the config, leaving every other camera alone."""
    existing = config.get("cameras", [])
    updated = {str(camera["id"]): camera for camera in found}
    hosts = {camera["host"] for camera in found}
    cameras = []
    for camera in existing:
        camera_id = str(camera["id"])
        if camera_id in updated:
            cameras.append(updated.pop(camera_id))
        elif replace:
            say(f"  {camera.get('host')}: {camera.get('name')} removed (--replace)")
        elif camera.get("host") in hosts:
            say(f"  {camera.get('host')}: {camera.get('name')} removed - another camera has its address now")
        else:
            cameras.append(camera)
            say(f"  {camera.get('host')}: {camera.get('name')} did not answer - kept as it was")
    cameras.extend(updated.values())
    config["cameras"] = cameras


def cmd_setup(args) -> int:
    if sys.stdout is None:
        fatal("setup needs a console window")

    say("Tapo camera multiview - find and add cameras")
    say("=" * 44)
    say("Before this works, each camera needs a Camera Account (RTSP credentials):")
    say("  Tapo app > camera > Device Settings > Advanced Settings > Camera Account")
    say("  Create a username + password there (it is NOT your Tapo cloud login).")
    say("")

    config = load_config(create=True)
    hosts = discover(args.hosts)

    if not hosts:
        say("No camera is answering on port 554.")
        say("  - create the Camera Account in the Tapo app (see above), then re-run setup")
        say("  - make sure the cameras and this PC are on the same network")
        say(f"  - this PC is on {local_ipv4()}; cameras in a guest/IoT Wi-Fi are often isolated")
        manual = ask("Camera IP addresses (comma separated) or Enter to stop", "")
        hosts = [item.strip() for item in manual.split(",") if item.strip()]
        if not hosts:
            return 1

    say(f"Cameras answering RTSP: {', '.join(hosts)}")
    user = args.user if args.user is not None else ask(
        "Camera account username",
        config["cameras"][0].get("user", "") if config.get("cameras") else "")
    password = config["cameras"][0].get("password", "") if config.get("cameras") else ""
    if args.password:
        password = args.password
    elif not password or ask("Reuse the stored password? (y/n)", "y") == "n":
        password = read_password()

    say("")
    say("Checking the credentials against each camera ...")
    results = report_probe(hosts, user, password)
    working = [result for result in results if result["state"] != "unreachable"]
    if not working:
        fatal("no RTSP server answered - check the camera account and the network")

    say("")
    macs = arp_table()
    existing = config.get("cameras", [])
    reserved_ids = {str(camera["id"]) for camera in existing if camera.get("id")}
    used_previous: set[int] = set()
    next_id = 1
    cameras = []
    for result in working:
        host = result["host"]
        # Ask the camera what it is: the model and serial are what identify it
        # later, when DHCP has moved its address (and they label its tile).
        account = accepted_account(result, (user, password), existing)
        identity = device_identity({"id": f"probe-{host}", "host": host,
                                    "user": (account or (user, password))[0],
                                    "password": (account or (user, password))[1]})
        serial, mac = identity.get("serial"), macs.get(host)
        available = [(index, camera) for index, camera in enumerate(existing)
                     if index not in used_previous]
        match = next(((index, camera) for index, camera in available
                      if serial and camera.get("serial") == serial), None)
        if match is None:
            match = next(((index, camera) for index, camera in available
                          if mac and camera.get("mac") == mac
                          and not (serial and camera.get("serial")
                                   and camera["serial"] != serial)), None)
        if match is None:
            match = next(((index, camera) for index, camera in available
                          if camera.get("host") == host
                          and not (serial and camera.get("serial")
                                   and camera["serial"] != serial)
                          and not (mac and camera.get("mac") and camera["mac"] != mac)), None)
        previous = {}
        if match is not None:
            previous_index, previous = match
            used_previous.add(previous_index)
        camera_id = previous.get("id")
        if not camera_id:
            while f"cam{next_id}" in reserved_ids:
                next_id += 1
            camera_id = f"cam{next_id}"
            reserved_ids.add(camera_id)
            next_id += 1
        if account is None:
            # Nothing worked. An account that was refused never replaces a saved one.
            account = ((str(previous.get("user", "")), str(previous["password"]))
                       if previous.get("password") else (user, password))
        # Start from what this camera already had, so a second run does not silently
        # reset the settings the tile controls own: the alert toggles, the per-class
        # scores, the bell and the motion floor are not ours to rebuild.
        entry = dict(previous)
        entry.update({
            "id": camera_id,
            "host": host,
            "mac": macs.get(host, previous.get("mac", "")),  # survives a DHCP move
            "user": account[0],
            "password": account[1],
            "hi_path": previous.get("hi_path", "/stream1"),
            "lo_path": previous.get("lo_path", "/stream2"),
        })
        for key in ("model", "serial", "firmware"):
            value = identity.get(key) or previous.get(key)
            if value:
                entry[key] = value
        entry["name"] = previous.get("name") or identity.get("model") or host
        cameras.append(entry)
        say(f"  {host}: {entry.get('name')}" + (f" (serial {entry['serial']})" if entry.get("serial") else ""))

    backup = back_up_config()
    merge_cameras(config, cameras, replace=args.replace)
    if args.port:
        config["port"] = args.port
    save_config(config)
    if backup is not None:
        say(f"The settings from before this run are in {backup}")

    say("")
    say(f"{len(config['cameras'])} camera(s) configured in {CONFIG_PATH}")
    say(f"Open Tapo Cameras to view them ({viewer_url(config)}).")
    interactive = sys.stdin is not None and sys.stdin.isatty()
    if ask("Start the viewer now? (y/n)", "y" if interactive else "n").lower().startswith("y"):
        if INSTALLED:
            start_program("Tapo Cameras.exe")
            return 0
        return cmd_run(argparse.Namespace(open=False, window=True))
    return 0
