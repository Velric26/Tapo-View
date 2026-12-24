"""Tapo camera multiview - one tool for the cameras on this network.

Commands:
    run       (default) start the viewer - the grid page and its window
    setup     find cameras, check the camera account, add or update them
    probe     RTSP diagnostics for the configured cameras
    stop      stop the running viewer, and wait until everything is saved
    events    list the events collection has stored (the review queue)

Started without a console and without arguments - a double click - it opens the window."""

import argparse
import os
import sqlite3
import sys
import time
import traceback

from tapo import INSTALLED
from tapo.config import CONFIG_PATH, EVENTS_DB, load_config, use_config
from tapo.console import fatal, log, say
from tapo.launch import cmd_run, cmd_stop
from tapo.rtsp import redact, report_probe
from tapo.setup_flow import ask, cmd_setup
from tapo.store import Store


def cmd_probe(args) -> int:
    config = load_config()
    if args.hosts:
        hosts = args.hosts
        user = args.user or input("Camera account username: ").strip()
        password = args.password or input("Camera account password: ").strip()
    else:
        hosts = [camera["host"] for camera in config.get("cameras", [])]
        user = args.user or (config["cameras"][0].get("user") if config.get("cameras") else "")
        password = args.password or (config["cameras"][0].get("password") if config.get("cameras") else "")
    if not hosts:
        fatal("nothing to probe - pass --hosts 192.168.1.50,... or run setup first")

    say(f"RTSP DESCRIBE on {len(hosts)} host(s):")
    results = report_probe(list(hosts), user, password)
    ok = sum(1 for result in results if result["state"] == "ok")
    say(f"\n{ok}/{len(results)} stream(s) answered HTTP 200.")
    if ok < len(results):
        say("Checks: camera account created in the Tapo app (Device Settings > Advanced Settings >\n"
            "Camera Account), camera and PC on the same network, stream encoding set to H.264.")
    return 0 if ok else 1

def cmd_events(args) -> int:
    """List what collection has stored, newest first - the queue a review screen pages.

    `--watch` prints events as they are closed, which is what to run while walking
    past the cameras: it shows whether the pass was captured, and how much of it.
    """
    if not EVENTS_DB.exists():
        say(f"nothing collected yet ({EVENTS_DB} does not exist)")
        return 0
    store = Store(load_config())
    if args.watch:
        seen = {event["id"] for event in store.recent(200)}
        say(f"watching {EVENTS_DB} - close this window or Ctrl+C to stop")
        say(f"{'time':9} {'camera':8} {'lo':>4} {'hd':>4} {'MB':>6}  where")
        try:
            while True:
                time.sleep(2.0)
                try:
                    fresh = [event for event in reversed(store.recent(50)) if event["id"] not in seen]
                except sqlite3.Error as exc:        # a busy database must not end the watch
                    say(f"  (database busy: {exc})")
                    continue
                for event in fresh:
                    seen.add(event["id"])
                    say(f"{time.strftime('%H:%M:%S', time.localtime(event['started'])):9} "
                        f"{event['camera']:8} {event['frames']:>4} {event['hd_frames']:>4} "
                        f"{event['bytes'] / 1e6:>6.2f}  {event['directory']}")
        except KeyboardInterrupt:
            say("\nStopped.")
        return 0

    totals = store.totals()
    say(f"{totals['events']} event(s), {totals['frames']} frame(s), "
        f"{totals['bytes'] / 1e9:.2f} GB of a {store.max_bytes / 1e9:.0f} GB budget"
        + (f", pruned {store.pruned}" if store.pruned else ""))
    if totals["oldest"]:
        say(f"oldest: {time.strftime('%Y-%m-%d %H:%M', time.localtime(totals['oldest']))}")
    say("")
    say(f"{'id':28} {'camera':8} {'started':19} {'lo':>4} {'hd':>4} {'MB':>7} {'merge':>5} review")
    events = store.recent(limit=args.limit)
    for event in events:
        say(f"{event['id']:28} {event['camera']:8} "
            f"{time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(event['started'])):19} "
            f"{event['frames']:>4} {event['hd_frames']:>4} {event['bytes'] / 1e6:>7.2f} "
            f"{event['merged']:>5} {event['review']}")
    if events:
        say("")
        say(f"newest event is in {events[0]['directory']}")
        if args.open:
            os.startfile(events[0]["directory"])       # noqa: S606 - Windows, opened by the user
    return 0

def cmd_evaluate(args) -> int:
    """What the labels support: per-class precision and recall, and what the alerts cost."""
    import json

    from tapo.evaluate import load_model, report, summarise, verdicts
    from tapo.store import Store

    stored_model = getattr(args, "stored_model", None) or None
    if sum(bool(option) for option in (args.compare, args.model, stored_model)) > 1:
        fatal("evaluate: choose only one of --compare, --model, or --stored-model")
    if getattr(args, "rescore", False) and not (args.compare or args.model):
        fatal("evaluate: --rescore requires --model or --compare")
    wanted = str(args.camera) if args.camera is not None else None
    config = load_config()
    store = Store(config)
    try:
        models = []
        if args.compare:
            names = [name.strip() for name in args.compare.split(",") if name.strip()]
            if not names:
                fatal("evaluate: --compare must name at least one model")
            models = [load_model(name, provider=config.get("detect_provider", "auto"),
                                 device_id=config.get("detect_gpu_device", 0)) for name in names]
            for model in models:
                if not model.loaded:
                    fatal(f"{model.name}: {model.error}")
            say(f"comparing {', '.join(model.name for model in models)} on identical frames")
        elif args.model:
            models = [load_model(args.model, provider=config.get("detect_provider", "auto"),
                                 device_id=config.get("detect_gpu_device", 0))]
            if not models[0].loaded:
                fatal(f"{models[0].name}: {models[0].error}")
        else:
            # No model named: score what the detector actually wrote, which is what
            # the alerts saw. None is "the stored predictions" all the way down.
            models = [None]

        # Naming a model means running it: without this, --compare scored the same
        # stored predictions twice and reported two identical models. Each model
        # gets its own pass over the same frames - the second one must not inherit
        # the first one's numbers.
        rescore = bool(models and models[0])
        if stored_model:
            say(f"scoring the stored rows written by {stored_model}")
        cap = max(1, int(getattr(args, "frames_per_event", 40) or 40))
        if wanted is not None:
            say(f"scoring only {wanted}'s events")
        runs = []
        for model in models:
            # A rescore of a few hundred events takes minutes to hours, and its
            # output is written at the end: say which model is being scored, or a
            # long run and a stuck one look the same from outside.
            if rescore:
                assert model is not None, "rescoring requires a loaded model"
                say(f"scoring with {model.name}, at most {cap} frame(s) per event...")
            runs.append((model, verdicts(store, model=model if rescore else None,
                                         rescore=rescore, cap=cap,
                                         stored_model=stored_model, camera=wanted)))
        rows = runs[0][1]
        if not rows:
            say("nothing has been judged yet - open /review and label some events first"
                if not args.camera else f"nothing judged on camera {args.camera} yet")
            return 0
        if args.json:
            # one object per model, so a report can be diffed against the next one
            payload = {"runs": [{"model": model.name if model else "stored predictions",
                                 "numbers": summarise(store, model_rows, [model])}
                                for model, model_rows in runs]}
            say(json.dumps(payload, indent=1))
            return 0
        for model, model_rows in runs:
            say(report(store, model_rows, [model]))
            if len(runs) > 1:
                say("")
    finally:
        store.close()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="tapoview",
        description="Tapo camera multiview - one tool for the cameras on this network.")
    parser.add_argument("command", nargs="?", default="run",
                        choices=["run", "stop", "setup", "probe", "events", "evaluate"])
    parser.add_argument("--window", action="store_true",
                        help="run: open the linked app window; closing it stops the video service")
    parser.add_argument("--open", action="store_true",
                        help="run: open the viewer in a browser tab; events: open the newest event's folder")
    parser.add_argument("--hosts", help="setup/probe: comma separated camera IPs instead of scanning")
    parser.add_argument("--user", help="setup/probe: camera account username")
    parser.add_argument("--password", help="setup/probe: camera account password")
    parser.add_argument("--port", type=int, help="setup: port for the local viewer")
    parser.add_argument("--replace", action="store_true",
                        help="setup: remove configured cameras that this run does not find")
    parser.add_argument("--limit", type=int, default=20, help="events: how many events to list (default 20)")
    parser.add_argument("--watch", action="store_true", help="events: print events as they are stored")
    parser.add_argument("--compare", help="evaluate: models to compare on identical frames, e.g. yolox_nano.onnx,yolox_tiny.onnx")
    parser.add_argument("--frames-per-event", dest="frames_per_event", type=int, default=40,
                        help="evaluate: score at most this many frames per event when "
                             "rescoring - they are sampled evenly across the event, so a "
                             "small number is a fair sample and a far quicker answer")
    parser.add_argument("--stored-model", dest="stored_model",
                        help="evaluate: score only the rows this model wrote, e.g. "
                             "yolox_nano.onnx - after a switch the stored rows are a mix")
    parser.add_argument("--camera", help="evaluate: score only this camera's events, "
                        "so a threshold can be set from that camera's own evidence")
    parser.add_argument("--model", help="evaluate: one model instead of the stored predictions")
    parser.add_argument("--rescore", action="store_true",
                        help="evaluate: ignore stored predictions and run the model over the frames")
    parser.add_argument("--json", action="store_true", help="evaluate: print the numbers as JSON")
    parser.add_argument("--config", help=f"use another config file (default {CONFIG_PATH})")
    double_click = sys.stdout is None and len(sys.argv) == 1
    args = parser.parse_args(["run", "--window"] if double_click else None)

    if args.hosts:
        args.hosts = [item.strip() for item in args.hosts.split(",") if item.strip()]

    if args.config:
        use_config(args.config)          # the log follows the config file

    commands = {"run": cmd_run, "setup": cmd_setup, "probe": cmd_probe, "stop": cmd_stop,
                "events": cmd_events, "evaluate": cmd_evaluate}
    try:
        return commands[args.command](args)
    except Exception as exc:
        if sys.stdout is not None:
            raise
        # The app has no console, so without this the app would just not appear.
        log(redact("".join(traceback.format_exception(exc))))
        fatal(redact(f"The viewer stopped because of an error: {type(exc).__name__}: {exc}\n\n"
                     f"Details are in the log, tapoview.log, next to {CONFIG_PATH}"))
    finally:
        if INSTALLED and args.command == "setup":       # its console closes with it
            ask("Press Enter to close this window")
