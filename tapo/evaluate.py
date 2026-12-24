"""What the labels support: per-class precision and recall, the alert economy, and
which model earns them.

Every figure here comes from evidence that was actually collected - events someone
judged, the predictions the detector wrote while they happened, and the alerts this
PC really rang. Nothing is inferred from unlabelled frames, no rate is reported
without its sample count and interval, and a class with no examples is called
unvalidated rather than scored as if it were fine.

Two things this deliberately does not do. It does not tune and evaluate on the same
day: a threshold fitted from tonight's labels cannot be scored on tonight's labels,
which is why the report says which events it used. Separate them by day. And it does not count a ring as false when nobody judged the
window it happened in - that is unjudged evidence, and pretending otherwise would
turn missing labels into a flattering precision number.
"""

import json
import math
import time
from pathlib import Path

WORDS = ("person", "dog", "cat")
SWEEP = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
RING_WINDOW = 6.0            # seconds a ring may sit outside an event and still belong to it
ALERT_CLASSES = {"person": {"person"}, "pet": {"dog", "cat"},
                 "dog": {"dog"}, "cat": {"cat"}}


def wilson(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """The interval a rate is worth, from a sample this small.

    Ten out of ten is not a hundred percent: with no failures observed the honest
    upper bound is still below one, and this is the cheapest way to say so.
    """
    if total <= 0:
        return 0.0, 1.0
    phat = successes / total
    denominator = 1 + z * z / total
    centre = (phat + z * z / (2 * total)) / denominator
    spread = z * math.sqrt(phat * (1 - phat) / total + z * z / (4 * total * total)) / denominator
    return max(0.0, centre - spread), min(1.0, centre + spread)


def human_classes(labels) -> set:
    """The words a person chose, from the stored JSON."""
    try:
        return {str(word) for word in json.loads(labels or "[]")}
    except (TypeError, ValueError):
        return set()


def score_frames(store, event: dict, model, cap: int = 40) -> tuple[dict, bool]:
    """Return per-class maxima and whether any sampled frame was inferred.

    Missing images and failed inference are unavailable evidence, not empty scenes.
    Sampling is even and deterministic so compared models see identical pictures.
    """
    import cv2

    from tapo.detect import yolox

    rows = [dict(row) for row in store.db.execute(
        "SELECT lane, at, path FROM frames WHERE event = ? AND lane = 'lo' ORDER BY at",
        (event["id"],))]
    cap = max(1, int(cap))
    if len(rows) > cap:
        step = len(rows) / cap
        rows = [rows[int(index * step)] for index in range(cap)]
    best: dict[str, float] = {}
    available = False
    for row in rows:
        path = Path(row["path"])
        image = cv2.imread(str(path)) if path.is_file() else None
        if image is None:
            continue
        tensor, ratio = yolox.preprocess(image, model.input_size)
        output = model.run(tensor)
        if output is None:
            continue
        detections = yolox.decode(output, ratio, model.input_size)
        available = True
        for item in detections:
            best[item["class"]] = max(best.get(item["class"], 0.0), item["score"])
    return best, available


def verdicts(store, model=None, rescore: bool = False, cap: int = 40,
             stored_model: str | None = None, camera: str | None = None) -> list[dict]:
    """One row per judged event: what a person said and what the detector said.

    Scores come from the predictions written while the event happened, because those
    are what the alerts saw. `rescore` ignores them and runs a model over the frames
    instead - the only way to compare two models on identical pictures, and the only
    way to score events collected before the detector was switched on.
    """
    query = ("SELECT id, camera, name, state, kind, started, ended, labels, motion, frames"
             " FROM events WHERE review = 'reviewed'")
    params = ()
    if camera is not None:
        query += " AND camera = ?"
        params = (str(camera),)
    with store.lock:
        rows = [dict(row) for row in store.db.execute(query + " ORDER BY started", params)]
    out = []
    for row in rows:
        said = human_classes(row["labels"])
        scores: dict[str, float] = {}
        available = False
        source = "stored" if not rescore else "frames"
        usable = bool(said) and "uncertain" not in said
        if rescore:
            # Uncertain and empty judgements never contribute a rate, so do not
            # read their evidence or spend inference on them.
            if model is not None and usable:
                scores, available = score_frames(store, row, model, cap)
        else:
            scores = store.event_prediction_scores(row, model=stored_model)
            available = store.event_has_observations(row, model=stored_model)
            if not available and usable and model is not None and stored_model is None:
                scores, available = score_frames(store, row, model, cap)
                source = "frames"
        out.append({**row, "said": said, "scores": scores, "source": source,
                    "available": available})
    return out


def comparable(rows: list[dict]) -> list[dict]:
    """Judged, certain events with successful detector observation evidence."""
    return [row for row in rows if row["said"] and "uncertain" not in row["said"]
            and row["available"]]


def _evidence_counts(rows: list[dict]) -> dict:
    available = len(comparable(rows))
    unlabelled = sum(not row["said"] or "uncertain" in row["said"] for row in rows)
    excluded = len(rows) - available
    return {"judged_events": len(rows), "available": available, "excluded": excluded,
            "unavailable": excluded - unlabelled, "unlabelled_or_uncertain": unlabelled}


def confusion(rows: list[dict], word: str, threshold: float) -> dict:
    """Event-level counts for one class at one threshold."""
    counts = {"tp": 0, "fp": 0, "fn": 0, "tn": 0, "skipped": 0}
    for row in rows:
        if "uncertain" in row["said"] or not row["said"] or not row["available"]:
            counts["skipped"] += 1
            continue
        truth = word in row["said"]
        guess = row["scores"].get(word, 0.0) >= threshold
        counts["tp" if truth and guess else "fp" if guess else "fn" if truth else "tn"] += 1
    return counts


def rates(counts: dict) -> dict:
    """Precision and recall, each with the interval its sample size earns."""
    tp, fp, fn, tn = counts["tp"], counts["fp"], counts["fn"], counts["tn"]
    return {"precision": (tp / (tp + fp)) if tp + fp else None,
            "recall": (tp / (tp + fn)) if tp + fn else None,
            "precision_interval": wilson(tp, tp + fp) if tp + fp else None,
            "recall_interval": wilson(tp, tp + fn) if tp + fn else None,
            "positives": tp + fn, "negatives": tn, "tested": tp + fp + fn + tn}


def top_class(scores: dict) -> str:
    return max(scores, key=lambda name: scores[name]) if scores else ""


def _watched_intervals(store, since: float) -> dict:
    """Union recorded observation spans per camera, including all models."""
    by_camera: dict[str, list] = {}
    for row in store.observed_intervals(since):
        start, end = max(since, float(row["start"])), float(row["end"])
        if end > start:
            by_camera.setdefault(row["camera"], []).append((start, end))
    merged = {}
    for camera, intervals in by_camera.items():
        spans = []
        for start, end in sorted(intervals):
            if spans and start <= spans[-1][1]:
                spans[-1] = (spans[-1][0], max(spans[-1][1], end))
            else:
                spans.append((start, end))
        merged[camera] = spans
    return merged


def alert_economy(store, rows: list[dict]) -> dict:
    """What the alerts cost, judged against the labels rather than against memory.

    The evaluation window begins when alerting started, clipped to retained alert
    history. Earlier events cannot be compared against this numerator.
    """
    since = store.alerts_since()
    # The rings are the cameras in the rows being reported, not the whole table: a
    # per-camera run that counted every camera's rings would put numbers beside
    # judgements from a different camera, and the false-alert rate would be diluted
    # by hours nobody asked about.
    cameras = {row.get("camera") for row in rows if row.get("camera")}
    alerts = [alert for alert in store.alerts_between() if alert["at"] >= since
              and alert["camera"] in cameras]
    intervals = {camera: spans for camera, spans in _watched_intervals(store, since).items()
                 if camera in cameras}
    hours = {camera: sum(end - start for start, end in spans) / 3600
             for camera, spans in intervals.items()}
    judged = [row for row in comparable(rows) if (row["started"] or 0) >= since]
    out = {"rings": len(alerts), "by_kind": {}, "by_camera": {}, "correct": 0, "wrong_class": 0,
           "false": 0, "unjudged": 0, "duplicates": 0, "missed": 0, "hours": hours,
           "since": since, "judged_in_window": len(judged), "motion": 0}
    for alert in alerts:
        kind = alert["kind"]
        out["by_kind"][kind] = out["by_kind"].get(kind, 0) + 1
        out["by_camera"][alert["camera"]] = out["by_camera"].get(alert["camera"], 0) + 1
        if kind == "motion":
            out["motion"] += 1
            continue                                # motion is not a class prediction
        near = [row for row in judged if row["camera"] == alert["camera"]
                and (row["started"] or 0) - RING_WINDOW <= alert["at"]
                <= (row["ended"] or row["started"] or 0) + RING_WINDOW]
        if not near:
            out["unjudged"] += 1
            continue
        said = set().union(*(row["said"] for row in near))
        if said & ALERT_CLASSES.get(kind, set()):
            out["correct"] += 1
        elif said & set(WORDS):
            out["wrong_class"] += 1
        else:
            out["false"] += 1
    seen: dict[str, float] = {}
    for alert in alerts:                              # rings close together on one camera
        if alert["at"] - seen.get(alert["camera"], 0.0) < 60.0:
            out["duplicates"] += 1
        seen[alert["camera"]] = alert["at"]
    for row in judged:
        # Dog and cat share one pet channel: one correct pet ring fulfils the
        # encounter even when the window contains both animals.
        channels = ({"person"} if "person" in row["said"] else set())
        if row["said"] & {"dog", "cat"}:
            channels.add("pet")
        for channel in channels:
            if not any(alert["camera"] == row["camera"]
                       and ALERT_CLASSES.get(alert["kind"], set())
                       & row["said"] & ALERT_CLASSES[channel]
                       and (row["started"] or 0) - RING_WINDOW <= alert["at"]
                       <= (row["ended"] or row["started"] or 0) + RING_WINDOW for alert in alerts):
                out["missed"] += 1
    total_hours = sum(hours.values()) or 0
    out["judged_events"] = len(judged)
    unavailable_alerts = sum(
        not any(start <= alert["at"] <= end
                for start, end in intervals.get(alert["camera"], []))
        for alert in alerts)
    out["hours_unavailable_alerts"] = unavailable_alerts
    out["hours_available"] = bool(total_hours) and unavailable_alerts == 0
    out["false_per_24h"] = (out["false"] / total_hours * 24) if out["hours_available"] else None
    return out


def _percent(value, interval=None) -> str:
    if value is None:
        return "     -"
    text = f"{value * 100:5.1f}%"
    if interval:
        text += f"  [{interval[0] * 100:.0f}-{interval[1] * 100:.0f}%]"
    return text


def report(store, rows: list[dict], models: list, thresholds=SWEEP) -> str:
    """The whole picture: evidence, accuracy per class, then what the alerts cost."""
    lines = []
    judged = comparable(rows)
    evidence = _evidence_counts(rows)
    lines.append("Evidence")
    lines.append(f"  {len(rows)} event(s) judged, {evidence['available']} available, "
                 f"{evidence['excluded']} excluded rather than guessed "
                 f"({evidence['unavailable']} without observation evidence, "
                 f"{evidence['unlabelled_or_uncertain']} 'uncertain' or empty)")
    by_camera: dict[str, int] = {}
    by_kind: dict[str, int] = {}
    by_state: dict[str, int] = {}
    for row in judged:
        by_camera[row["camera"]] = by_camera.get(row["camera"], 0) + 1
        by_kind[row.get("kind") or "motion"] = by_kind.get(row.get("kind") or "motion", 0) + 1
        by_state[row.get("state") or "?"] = by_state.get(row.get("state") or "?", 0) + 1
    lines.append(f"  by camera: {by_camera or 'none'}   by reason: {by_kind or 'none'}"
                 f"   by lighting: {by_state or 'none'}")
    audit = store.review_summary().get("audit") or {}
    lines.append(f"  audit windows: {audit.get('total', 0)} collected, "
                 f"{audit.get('reviewed', 0)} judged, {audit.get('person', 0)} of those with a person"
                 f" - the denominator for what motion missed")
    lines.append("")

    for model in models:
        label = model.name if model else "stored predictions"
        lines.append(f"Model: {label}")
        if model is not None:
            status = model.status()
            lines.append(f"  {status['model']}, {status['milliseconds_per_inference']} ms an inference"
                         f" ({status['inferences']} run, input {model.input_size[0]}x{model.input_size[1]})")
            if status["errors"]:
                # A model that refuses inputs is the difference between "it found
                # nothing" and "it was never asked properly". Say which.
                lines.append(f"  !! {status['errors']} input(s) refused or failed in this run:"
                             f" {status['error']}")
        sources: dict[str, int] = {}
        for row in rows:
            sources[row.get("source") or "stored"] = sources.get(row.get("source") or "stored", 0) + 1
        lines.append(f"  scores from: {sources}"
                     + ("  (stored = what the live detector saw; frames = scored afterwards)"
                        if len(sources) > 1 or "stored" in sources else ""))
        by_model = store.prediction_models()
        if len(by_model) > 1 or "(not recorded)" in by_model:
            # A stored score belongs to the model that wrote it. Two of them in one
            # table is not a problem to hide: it is a reason not to read the numbers
            # below as one detector's record.
            lines.append("  stored rows by model: "
                         + ", ".join(f"{name} {entry['rows']}" for name, entry in by_model.items())
                         + "  (thresholds calibrated on one of them do not carry to the other)")
        lines.append(f"  {'class':8} {'threshold':>9} {'precision':>20} {'recall':>20}"
                     f" {'tp/fp/fn/tn':>14}")
        lines.append("  (* marks the threshold with the best of the worse of the two - the balanced"
                     " operating point, not the one to use without reading it)")
        for word in WORDS:
            threshold_rows = []
            worst = None
            for threshold in thresholds:
                counts = confusion(rows, word, threshold)
                stats = rates(counts)
                threshold_rows.append((threshold, counts, stats))
                if stats["precision"] is None or stats["recall"] is None:
                    continue
                score = min(stats["precision"], stats["recall"])
                if worst is None or score > worst[0]:
                    worst = (score, threshold)
            if not any(stats["precision"] is not None or stats["recall"] is not None
                       for _, _, stats in threshold_rows):
                lines.append(f"  {word:8} {'-':>9} {'unvalidated':>20} {'unvalidated':>20}"
                             f" {'no available positives or predictions':>14}")
                continue
            for threshold, counts, stats in threshold_rows:
                if stats["precision"] is None and stats["recall"] is None:
                    continue
                mark = "*" if worst is not None and threshold == worst[1] else " "
                lines.append(f"  {word:8} {threshold:>8.2f}{mark} "
                             f"{_percent(stats['precision'], stats['precision_interval']):>20} "
                             f"{_percent(stats['recall'], stats['recall_interval']):>20} "
                             f" {counts['tp']:>3}/{counts['fp']:>3}/{counts['fn']:>3}/{counts['tn']:>3}")
        lines.append("")

    lines.append("Class confusion - events a person called person, what the detector's best class was")
    person_events = [row for row in judged if "person" in row["said"]]
    tally: dict[str, int] = {}
    for row in person_events:
        name = top_class(row["scores"]) or "(nothing)"
        tally[name] = tally.get(name, 0) + 1
    lines.append(f"  {tally or 'no available person events yet'}")
    lines.append("")

    economy = alert_economy(store, rows)
    lines.append("Alerts - what this actually cost")
    lines.append(f"  evaluated since {time.strftime('%Y-%m-%d %H:%M', time.localtime(economy['since']))}"
                 f", {economy['judged_in_window']} available judged event(s) in the retained"
                 f" alert window - the earlier ones are left out")
    lines.append(f"  {economy['rings']} ring(s) {economy['by_kind'] or ''} {economy['by_camera'] or ''}")
    lines.append(f"  judged: {economy['correct']} right, {economy['wrong_class']} right object wrong class,"
                 f" {economy['false']} false, {economy['unjudged']} with no judged evidence either way")
    lines.append(f"  {economy['motion']} motion ring(s), not scored as class predictions")
    lines.append(f"  {economy['duplicates']} duplicate(s) within a minute, {economy['missed']} judged"
                 f" person/pet encounter(s) that never rang (dog and cat share one pet channel)")
    lines.append(f"  watched camera-hours from recorded observation spans: "
                 f"{economy['hours'] or 'none recorded'} "
                 f"-> false class alerts per 24 camera-hours: "
                 + (f"{economy['false_per_24h']:.1f}" if economy["false_per_24h"] is not None
                    else "unavailable"))
    if not economy["hours"]:
        lines.append("  no elapsed observation coverage recorded; historical watched duration is"
                     " unavailable and prediction timestamps cannot reconstruct it")
    elif not economy["hours_available"]:
        lines.append(f"  historical watched duration is unavailable for "
                     f"{economy['hours_unavailable_alerts']} ring(s) outside recorded spans; "
                     f"prediction timestamps cannot reconstruct it")
    lines.append("")
    lines.append("Read this as: the counts are small, the intervals are wide, and nothing here is")
    lines.append("claimed for a class or a lighting condition that has no examples yet.")
    return "\n".join(lines)


def summarise(store, rows: list[dict], models: list, thresholds=SWEEP) -> dict:
    """The same numbers as JSON, so two runs can be compared without eyeballing."""
    payload = {"generated": time.strftime("%Y-%m-%dT%H:%M:%S"),
               **_evidence_counts(rows),
               "classes": {}, "economy": alert_economy(store, rows),
               "prediction_models": store.prediction_models(),
               "models": [{"name": model.name, "error": model.error,
                           "input_size": list(model.input_size),
                           "errors": model.status()["errors"],
                           "milliseconds": model.status()["milliseconds_per_inference"]}
                          if model is not None else {"name": "stored predictions"}
                          for model in models]}
    for word in WORDS:
        payload["classes"][word] = {}
        for threshold in thresholds:
            counts = confusion(rows, word, threshold)
            payload["classes"][word][str(threshold)] = {**counts, **rates(counts)}
    return payload


def load_model(name: str, *, provider: str = "auto", device_id: int = 0):
    """A detector by file name, loaded, with its error kept if it will not load."""
    from tapo.detect.model import Detector
    model = Detector(name, provider=provider, device_id=device_id)
    model.load()
    return model


