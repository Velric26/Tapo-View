# Contributing

Using the app is in [README.md](README.md); this file is for whoever changes it.

- **A problem or an idea:** open an [issue](https://github.com/Velric26/Tapo-View/issues). Say
  which version, camera model and Windows you use. Leave out passwords, addresses, serial numbers
  and pictures of your home.
- **A change:** for anything larger than a small fix, open an issue first. Keep it small and in
  the style around it, run [the checks](#checks) and try changed pages in the app. By sending it
  you agree to share it under the [GPL-3.0](LICENSE).
- **Never commit** passwords, logs, models, pictures or video. Use made-up addresses, such as
  `192.0.2.1`, in checks.

## The parts

`tapoview.py` starts `tapo/cli.py`. Everything else is in `tapo/`:

| Part | Files |
| --- | --- |
| Start and stop | `cli.py` commands, `launch.py` one instance, its window and `stop`, `setup_flow.py` first run |
| **The running app** | **`viewer.py` starts, changes and stops everything below** |
| Settings | `config.py` file and defaults, `settings.py` checks what a page may change, `dpapi.py` encrypts passwords |
| Cameras | `rtsp.py`, `onvif.py`, `capture.py` pictures, `audio.py` sound, `ptz.py` motors, `monitor.py` keeps streams open |
| Recording | `recording.py` writes video, `recordings_store.py` index and disk space |
| Recognition | `motion.py`, `detect/` the models, `collector.py` movement and Review pictures, `imaging.py` day or night |
| Alerts | `alerts.py` decides, `console.py` beeps, `listen.py` plays the microphone, `activity.py` what was seen lately, `events_watch.py` the cameras' own events (off) |
| Review | `store.py` pictures and labels, `evaluate.py` measures |
| Web | `web/server.py` which address does what, `pages.py` builds pages, `streams.py` pictures, sound and video, `recordings.py` and `review.py` their data |
| Windows | `native_window.py` the app window, `window_watch.py` notices and repairs a frozen one, `windows.py` the browser window used without WebView2 |
| Installer | `build.bat` makes it, `installer/` how |

One camera connection serves everyone who needs it: screen, recording and recognition.
It closes ten seconds after the last user leaves.

## Rules to keep

**Locks.** Take them in this order: stop, activity, recording, config. Never wait for a
worker thread while holding one of the last three; its callbacks need them.

**Settings.** Check the whole request, save to disk, then change what is running. A failed
save changes nothing. Camera entries are changed in place, because running parts hold them.

**Start.** Take the port before starting anything, so a second viewer cannot record twice.

**Stop.** Tell the motors to stop, then finish recordings and databases, and only then wait
for the motors to confirm. A camera without power must not cost a recording.

**Streams.** Release the exact stream you were given: it may have been replaced. Do not
change a shared picture; copy it.

**Pan/tilt.** The server stops the motors itself six seconds after the last command, and
repeats a stop until the camera confirms it.

**Disk.** Reserve space before writing. Delete only files that are proven to be ours.
Labelled Review events are never deleted; old video is, oldest first.

**Video.** The camera's packets are saved unchanged. Time comes from when they arrive,
because these cameras send wrong time stamps and frame rates.

**Alerts.** `alerts.py` alone decides whether the PC makes a noise. Labels on the timeline do
not depend on alert switches.

**Recognition.** The model wants BGR, 0–255, padded with 114 at the right and bottom; its
output still needs decoding (`detect/yolox.py`). Looking runs on a timer, never only on
movement, or still people would be missed. One thread runs all models.

**Frozen pictures.** Three things can stand still, and each is noticed where it shows. A
camera: `capture.py` calls it stale after five seconds. One picture: an `<img>` keeps its last
one and says nothing, so the page looks up its own pictures in `/status` and asks again for one
that stopped. The window: WebView2 is several programs, and when one hangs, page and server still
believe that all is well. `window_watch.py` asks the page when it last drew and Windows whether
the window shows anything, then repairs with as little as will do: show the page again, new
drawing part, load the page, new window. It never decides on one answer, and never while nobody
can see the window.

**Pages.** Each page is one file, filled in once with `theme.css`, `icons.svg` and
`shared.js`. Colour only carries meaning: person, pet, movement, recording, problem.

**Grid.** Nothing stores where a picture goes. `arrange` in `live.html` tries every plan for the
number of cameras and picks the best for the window; only the style and the camera order are
saved. A large picture uses the camera's full stream, so there are never more than two.

**Security.** The server answers only this PC and only its own pages, but has no password.
Changes are POST requests. Camera errors are logged without credentials.

**Windows.** Explorer remembers icons by file name: a new drawing needs a new file name.

**Two data folders.** The installed app uses `%LOCALAPPDATA%\TapoView`, the source code
`TapoView-dev`. Do not let them share one: Python from the Microsoft Store writes new files to
a private copy of that place, which would split a database in two. `TAPOVIEW_DATA` names any
other folder.

## What was learned

Measured with three cameras, on small samples. Treat them as reasons, not as promises.

- **Model size.** On 181 labelled events, `nano` found 84 % of people and few dogs; `m` found
  92 % at 35 times the work. `nano` is the default; a camera can have its own.
- **Graphics card.** DirectML took recognition from 11 ms to 2 ms per look for `nano`, and
  from 113 ms to 6 ms for `s`, with the same results.
- **Movement level.** 1.5 % ignores swaying plants. No level separates all people from all
  rain and shadows.
- **Fixed objects.** One covered object caused most wrong alerts of one camera. A model that did
  not see a person in it fixed that. Rules on size or position lost real people.
- **Lights.** A change across 60 % of the picture together with a jump in brightness is a
  lamp, not a visitor.
- **The cameras' own events** came late or not at all on two of three models.
- **Camera clocks.** Trusting the advertised frame rate gave errors of up to 20 minutes per
  recorded hour.

## Known limits

- **Find cameras** can accept a different camera at an old address, and then overwrites the
  stored serial number.
- `--config` changes the settings and log file only. Recordings and events still go to the
  normal place, so tests must redirect them, as `patch_globals` in `tests/common.py` does.
- With more than nine cameras the browser runs out of connections (`src` in `live.html`).
- Listening after an alert has small audible gaps and uses another camera connection.
- When not even a little memory is left, Windows ends the app or its window's parts. Nothing
  starts the app again. The window used without WebView2 is not watched.
- No test has run for 24 hours, and accuracy was never measured on events that were not also
  used to choose the settings.

## Open work

In this order:

1. **Find cameras** must refuse a camera whose serial number does not match.
2. Run for 24 hours with every part on, with lost cameras, sleep and a full disk; record the
   memory, threads and gaps.
3. Write Review pictures in their own thread, with a limit and a count of lost ones.
4. Areas to ignore, per camera and class, drawn on a picture. They must not hide other
   classes, stop recording, or stay valid after the camera moved.
5. Follow each person or pet instead of comparing nearby boxes, and start again after a
   reconnect or a move.
6. Measure accuracy on separate days: aim for 90 % of events found and at most one wrong
   alert per camera and day. Only then change thresholds or models.
7. Setup inside the app's window; now it asks its questions in a console.

Not without a login, encryption and limits on requests: use from a phone or another PC.
Decided against: training models automatically, hiding everything that stands still, and
looking only when something moves.

## Building the installer

Once: install Python 3.13 and [Inno Setup 6](https://jrsoftware.org/isdl.php). Then:

```bat
build.bat
```

It takes about a minute and makes `dist\TapoCamerasSetup-<version>.exe`. The version is
`VERSION` in `tapo/__init__.py`. PyInstaller puts Python, the libraries and the app into one
folder with two programs: `Tapo Cameras.exe` is the app, `tapoview.exe` the same with a
console, for setup and commands. The build starts the result with made-up data and fails if
a part is missing. Run the installer to update the installed app; `/SILENT` asks nothing.

To try a change without building, copy `cameras.json` to `%LOCALAPPDATA%\TapoView-dev`, give it
another `port`, and run `.venv\Scripts\python.exe tapoview.py run --window`.

## Checks

```bat
npm run check
```

It runs all of these; each must be clean:

| Command | Checks |
| --- | --- |
| `.venv\Scripts\python.exe smoke.py` | The app, without cameras and with its own temporary data |
| `npm run test:js` | The logic of the Live page |
| `npm run lint` | Python and JavaScript style and mistakes |
| `npm run typecheck` | Python types |

Once, before that: `build.bat` and `npm ci`.

The app's checks are in `tests/`, one file per area. `smoke.py recording ptz` runs only those
areas or names; `--live` also opens one real camera, and `--built` starts the built `.exe`.
`--window` opens real windows and makes their parts hang, for about four minutes: run it after a
change to the window, with nothing else in front. `--window real_hangs` is one of them. To add a check, write a
function called `check_...` in the right file; it runs by itself. These checks do not see the
page: try a changed page in the app.

`python -m tapo.benchmark --help` compares processor and graphics card on saved video.
