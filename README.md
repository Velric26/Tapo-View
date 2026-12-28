# Tapo View

Watch, record and get alerts from your Tapo cameras on a Windows PC. Everything stays on your
PC: no cloud account, no subscription, no upload.

[**Download for Windows**](https://github.com/Velric26/Tapo-View/releases/latest) ·
[Install](#install) · [Daily use](#daily-use) · [Settings](#settings) · [Help](#troubleshooting)

![Six cameras in Grid, one of them large](docs/grid.png)

*Drawn scenes, not real cameras.*

- **Live view** of all cameras in one window, with sound and pan/tilt. Same size, one large or
  two large, fitted to your screen. A picture or window that freezes is noticed and repaired.
- **Recording** in the camera's own quality: always, only on movement, or off, per camera.
- **Alerts** for people, dogs, cats and movement, recognised on your PC.
- **Private:** the app itself talks only to your cameras. Camera passwords are encrypted for your
  Windows account.

This is an independent project. It is not made, endorsed or supported by TP-Link; Tapo is a
trademark of TP-Link. You use it at your own risk; see the [disclaimer](#disclaimer).

## Install

You need Windows 11 (or 10 with the WebView2 runtime), and cameras on the same network that offer
a **Camera Account** in the Tapo app. Most battery cameras do not.

1. In the Tapo app, open each camera's **Advanced Settings → Camera Account** and create a
   username and password. This is not your Tapo login.
2. Download **`TapoCamerasSetup-<version>.exe`** from the
   [latest release](https://github.com/Velric26/Tapo-View/releases/latest) and run it. It needs
   no administrator rights, and can also start the app when you log on. The file is not signed,
   so Windows may warn about it: choose **More info → Run anyway**. The release names the file's
   SHA-256, so you can check it first. You can also [build it yourself](CONTRIBUTING.md#building-the-installer).
3. Open **Tapo Cameras**. The first time, it finds the cameras and asks for the camera
   account. Read the result for each camera: `AUTH` means a wrong username or password,
   `PATH` a wrong stream address, `FAIL` no answer.

To add cameras later, close the app and open **Tapo Cameras - find and add cameras** in the
Start menu. It adds and updates cameras and keeps the others, their settings and their
order. The old settings are saved next to the new ones as
`cameras.backup-<date>-<time>.json`.

**A newer version:** run its installer. It closes the app, replaces it and opens it again.
**Removing it:** Windows Settings → Apps. Your settings and recordings stay; delete the
folder in [Your data](#your-data) if you do not want them.

For recognition, put a YOLOX model such as `yolox_nano.onnx` from the
[YOLOX releases](https://github.com/Megvii-BaseDetection/YOLOX/tree/main/demo/ONNXRuntime)
in the `models` folder (see [Your data](#your-data)) and turn on **Monitoring → Recognition
and alerts**.

## Daily use

Open the **Tapo Cameras** shortcut. Closing the window stops everything, including
recording. Minimising does not: recording and alerts go on.

- **Focus** shows one large camera and the others beside it; click a small one to make it
  large. **Grid** shows all of them: **Same size**, **One large** or **Two large**, fitted to
  the number of cameras and the window. **Mirrored** puts the large ones on the right; it is
  there when the layout has pictures beside them.
- The layouts show for three seconds after you click Grid. Point at **Grid** to see them again.
- In Grid, drag a picture onto another to swap them, or pick a camera from the name on a
  picture. Point at a small one for its **Show large** button.
- Click the large picture, or any picture in Grid, to fill the window. Escape goes back.
- Point at a picture for its controls:

| Control | What it does |
| --- | --- |
| Speaker | Listen to the camera's microphone |
| Bell | Alert sound on or off for this camera |
| Gear | Recording, alerts and thresholds for this camera |
| Pan/tilt | Hold to move, release to stop (only on cameras that can move) |

- **Monitoring** holds the main switches for recording and recognition, and **Turn
  everything off, just watch**. That button never switches things back on; you do.
- **Settings** holds the look of the app, **Find cameras** (after an address changed) and
  **Reconnect**.
- A solid red dot means the camera always records; a red ring means it records when
  something moves.

**Alerts.** A person or pet must be seen twice within six seconds, and a camera rings at
most once a minute. After the beep, the PC plays that camera's microphone for 15 seconds. A
camera with its bell off *and* recording off is not analysed at all.

**Recordings.** The bar shows the day: green for pets, blue for people, orange for movement,
grey for video without any of these, dark for no video. Click it to play, scroll to zoom,
and use the calendar to go to a day and time. Videos have no sound and keep the camera's
original quality. All cameras share 100 GB; the oldest video is deleted first, so download
what you want to keep.

## Restarting the viewer

Needed after a change in `cameras.json`:

1. Stop: close the window, or
   ```bat
   "%LOCALAPPDATA%\Programs\Tapo Cameras\tapoview.exe" stop
   ```
2. Start: open the **Tapo Cameras** shortcut.

Opening the shortcut twice only brings the window to the front. A new installer restarts the app
itself.

`tapoview.exe run` runs without a window and shows the log; open <http://127.0.0.1:8765/> in
a browser.

## Your data

Everything is in `%LOCALAPPDATA%\TapoView\`; type that into the Explorer address bar:

| Path | Contents |
| --- | --- |
| `cameras.json` | Settings and camera accounts; passwords are encrypted for your Windows account |
| `recordings\`, `recordings.db` | Video and its index |
| `library\`, `events.db` | Pictures and labels for Review |
| `models\` | Recognition models |
| `tapoview.log` | Messages and errors |

- **Keep `bind` at `127.0.0.1`.** The viewer has no password. Do not open it to your network
  or the internet.
- Passwords open only in the Windows account that saved them. On another PC, or to change
  one: stop the viewer, write `"password": "..."` in that camera's entry, and start it. It is
  encrypted at once.
- Before you share a log or `cameras.json` with anyone, take out names, addresses and accounts.

## Settings

Use the app where you can. Everything else is in `cameras.json`: **stop the viewer before you
edit it.** Open a group to see its settings and their defaults.

<details><summary><b>View</b></summary>

| Setting | Default | Meaning |
| --- | --- | --- |
| `bind`, `port` | `127.0.0.1`, `8765` | Address of the viewer |
| `transport` | `tcp` | `udp` can lose pictures on Wi-Fi |
| `fps` | `12` | Pictures per second on screen; `hi_fps`, `lo_fps` set it per stream |
| `hi_width`, `lo_width` | `1920`, `640` | Width of large and small pictures; `0` is the camera's own |
| `jpeg_quality` | `72` | Quality on screen; does not change recordings |
| `native_window` | `true` | The app's own window; `false` uses Chrome or Edge |
| `window_width`, `window_height` | `1600`, `900` | Size of the window |
| `ui_view` | `focus` | or `grid` |
| `ui_grid_layout` | `same` | or `one`, `two`: how many cameras Grid shows large, the first in `cameras`; `one_right`, `two_right` mirrored |
| `ui_theme` | `dark` | or `light` |
| `ui_ptz` | `pad` | or `arrows` on the picture |
| `ui_side_panel` | `activity` | or `empty` |
| `ui_grid_fit` | `whole` | or `crop` to fill each place |
| `overlay_boxes` | `true` | Outline what is recognised |
| `tile_log_lines`, `tile_log_fade_seconds` | `3`, `60` | Notices on each picture |
| `monitoring` | `false` | Keep the small streams open even when nothing uses them |

</details>

<details><summary><b>Recording</b></summary>

| Setting | Default | Meaning |
| --- | --- | --- |
| `recording` | `false` | Main switch |
| `recording_max_gb`, `recording_reserve_gb` | `100`, `5` | Space for video, and disk space to leave free |
| `recording_pre_seconds`, `recording_post_seconds` | `5`, `10` | Video kept before and after movement |
| `recording_segment_seconds` | `60` | Length of one file |
| `recording_buffer_mb` | `32` | Memory per camera for the seconds before movement |

</details>

<details><summary><b>Recognition and alerts</b></summary>

| Setting | Default | Meaning |
| --- | --- | --- |
| `detect` | `false` | Main switch |
| `detect_model` | `yolox_nano.onnx` | Model file; larger ones find more and cost much more |
| `detect_provider` | `auto` | Graphics card if possible; `cpu` or `directml` forces one |
| `detect_gpu_device` | `0` | Which graphics card |
| `detect_fps` | `1.0` | Looks per second and camera |
| `alert_scores` | person `0.6`, pet `0.4` | How sure it must be, 0 to 1 |
| `alert_volume` | `0.6` | Loudness of the beep |
| `alert_listen` | `true` | Play the microphone after an alert |
| `alert_listen_seconds`, `alert_listen_volume` | `15`, `1.0` | How long and how loud |
| `camera_events`, `beep_on_motion` | `false` | The cameras' own event messages; unreliable, leave off |

</details>

<details><summary><b>One camera</b>, inside its entry in <code>cameras</code></summary>

| Setting | Default | Meaning |
| --- | --- | --- |
| `id` | | Never change it: recordings belong to it |
| `name`, `host`, `user`, `password` | | Set by setup |
| `rtsp_port`, `onvif_port` | `554`, `2020` | Ports of the camera |
| `hi_path`, `lo_path` | `/stream1`, `/stream2` | Streams; the second lens of a dual camera can be `/stream6`, `/stream7` |
| `recording` | `motion` | `always`, `motion` or `off` |
| `min_motion` | `1.5` | Percent of the picture that must change to count as movement |
| `beep` | `true` | The bell |
| `alerts` | person and pet | `person`, `pet`, `motion` on or off, and own `volume` and `scores` |
| `listen_seconds`, `listen_volume` | | Own values for the microphone after an alert |
| `detect_model`, `event_model`, `zoom_fps` | | Own models and rate of close looks |
| `collect` | `true` | `false` keeps this camera out of Review |

</details>

## Review (optional)

Review saves pictures of events so you can label them and measure how good recognition is.
It is off by default. Set `review_enabled` and `collect` to `true` and restart; a **Review**
tab appears.

<details><summary><b>Keys, settings and commands</b></summary>

| Key | Action |
| --- | --- |
| `1`–`5` | Person, dog, cat, none, uncertain |
| `Enter` | Done, next event |
| `J`, `K` | Next, previous |
| `H` | Large or small pictures |
| `X`, `A` | Select this one, or the whole page |
| `Z` | Undo |
| `R`, `Esc` | Reload, close |

Labels never change the models or thresholds by themselves.

| Setting | Default | Meaning |
| --- | --- | --- |
| `review_enabled`, `collect` | `false` | Turn on Review, and saving pictures for it |
| `store_max_gb`, `store_max_age_days`, `store_reserve_gb` | `20`, `14`, `5` | Space and time to keep pictures. Labelled events are never deleted |
| `collect_fps`, `collect_min_motion` | `3`, `1.5` | Pictures per second, and the movement that starts an event |
| `collect_pre_seconds`, `collect_post_seconds` | `5`, `10` | Time kept before and after |
| `collect_hd`, `collect_hd_fps`, `collect_hd_width` | `on_event`, `1`, `1920` | Large pictures: `on_event`, `always` or `off` |
| `audit` | `true` | Also save short samples at random times, to show what movement misses |
| `audit_min_minutes`, `audit_max_minutes`, `audit_seconds` | `240`, `480`, `3` | How often and how long |
| `detect_event_fps`, `detect_event_model`, `detect_zoom_fps` | `3`, same model, `1` | More and closer looks while an event is open |
| `day_hours` | `[7, 19]` | Hours marked as day |

Commands, each after `tapoview.exe` in `%LOCALAPPDATA%\Programs\Tapo Cameras`:

| Command | What it does |
| --- | --- |
| `events --open` | Opens the folder of the newest event |
| `evaluate --camera cam1` | Compares what recognition found with your labels |
| `evaluate --compare yolox_nano.onnx,yolox_s.onnx --frames-per-event 8` | Compares two models on the same pictures |
| `--help` | Shows every command and option |

</details>

## Troubleshooting

| Problem | What to do |
| --- | --- |
| Setup finds no camera | Create the Camera Account; put PC and cameras on the same network, not a guest network; or give the addresses: `tapoview.exe setup --hosts 192.168.1.10,192.168.1.11` |
| No picture | Read the end of `tapoview.log`. Often the account is wrong, or the Tapo app is using the camera's streams |
| A picture says **Frozen** | That camera stopped sending. The app connects to it again by itself |
| The whole window freezes or is blank | It repairs itself in up to half a minute, and `tapoview.log` says how. If it cannot, Windows shows a notification: close the window and open the app again. Recording goes on meanwhile |
| The app closed by itself | Look whether the PC ran out of memory: Windows then ends programs. Open the app again |
| A camera changed address | **Settings → Find cameras**. A fixed address in the router prevents it |
| No pan/tilt | Wait ten seconds; if it stays away, that camera cannot move |
| Controls there, but it does not move | Turn off Motion Tracking in the Tapo app |
| No alerts | Check **Monitoring**, the bell, the camera's alerts, and that the model file exists |
| Recording stopped | The disk is full, or below the space to leave free |
| "Cannot use cameras.json" | The message names the camera and the setting to correct |
| Closing takes long | A moving camera did not confirm that it stopped. Recordings are already safe |
| A camera is gone for good | Close the app, run `tapoview.exe setup --replace`: it removes every camera it does not find |

<http://127.0.0.1:8765/status> shows the state of every part.

## Contributing and security

Problems and ideas are welcome as [issues](https://github.com/Velric26/Tapo-View/issues). How the
app is built, its known limits and open work are in [CONTRIBUTING.md](CONTRIBUTING.md). Report a
security problem privately, see [SECURITY.md](.github/SECURITY.md).

## Disclaimer

**You use Tapo View at your own risk.** It is a free hobby project, provided "as is", without
warranty of any kind and without a promise of support or updates.

As far as the law allows, the author and contributors are not liable for any damage or loss that
comes from using it or from not being able to use it. That includes missed or false alerts, lost
or missing recordings, problems with your cameras, PC or network, and theft, damage or injury.

- **It is not a security or safety system.** Alerts and recordings can fail or come late. Do not
  rely on it to protect people or property, or to watch over children, patients or animals.
- **You are responsible for how you use it.** Follow the laws where you live on filming, recording
  sound and privacy, and only connect cameras that you own or may use.
- **Keep your cameras safe yourself:** use strong passwords and current camera software.

The [licence](LICENSE) also excludes warranty and liability, in its sections 15 and 16.

## Licence

Copyright © 2026 Velric26. Free software under the [GNU General Public License 3.0](LICENSE): you
may use, change and share it, and what you share must stay under the same licence.

It uses the work of others, above all FFmpeg, x264, OpenCV, ONNX Runtime, YOLOX and pywebview; see
[THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md).
