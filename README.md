<p align="center">
  <img src="web/mark.svg" width="64" height="64" alt="">
</p>

# PostureSense

PostureSense uses your webcam to help you notice changes in your sitting posture and blinking habits while you work at a screen.

[`MIT licence`](LICENSE) · `Runs in the browser` · `No backend` · `Offline support`

**Experimental awareness tool, not a medical device.**

Live demo: https://posturesense-blink.netlify.app/

[Quick start](#quick-start) · [Privacy](#privacy) · [How it works](#how-it-works) · [Tests](#tests) · [Python app](#original-python-version)

## What it does

| Feature | What you can do |
| --- | --- |
| Front view | Check for slouching, leaning in, head tilt and shoulder tilt. |
| Experimental side view | Check for forward head posture or slouching. |
| Blink tracking | Count blinks in front view and get a reminder if you blink fewer than 10 times in the past minute. |
| Break reminders | Follow the 20-20-20 rule with a 20-second reminder every 20 minutes by default. |
| Personalisation | Fit posture thresholds to your movements and try a guided posture test or front-view eye test. |
| Dashboard and reports | Choose a light or dark theme. After a session, download your data as CSV or your report as PNG. |

## Quick start

### Open the app

Use the live demo when available, or run the site locally. From the repository root, choose **one** of the following options. The models are included.

**Node.js**

```sh
cd web
node preview.mjs
```

**Python 3**

```sh
cd web
python -m http.server 8000 --bind 127.0.0.1
```

Keep the terminal open and visit [PostureSense](http://127.0.0.1:8000/). Press Ctrl+C to stop the server.

Double-clicking `index.html` can block JavaScript modules and model loading. Offline support requires HTTPS or a local address like the one above.

### Start a session

1. Choose front or side view in **Settings**. Use front view for blink tracking.
2. Select **Start monitoring**, allow camera access and position yourself in the guide.
3. Select **Start calibration**. Sit upright and still while the countdown runs.
4. Follow the dashboard feedback. Select **End session** to review and download your summary.

For a personal profile or guided test, choose **Personalise & test** on the home screen.

## Privacy

**Video is processed on your device and never uploaded.** The web app uses no accounts, analytics, CDN or backend. It requests its own files, models and updates from the host. These requests contain no video or measurements.

- **Saved preferences** use one localStorage key, `posturesense.settings.v1`. It holds the view, theme, notification sensitivity, sound preference, reminder interval and personal profiles for each view.
- **Session measurements, subject IDs, test results and history** stay in memory. Reloading clears them. Select **Clear history** to remove completed test history. The app does not use sessionStorage.
- **Downloads** stay on your device. The browser stores static app files and models separately for offline use.

## Offline use

Visit once online and wait for **Ready offline**. Reopen the same address in the same browser profile. Camera permission is still required.

Clearing site data, ending a private browsing session or running low on browser storage can remove offline files. Reconnect and reopen the site to restore them.

## How it works

The browser app uses HTML, CSS, JavaScript and Canvas. [MediaPipe Tasks Vision](web/assets/v1/vision/package.json) `0.10.32` runs two bundled models using WebAssembly.

- **Pose Landmarker Lite** locates the nose, ears and shoulders. PostureSense smooths measurements over eight frames and compares them with your upright baseline. The posture timer waits three seconds to warn and one second to clear.
- **Face Landmarker** locates the eyes in front view. PostureSense measures eye openness using the eye aspect ratio (EAR) and counts a blink when the eyes reopen after a brief closure.

### Default posture thresholds

| View | Measurement | Default trigger |
| --- | --- | --- |
| Front | Leaning in | Ear spacing relative to frame width exceeds 1.08 × baseline |
| Front | Slouching | Nose height above the shoulders relative to shoulder width falls below 0.87 × baseline |
| Front | Head or shoulder tilt | Either angle changes by more than 4° from baseline |
| Side | Ear-to-shoulder angle | Drops by more than 10° from baseline |
| Side | Nose-drop ratio | Increases by more than 0.07 from baseline |

Leaning in takes priority over slouching in front view. Either side-view trigger gives the same warning. These [prototype settings](web/js/core/posture.js) are not clinical limits.

## Tests

The tests use synthetic inputs and require no webcam or personal recordings.

- **Browser** — With the local server running, open [the test page](http://127.0.0.1:8000/tests/). It includes 31 checks, including canvas mirroring.
- **Node.js** — Run the 30 groups that do not require a browser canvas from the repository root.

```sh
node web/tests/run.mjs
```

## Original Python version

The [desktop app](python/) runs separately from the browser app. With Python and Tk installed, open Windows Command Prompt in the repository root and run

```cmd
cd python
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
python download_models.py
python app5.py
```

The downloader retrieves missing models from Google. The desktop app uses OpenCV for webcam capture and saves results locally.

**Evaluation tables** require your own test CSVs. For **Calibrated vs fixed**, run a front-view posture test with default thresholds and subject ID `S1`. The comparison needs `Straight` rows for exactly `S1` in `posture_test_frames.csv`. A personal-profile ID such as `S1_P` does not match.

## Screenshots

| View | Planned image |
| --- | --- |
| Dashboard | `docs/screenshots/dashboard.png` |
| Session summary | `docs/screenshots/summary.png` |
| Mobile | `docs/screenshots/mobile.png` |

## Project structure

```text
web/                 Browser app
  index.html         Start page
  css/               Layout and themes
  js/                Monitoring logic and interface
  assets/            MediaPipe runtime and models
  tests/             Synthetic tests
python/              Desktop app and evaluation scripts
docs/screenshots/    Screenshot folder
```

## Limitations

The scripted prototype tests involved one participant. PostureSense has not been clinically validated. Lighting, camera position, glasses and frame rate can affect readings. Side view is experimental and measures posture only.

Use a recent browser with camera access, WebAssembly and Canvas support. Offline use requires service workers. Permissions and storage limits vary by browser and device.

## Licence

PostureSense uses the [MIT licence](LICENSE). Third-party components retain their own licences, including the [MediaPipe runtime licence](web/assets/v1/vision/LICENSE).

## Acknowledgements

Google MediaPipe provides landmark detection. OpenCV supports webcam capture and image processing in the desktop app.
