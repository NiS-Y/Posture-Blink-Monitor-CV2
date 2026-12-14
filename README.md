# PostureSense

PostureSense uses your webcam to compare posture with your own seated baseline, track blinks in front view and offer break reminders. It includes guided personalisation and scripted posture and eye tests.

**Experimental awareness tool, not a medical device.**

**Video is processed on your device and never uploaded.** All detection runs in the browser. The web app uses the local @mediapipe/tasks-vision **0.10.32** ES module, both WASM variants and two local model files. It needs no backend, CDN, account, analytics service, build step or package installation.

## Start here

- `web/` is the complete static site. Only this directory belongs on Netlify.
- `python/` contains the desktop reference and its requirements. It is independent of the browser application.
- `netlify.toml` configures hosting for Git-based deploys. PostureSense is released under the [MIT License](LICENSE). Third-party components retain their own terms, including the [MediaPipe runtime licence](web/assets/v1/vision/LICENSE).
- If you received a ZIP, extract it first. Open the folder with this README, web, python and netlify.toml. This is the repository root.

## Run locally

Open Command Prompt in the repository root. Choose **one** of the following options. Keep that window open.

**Node.js** is recommended for preview. No npm install is needed.

```cmd
cd web
node preview.mjs
```

**Python** is an alternative static file server.

```cmd
cd web
python -m http.server 8000 --bind 127.0.0.1
```

Open [PostureSense](http://127.0.0.1:8000/) in Chrome or Edge. If port 8000 is busy, run `node preview.mjs 8051` and open [port 8051](http://127.0.0.1:8051/). Stop the preview with Ctrl+C. Double-clicking index.html uses a file URL. That can block ES module imports and model requests, and service workers need HTTPS or a local loopback origin.

Select **Start monitoring**, allow camera access and follow the position and calibration prompts. Use Settings to change view before calibration. The side view uses posture only. Choose **Personalise & test** to fit a profile or run an evaluation. Posture trials use 3 seconds of preparation in front view and 5 in side view, followed by a 6-second hold.

## Privacy and data

The web app processes camera frames locally. It has no analytics, external scripts or upload endpoint. After the page opens, the service worker can fetch same-origin app files to prepare offline access. Starting the camera loads the bundled runtime, WASM and models, using the cache when available. Returning to the tab while online can check `sw.js` for updates. The test page reads a local synthetic fixture. These requests carry no video or measurements. The host can see ordinary web requests.

- **localStorage** uses one key, `posturesense.settings.v1`. It holds the selected view, theme, notification sensitivity, sound preference, reminder interval and per-view threshold profiles. Profiles include thresholds, status, view, fitting fraction and, for fitted profiles, creation time.
- **sessionStorage** is unused. Cache Storage holds only static application files and model assets.
- **In memory** the app keeps session measurements, subject IDs, test results and history. Use Clear history to discard completed tests or reload the page. CSV, PNG and profile JSON downloads remain on your device until you delete them. Keep them outside this repository.

The separate Python desktop app writes files locally. Its model downloader contacts Google to retrieve missing files.

## Offline use and updates

1. Visit the published HTTPS site online and wait for **Ready offline**. The first load stores roughly 33 MB of static files in browser Cache Storage. The models can take time to download.
2. Revisit the same address in the same browser profile with the internet disconnected. Camera permission is still required. Browser eviction, clearing site data or closing private browsing can remove the cache.
3. If setup fails, reconnect and open Privacy → Check offline access. When **Update available** appears, finish any session and save desired downloads before selecting **Reload**. Reloading clears in-memory results.
4. To publish changes, give `CACHE` in `web/sw.js` a new version for every release and update its asset list when files change. The worker checks for updates when the site opens or returns to the foreground. It deletes old PostureSense caches on activation. Assets under `web/assets/v1/` are immutable for one year. If their bytes change, move to a new version directory and update the paths in js/ui/vision.js, sw.js and netlify.toml together. Keep the model byte counts in vision.js current.

## Run the synthetic tests

With the preview running, visit [the browser tests](http://127.0.0.1:8000/tests/). Use your chosen port. The browser should report **31/31** including the canvas mirroring check. No webcam, personal profiles or real session files are used.

In a second terminal at the repository root, Node 22.14 or newer can run the 30 groups that do not need a browser canvas.

```cmd
node web/tests/run.mjs
```

To regenerate the expected data with Python and NumPy from the repository root, run `python web/tests/generate.py python`. This rewrites only web/tests/golden.json. Rerun the suite afterward. See [test details](web/tests/README.md).

## Upload to GitHub

Pick **one** method. Use a fresh copy from the release archive. To keep session data private, inspect the files before uploading. Website uploads do not enforce .gitignore.

### GitHub website

1. Sign in and open [New repository](https://github.com/new). Choose your account, name it `PostureSense` and choose visibility. Leave the automatic README, .gitignore and license options off. Select **Create repository**.
2. In the empty repository, choose **uploading an existing file**. If a repository already has files, use **Add file → Upload files**.
3. Drag in the **contents** of the extracted repository root. Include web, python, README.md, netlify.toml, LICENSE and .gitignore. Keep both folder hierarchies intact. Do not upload the ZIP or an extra enclosing directory.
4. If .gitignore is hidden, enable hidden files in File Explorer. If it is missing from the upload list, use **Add file → Create new file** after the first commit, name it `.gitignore`, paste the supplied contents and commit.
5. Enter a commit message, select **Commit changes**, and confirm that `web/index.html`, both files under `web/assets/v1/models/` and both WASM binaries under `web/assets/v1/vision/wasm/` appear in the repository. See [GitHub upload instructions](https://docs.github.com/en/repositories/working-with-files/managing-files/adding-a-file-to-a-repository).

### Windows Command Prompt

Install Git for Windows and create the same empty GitHub repository as in step 1. Open the extracted root in File Explorer, type `cmd` in the address bar and press Enter. Run these commands in order. Replace YOUR-USERNAME with your GitHub account or organisation.

```cmd
git init -b main
git config core.autocrlf false
git add .gitignore LICENSE README.md netlify.toml web python
git status --short
```

Review the staged list. Stop if you see private files or missing model files. Then run the following commands.

```cmd
git commit -m "Publish PostureSense static site and Python reference"
git remote add origin https://github.com/YOUR-USERNAME/PostureSense.git
git push -u origin main
```

Complete GitHub sign-in if asked. If Git asks for your identity, set `git config user.name "GitHub display name"` and `git config user.email "your verified GitHub email"`, then retry the commit. Do not put passwords or tokens in the repository. See [GitHub command-line guidance](https://docs.github.com/en/migrations/importing-source-code/using-the-command-line-to-import-source-code/adding-locally-hosted-code-to-github).

## Publish on Netlify

### Connect GitHub for automatic deploys

1. Sign in to [Netlify](https://app.netlify.com/start), choose your team and select **Add new project → Import an existing project**.
2. Choose **GitHub**, grant access to PostureSense and select the repository.
3. Choose branch `main`. Leave the base directory and build command empty. Set the publish directory to **web**. The root netlify.toml supplies this value. No environment variables or functions are needed.
4. Select **Deploy**. Open the generated HTTPS address after the deploy succeeds. Later pushes to main trigger new deploys.
5. Run the checks below. See [Netlify project setup](https://docs.netlify.com/manage/projects/add-new-project/) and [custom headers](https://docs.netlify.com/manage/routing/headers/).

### Manual drag-and-drop deploy

1. Extract the separate PostureSense-Netlify-Drop ZIP. Use the folder containing index.html and `_headers` directly inside it. It contains only the static site and an equivalent copy of the hosting rules.
2. Open [Netlify Drop](https://app.netlify.com/drop) and drag that folder into the drop area. If working from GitHub alone, the web folder also contains the runnable site. For a manual deploy, first copy the header rules into a Netlify `_headers` file inside web using the syntax in the custom headers guide. The root netlify.toml is outside a web-only upload.
3. Open the generated HTTPS link. For future manual updates, use the existing project's **Deploys** page and drop the updated static folder there. Keep `_headers` in sync with netlify.toml.

### Check the live deployment

- Visit `/tests/` on the deployed origin and confirm 31 passes. Open the main page and wait for Ready offline.
- In browser developer tools, verify the WASM responses use `application/wasm`, task files use `application/octet-stream`, and all app assets are same-origin. Check the initial network response before the service worker takes control.
- Allow the camera, complete calibration, stop and check CSV and report downloads. Try denying permission and restoring it. Reload the main page offline and try again.
- Only web is published. The private working directory, Python scripts in the root python folder, evaluation logs and fitted user profiles should never be copied into the static site.

## Run the original Python desktop version

Use a separate Command Prompt in the repository root. The original reference environment used Python 3.12. A clean install and desktop startup were also tested with 64-bit Python 3.13.5 on Windows. Install Python with Tk support and use a webcam for monitoring. The contrib OpenCV package provides cv2.

```cmd
cd python
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
python download_models.py
python app5.py
```

The original downloader uses the internet to retrieve missing models into python/models. To use the same model bytes as the web release without downloading, first create `python/models` and copy both .task files from `web/assets/v1/models` into it. The downloader skips files already present. Run `python app4.py` for the earlier UI.

### Evaluation tables in app5.py

Open **Results** to see the evaluation tables. A new installation has no useful comparison data until you run your own tests. No participant CSVs are included. The **Calibrated vs fixed** tab runs `compare_methods.py` on `python/posture_test_frames.csv`. It uses rows with subject exactly `S1` and state exactly `Straight` for its fixed baseline. Complete a front posture test with default thresholds and ID `S1` first. A personal-profile ID such as `S1_P` does not match. Missing files or missing reference rows can produce an error in this tab. The other tables use your local posture summaries and eye test CSVs.

The Python app writes local logs and profiles. They are ignored by Git. This desktop workflow is separate from Netlify and the browser.

## Limits

The scripted prototype tests are single-participant demonstrations. Synthetic regression checks measure software agreement and do not establish clinical validity. Lighting, framing, glasses, camera angle, occlusion and webcam speed can change readings. Blink thresholds use processed frame counts. Slow devices or background-tab throttling can affect calibration and blink counts. Use a recent browser with WebAssembly, camera access, canvas and service worker support. Offline storage and browser permissions vary, particularly on mobile or in private mode.

