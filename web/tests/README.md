# Stage 3.1 | Reproduce the golden tests

From the web directory, serve the static files on loopback with `python -m http.server 8000 --bind 127.0.0.1` and visit [the test page](http://127.0.0.1:8000/tests/). This command is a local file preview only. The tests use no backend logic, webcam, CDN, saved profiles, session logs or CSVs. Opening the HTML directly as a file can block module imports.

- Run `node tests/run.mjs` with Node 22.14 or newer for the 30 non-canvas groups. Exit code is nonzero on mismatch.
- The browser adds one test using two colored pixels, a real canvas and spy detectors. It checks the exact input orientation, task selection and increasing millisecond timestamps. It does not load MediaPipe or verify model predictions.
- To regenerate the supplied golden.json, use Python 3.10+ with NumPy and run `python tests/generate.py ../python`. Substitute the folder containing the three original scripts on another machine. The generator reads only posture_v3.py, app4.py and app5.py. It compiles their original computation definitions with the Python AST, skips desktop initialization and intercepts profile writes in memory. Run with trusted source files only.
- Inputs are synthetic pixel coordinates normalized to an 800 Ã— 600 frame, symbolic frame sequences, timed EAR samples and synthetic metric series for fitting. Numeric comparisons allow absolute error â‰¤ 1e-9. Labels, counters, events and array structure are compared directly. The page prints mismatch paths with expected and actual values.

## Integration notes

The six requested modules live in js/core alongside monitor.js, which coordinates the state. Create a Monitor with a view and optional thresholds. Call frame(pose, face, width, height, now) once per decoded frame or process(metrics, ear, now) with precomputed inputs. Pass null for missing data. Use recalibrate(now) while live. Read samples and summary() at stop. PersonalSetup.update(metrics, now) drives guided fitting. fitProfile accepts already-smoothed straight and deviation rows. A creation timestamp belongs to the future persistence layer.

All temporal operations accept caller-supplied seconds on one increasing clock. Stateless geometry and math functions need no clock. The js/inference.js adapter takes an injected canvas, initialized VIDEO detectors and start time. Its returned function accepts source, view and now. Pass the resulting pose, face, w and h to Monitor.frame using the same now. Only the adapter converts to milliseconds.

## Verification scope

The tests compare Python and JS computation from landmarks onward. The Python generator asserts that app4 and app5 agree on shared monitor outputs and fitted thresholds. It also records app5 gauge loads and live stats. The suite exercises profile fitting directly. The golden suite omits the full UI, camera acquisition and live model accuracy. Separate browser checks cover guided interactions.


## Guided evaluation fixtures

The browser runs 31 groups including the original 18. The new cases replay the two seeded Python shuffles through injected swaps, calibration failure and recovery, cue timing, valid and lost frames, binary scoring, per-state percentages, exact CSV text, eye flashes, response boundaries, double and extra events, an omitted count and subject suffixes. The generator uses a fixed synthetic date and captures app5 report output in memory. Both views use unmodified app5.py timing for valid and all-lost recordings. Front recording begins at 3 s. Side remains in preparation at 3 s and begins recording at 5 s. The suite verifies production defaults without passing a duration into the JS constructor.

For the local preview run `node preview.mjs 8031` and open http://127.0.0.1:8031/tests/. No third-party packages are required for the static preview.
