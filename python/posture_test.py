import os
os.environ["GLOG_minloglevel"] = "2"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import time, csv, random, datetime
from collections import deque
import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from posture_v3 import POSE_MODEL, SMOOTH_FRAMES, CALIB_SECONDS, get_metrics, average, classify

STATES = [
    ("Straight", "Sit straight and relaxed", None),
    ("Slouch", "SLOUCH: let your head sink toward your shoulders", "Slouching"),
    ("Lean in", "LEAN IN: move your face close to the screen", "Leaning in"),
    ("Head tilt", "TILT your head sideways (ear toward shoulder)", "Head tilt"),
    ("Shoulder tilt", "RAISE one shoulder", "Shoulder tilt"),
]
ROUNDS = 2
GET_READY = 3.0
HOLD = 6.0
ISSUE_NAMES = ["Slouching", "Leaning in", "Head tilt", "Shoulder tilt"]
KEYS = ["shoulder_tilt", "head_tilt", "lean", "slouch", "sh_ratio"]
FRAMES_FILE = "posture_test_frames.csv"
SUMMARY_FILE = "posture_test_summary.csv"
NEXT_LINES = ""


def put(frame, text, y, color=(255, 255, 255), scale=0.65):
    cv2.putText(frame, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2)


def pct(n, d):
    return 100.0 * n / d if d else 0.0


def report(rows, subject, lost):
    print("\n===== POSTURE TEST RESULTS =====")
    print(f"Subject: {subject} | frames evaluated: {len(rows)} | frames lost (body not visible): {lost}\n")
    print("Share of frames (%) where each label was reported (a frame can show more than one):")
    print(f"{'true state':15s}{'frames':>7s}{'Good':>8s}" + "".join(f"{n:>15s}" for n in ISSUE_NAMES))
    for name, _, _ in STATES:
        sub = [r for r in rows if r["state"] == name]
        n = len(sub)
        good = sum(1 for r in sub if not r["issues"])
        line = f"{name:15s}{n:7d}{pct(good, n):8.0f}"
        for lab in ISSUE_NAMES:
            line += f"{pct(sum(1 for r in sub if lab in r['issues']), n):15.0f}"
        print(line)

    tp = sum(1 for r in rows if r["expected"] and r["issues"])
    fp = sum(1 for r in rows if not r["expected"] and r["issues"])
    fn = sum(1 for r in rows if r["expected"] and not r["issues"])
    tn = sum(1 for r in rows if not r["expected"] and not r["issues"])
    total = tp + fp + fn + tn
    acc = (tp + tn) / total if total else 0
    prec = tp / (tp + fp) if (tp + fp) else 0
    rec = tp / (tp + fn) if (tp + fn) else 0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0
    print("\nGood vs Bad posture (any warning counts as bad):")
    print(f"TP={tp}  FP={fp}  FN={fn}  TN={tn}")
    print(f"Accuracy={acc:.2f}  Precision={prec:.2f}  Recall={rec:.2f}  F1={f1:.2f}")

    new = not os.path.exists(FRAMES_FILE)
    with open(FRAMES_FILE, "a", newline="") as f:
        wr = csv.writer(f)
        if new:
            wr.writerow(["subject", "state"] + KEYS + ["b_" + k for k in KEYS] + ["issues"])
        for r in rows:
            wr.writerow([subject, r["state"]]
                        + [round(r["smooth"][k], 4) for k in KEYS]
                        + [round(r["baseline"][k], 4) for k in KEYS]
                        + ["+".join(r["issues"])])
    new = not os.path.exists(SUMMARY_FILE)
    with open(SUMMARY_FILE, "a", newline="") as f:
        wr = csv.writer(f)
        if new:
            wr.writerow(["date", "subject", "frames", "accuracy", "precision", "recall", "f1"])
        wr.writerow([datetime.datetime.now().strftime("%Y-%m-%d %H:%M"), subject, total,
                     round(acc, 3), round(prec, 3), round(rec, 3), round(f1, 3)])
    print(f"\nSaved to {FRAMES_FILE} and {SUMMARY_FILE}")


def main():
    subject = input("Subject name or ID (e.g. S1): ").strip() or "S?"

    trials = []
    for _ in range(ROUNDS):
        order = STATES[:]
        random.shuffle(order)
        trials += order

    pose = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=POSE_MODEL),
        running_mode=vision.RunningMode.VIDEO))
    cap = cv2.VideoCapture(0)

    t0, last_ts = time.time(), -1
    phase, phase_start = "WAIT", 0.0
    recent = deque(maxlen=SMOOTH_FRAMES)
    calib, baseline = [], None
    ti, trial_start = 0, 0.0
    rows, lost = [], 0
    aborted = False

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Camera not found")
            aborted = True
            break
        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        now = time.time()

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ts = max(int((now - t0) * 1000), last_ts + 1)
        last_ts = ts
        res = pose.detect_for_video(img, ts)

        metrics = None
        if res.pose_landmarks:
            lm = res.pose_landmarks[0]
            metrics = get_metrics(lm, w, h)
            for i in (0, 7, 8, 11, 12):
                cv2.circle(frame, (int(lm[i].x * w), int(lm[i].y * h)), 5, (0, 255, 0), -1)
        smooth = None
        if metrics is not None:
            recent.append(metrics)
            smooth = average(list(recent))
        else:
            recent.clear()

        t = now - phase_start

        if phase == "WAIT":
            put(frame, f"Subject {subject}. Both shoulders and face must be visible.", 30, (0, 255, 255))
            put(frame, "Press SPACE to start (Q = quit)", 60, (0, 255, 255))

        elif phase == "CALIB":
            if metrics is not None:
                calib.append(metrics)
            put(frame, f"Calibrating - sit STRAIGHT and still: {max(CALIB_SECONDS - t, 0):.1f}s", 30, (0, 255, 255))
            if t >= CALIB_SECONDS:
                if len(calib) < 20:
                    print("Body not visible during calibration. Restart.")
                    aborted = True
                    break
                baseline = average(calib)
                phase, ti, trial_start = "TRIAL", 0, now
                recent.clear()

        elif phase == "TRIAL":
            name, instr, expected = trials[ti]
            tt = now - trial_start
            put(frame, f"Trial {ti + 1}/{len(trials)}", h - 15, (255, 255, 255), 0.5)
            if tt < GET_READY:
                put(frame, f"GET READY ({GET_READY - tt:.0f}s): {instr}", 30, (0, 165, 255), 0.6)
            elif tt < GET_READY + HOLD:
                put(frame, f"RECORDING - hold: {instr}  [{GET_READY + HOLD - tt:.0f}s]", 30, (0, 0, 255), 0.6)
                if smooth is not None:
                    issues = [i for i in classify(smooth, baseline) if i != "Rounded shoulders"]
                    rows.append({"state": name, "expected": expected, "issues": issues,
                                 "smooth": smooth, "baseline": baseline})
                    put(frame, "System says: " + (", ".join(issues) if issues else "GOOD"), 60,
                        (0, 0, 255) if issues else (0, 255, 0))
                else:
                    lost += 1
                    put(frame, "Body not visible!", 60, (0, 165, 255))
            else:
                ti += 1
                trial_start = now
                recent.clear()
                if ti >= len(trials):
                    phase = "DONE"
                    break

        cv2.imshow("Posture test", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            aborted = True
            break
        if key == ord(" ") and phase == "WAIT":
            phase, phase_start = "CALIB", time.time()

    cap.release()
    cv2.destroyAllWindows()
    if aborted or phase != "DONE":
        print("Test not completed.")
        return
    report(rows, subject, lost)


if __name__ == "__main__":
    main()
