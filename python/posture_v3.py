import os
os.environ["GLOG_minloglevel"] = "2"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import time, math, csv
from collections import deque
import numpy as np
import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

POSE_MODEL = "models/pose_landmarker_lite.task"
FACE_MODEL = "models/face_landmarker.task"

# ---- pose landmark indices ----
NOSE, L_EAR, R_EAR, L_SH, R_SH = 0, 7, 8, 11, 12
# ---- face mesh indices for EAR: [corner, top1, top2, corner, bottom2, bottom1] ----
R_EYE = [33, 160, 158, 133, 153, 144]
L_EYE = [362, 385, 387, 263, 373, 380]

# ---- posture thresholds (tuned on session S1) ----
SHOULDER_TILT_DEG = 4.0   # degrees change in shoulder line vs baseline
HEAD_TILT_DEG = 4.0       # degrees change in ear line vs baseline
LEAN_RATIO = 1.08         # ear distance grew by 8% -> leaning in
SLOUCH_RATIO = 0.87       # nose-to-shoulder gap shrank by 13% -> slouching
WARN_AFTER_SEC = 3        # bad state must last this long before a warning
GOOD_GRACE_SEC = 1.0      # must be good this long before a bad state clears
SMOOTH_FRAMES = 8
CALIB_SECONDS = 4

# ---- eye thresholds ----
BLINK_RATIO = 0.70        # closed when EAR < 70% of your open-eye EAR
MIN_CLOSED_FRAMES = 2     # ignore 1-frame noise
MAX_CLOSED_FRAMES = 20    # longer than this = eyes held shut, not a blink
BLINK_COOLDOWN_SEC = 0.3  # a real blink cannot repeat faster than this
EYE_WINDOW_SEC = 60       # blink rate window (use 20 for a quick test)
LOW_BLINK_RATE = 10       # blinks per minute below this = eye-strain warning
BREAK_EVERY_SEC = 20 * 60 # 20-20-20 rule (use 30 for a quick test)
BREAK_SHOW_SEC = 20

LOG_FILE = "session_log.csv"


def dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def angle_deg(p1, p2):
    """Angle of the line between two points, always read left -> right."""
    if p1[0] > p2[0]:
        p1, p2 = p2, p1
    return math.degrees(math.atan2(p2[1] - p1[1], p2[0] - p1[0]))


def eye_aspect_ratio(pts):
    p1, p2, p3, p4, p5, p6 = pts
    return (dist(p2, p6) + dist(p3, p5)) / (2.0 * dist(p1, p4) + 1e-6)


def get_ear(face_lm, w, h):
    P = lambda i: (face_lm[i].x * w, face_lm[i].y * h)
    r = eye_aspect_ratio([P(i) for i in R_EYE])
    l = eye_aspect_ratio([P(i) for i in L_EYE])
    return (r + l) / 2.0


class BlinkDetector:
    """Counts a blink when the eye closes for a few frames and reopens."""

    def __init__(self):
        self.closed = 0
        self.last_blink = -1.0

    def update(self, ear, open_ear, now=None):
        """Returns True on the frame where a blink finishes."""
        if now is None:
            now = time.time()
        if ear is None:
            self.closed = 0
            return False
        if ear < BLINK_RATIO * open_ear:
            self.closed += 1
            return False
        blink = (MIN_CLOSED_FRAMES <= self.closed <= MAX_CLOSED_FRAMES
                 and now - self.last_blink > BLINK_COOLDOWN_SEC)
        if blink:
            self.last_blink = now
        self.closed = 0
        return blink


def get_metrics(lm, w, h):
    """Turn pose landmarks into numbers. Returns None if body not visible."""
    for i in (NOSE, L_EAR, R_EAR, L_SH, R_SH):
        if lm[i].visibility < 0.5:
            return None
    P = lambda i: (lm[i].x * w, lm[i].y * h)
    ls, rs, le, re, nose = P(L_SH), P(R_SH), P(L_EAR), P(R_EAR), P(NOSE)
    shoulder_width = dist(ls, rs)
    ear_dist = dist(le, re)
    if shoulder_width < 1 or ear_dist < 1:
        return None
    mid_y = (ls[1] + rs[1]) / 2
    return {
        "shoulder_tilt": angle_deg(ls, rs),
        "head_tilt": angle_deg(le, re),
        "lean": ear_dist / w,                          # grows when you move closer
        "slouch": (mid_y - nose[1]) / shoulder_width,  # shrinks when head sinks
        "sh_ratio": shoulder_width / ear_dist,         # logged only, not used for warnings
    }


def average(metrics_list):
    keys = metrics_list[0].keys()
    return {k: sum(m[k] for m in metrics_list) / len(metrics_list) for k in keys}


def classify(m, b):
    """Compare current metrics with the baseline. Returns list of issues."""
    issues = []
    lean = m["lean"] / b["lean"] if b["lean"] > 0 else 1.0
    slouch = m["slouch"] / b["slouch"] if b["slouch"] > 0 else 1.0
    # lean-in is checked first so it is not mislabelled as slouching
    if lean > LEAN_RATIO:
        issues.append("Leaning in")
    elif slouch < SLOUCH_RATIO:
        issues.append("Slouching")
    if abs(m["shoulder_tilt"] - b["shoulder_tilt"]) > SHOULDER_TILT_DEG:
        issues.append("Shoulder tilt")
    if abs(m["head_tilt"] - b["head_tilt"]) > HEAD_TILT_DEG:
        issues.append("Head tilt")
    return issues


def put(frame, text, y, color=(255, 255, 255), scale=0.6):
    cv2.putText(frame, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2)


def main():
    pose = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=POSE_MODEL),
        running_mode=vision.RunningMode.VIDEO))
    face = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=FACE_MODEL),
        running_mode=vision.RunningMode.VIDEO, num_faces=1))

    cap = cv2.VideoCapture(0)
    t0 = time.time()
    last_ts = -1
    prev_t = t0
    fps = 0.0

    recent = deque(maxlen=SMOOTH_FRAMES)
    baseline = None
    baseline_ear = None
    calib_start = None
    calib_samples, calib_ears = [], []
    bad_since = None
    good_since = None
    last_issues = []

    blink_det = BlinkDetector()
    blink_times = deque()
    monitor_start = None
    last_break = None
    break_until = 0

    good_sec = bad_sec = 0.0
    posture_warnings = eye_warnings = total_blinks = 0
    prev_posture_warn = prev_eye_warn = False
    last_log = 0

    log_f = open(LOG_FILE, "w", newline="")
    log = csv.writer(log_f)
    log.writerow(["time_s", "posture_status", "issues", "ear", "blinks_last_min"])

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Camera not found")
            break
        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        now = time.time()
        dt = now - prev_t
        prev_t = now
        if dt > 0:
            fps = 0.9 * fps + 0.1 * (1.0 / dt)

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ts = max(int((now - t0) * 1000), last_ts + 1)
        last_ts = ts
        pose_res = pose.detect_for_video(img, ts)
        face_res = face.detect_for_video(img, ts)

        # ---------- pose metrics ----------
        metrics = None
        if pose_res.pose_landmarks:
            lm = pose_res.pose_landmarks[0]
            metrics = get_metrics(lm, w, h)
            for i in (NOSE, L_EAR, R_EAR, L_SH, R_SH):
                cv2.circle(frame, (int(lm[i].x * w), int(lm[i].y * h)), 5, (0, 255, 0), -1)
            cv2.line(frame, (int(lm[L_SH].x * w), int(lm[L_SH].y * h)),
                     (int(lm[R_SH].x * w), int(lm[R_SH].y * h)), (0, 255, 0), 2)

        # ---------- eye metric ----------
        ear_val = None
        if face_res.face_landmarks:
            fl = face_res.face_landmarks[0]
            ear_val = get_ear(fl, w, h)
            for i in R_EYE + L_EYE:
                cv2.circle(frame, (int(fl[i].x * w), int(fl[i].y * h)), 2, (255, 200, 0), -1)

        status, issues = "NO_BODY", []
        posture_warn_now = False
        eye_warn_now = False
        rate = 0

        # ---------- calibration ----------
        if calib_start is not None:
            left = CALIB_SECONDS - (now - calib_start)
            if metrics is not None:
                calib_samples.append(metrics)
            if ear_val is not None:
                calib_ears.append(ear_val)
            put(frame, f"CALIBRATING - sit straight, eyes open: {max(left, 0):.1f}s", 30, (0, 255, 255))
            if left <= 0:
                if calib_samples and calib_ears:
                    baseline = average(calib_samples)
                    baseline_ear = float(np.percentile(calib_ears, 80))  # open-eye level
                    monitor_start = now
                    last_break = now
                    blink_times.clear()
                    recent.clear()
                    blink_det = BlinkDetector()
                    print("Baseline saved:", {k: round(v, 3) for k, v in baseline.items()},
                          "| open-eye EAR:", round(baseline_ear, 3))
                else:
                    print("Calibration failed: face/body not visible. Try again.")
                calib_start = None
            status = "CALIBRATING"

        elif baseline is None or baseline_ear is None:
            put(frame, "Sit straight, then press C to calibrate", 30, (0, 255, 255))

        else:
            smooth = None

            # ----- posture -----
            if metrics is None:
                recent.clear()
                bad_since = good_since = None
                put(frame, "Move back: face and both shoulders must be visible", 30, (0, 165, 255))
            else:
                recent.append(metrics)
                smooth = average(list(recent))
                issues = classify(smooth, baseline)

                if issues:
                    good_since = None
                    last_issues = issues
                    if bad_since is None:
                        bad_since = now
                else:
                    if good_since is None:
                        good_since = now
                    if bad_since is not None and now - good_since >= GOOD_GRACE_SEC:
                        bad_since = None

                if bad_since is not None and now - bad_since >= WARN_AFTER_SEC:
                    posture_warn_now = True
                    status = "BAD"
                    put(frame, "WARNING: " + ", ".join(last_issues), 30, (0, 0, 255), 0.8)
                    bad_sec += dt
                elif bad_since is not None:
                    status = "CHECKING"
                    put(frame, "Checking: " + ", ".join(last_issues), 30, (0, 165, 255))
                else:
                    status = "GOOD"
                    put(frame, "Posture: GOOD", 30, (0, 255, 0), 0.8)
                    good_sec += dt

            # ----- blinks -----
            if blink_det.update(ear_val, baseline_ear, now):
                blink_times.append(now)
                total_blinks += 1
            while blink_times and now - blink_times[0] > EYE_WINDOW_SEC:
                blink_times.popleft()

            elapsed = now - monitor_start
            rate = len(blink_times) * 60.0 / EYE_WINDOW_SEC
            if elapsed >= EYE_WINDOW_SEC:
                if rate < LOW_BLINK_RATE:
                    eye_warn_now = True
                    put(frame, f"EYE STRAIN: low blink rate ({rate:.0f}/min) - rest your eyes", 60, (0, 0, 255), 0.7)
                else:
                    put(frame, f"Eyes OK: {rate:.0f} blinks/min", 60, (0, 255, 0), 0.7)
            else:
                put(frame, f"Measuring blink rate... {int(EYE_WINDOW_SEC - elapsed)}s", 60, (0, 255, 255), 0.7)

            # ----- 20-20-20 break -----
            if now - last_break >= BREAK_EVERY_SEC:
                break_until = now + BREAK_SHOW_SEC
                last_break = now
            if now < break_until:
                put(frame, f"BREAK: look 20 feet away for {int(break_until - now)}s", 90, (255, 0, 255), 0.8)

            # ----- debug numbers on screen -----
            if smooth is not None:
                put(frame, f"shoulder tilt diff: {smooth['shoulder_tilt'] - baseline['shoulder_tilt']:+.1f} (>{SHOULDER_TILT_DEG})   head tilt diff: {smooth['head_tilt'] - baseline['head_tilt']:+.1f} (>{HEAD_TILT_DEG})", h - 75, scale=0.45)
                put(frame, f"lean: {smooth['lean'] / baseline['lean']:.2f} (>{LEAN_RATIO})   slouch: {smooth['slouch'] / baseline['slouch']:.2f} (<{SLOUCH_RATIO})", h - 55, scale=0.5)
            if ear_val is not None:
                put(frame, f"EAR: {ear_val:.2f} (blink below {BLINK_RATIO * baseline_ear:.2f})   blinks total: {total_blinks}", h - 35, scale=0.5)
            put(frame, f"FPS: {fps:.0f}", h - 15, scale=0.5)

            # count each warning once, when it starts
            if posture_warn_now and not prev_posture_warn:
                posture_warnings += 1
            if eye_warn_now and not prev_eye_warn:
                eye_warnings += 1
            prev_posture_warn, prev_eye_warn = posture_warn_now, eye_warn_now

            # log one row per second (numbers only, no images)
            if now - last_log >= 1.0:
                last_log = now
                log.writerow([round(now - t0, 1), status, "+".join(issues),
                              round(ear_val, 3) if ear_val else "", round(rate, 1)])

        cv2.imshow("Posture + Eye Monitor  [C = calibrate, Q = quit]", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("c"):
            calib_start = time.time()
            calib_samples, calib_ears = [], []
            baseline = baseline_ear = None
            bad_since = good_since = None

    cap.release()
    cv2.destroyAllWindows()
    log_f.close()

    total = good_sec + bad_sec
    print("\n===== SESSION SUMMARY =====")
    print(f"Monitored time (posture visible): {total:.0f} s")
    if total > 0:
        print(f"Good posture: {100 * good_sec / total:.0f}%")
    print(f"Posture warnings: {posture_warnings}")
    print(f"Total blinks: {total_blinks}")
    print(f"Eye-strain warnings: {eye_warnings}")
    print(f"Log saved to {LOG_FILE}")


if __name__ == "__main__":
    main()
