import os
os.environ["GLOG_minloglevel"] = "2"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
BASE = os.path.dirname(os.path.abspath(__file__))
os.chdir(BASE)

import sys, time, csv, json, random, subprocess, datetime, math
from collections import deque
import numpy as np
import cv2
import tkinter as tk
from PIL import Image, ImageTk
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from posture_v3 import (
    POSE_MODEL, FACE_MODEL, NOSE, L_EAR, R_EAR, L_SH, R_SH, R_EYE, L_EYE,
    SMOOTH_FRAMES, CALIB_SECONDS, WARN_AFTER_SEC, GOOD_GRACE_SEC,
    EYE_WINDOW_SEC, LOW_BLINK_RATE, BREAK_EVERY_SEC, BREAK_SHOW_SEC,
    LEAN_RATIO, SLOUCH_RATIO, SHOULDER_TILT_DEG, HEAD_TILT_DEG,
    get_metrics, get_ear, average, BlinkDetector,
)

READY_SEC = 3.0
COLORS = {"good": "#1b8a3a", "check": "#d98c00", "bad": "#c62828", "info": "#37474f", "break": "#7b1fa2"}
BG = "#eceff1"

# =====================================================================
# Settings
# =====================================================================
# ---- thresholds: defaults and personal profiles (one profile per view) ----
DEFAULT_THR = {"lean": LEAN_RATIO, "slouch": SLOUCH_RATIO,
               "shoulder": SHOULDER_TILT_DEG, "head": HEAD_TILT_DEG}
# Side-view defaults are starting guesses (not tuned): angle = degrees the ear-shoulder
# angle drops below your baseline, nose = rise of the nose-drop ratio above your baseline.
DEFAULT_SIDE_THR = {"angle": 10.0, "nose": 0.07}
PROFILE_FILES = {"front": "profile.json", "side": "profile_side.json"}
PROFILE_FRACTION = 0.4     # threshold sits 40% of the way from "straight" toward "your bad posture"
SEPARATION_MARGIN = {"lean": 0.02, "slouch": 0.03, "shoulder": 1.0, "head": 1.0,
                     "angle": 3.0, "nose": 0.03}
MIN_STEP = {"lean": 0.02, "slouch": 0.02, "shoulder": 0.5, "head": 0.5,
            "angle": 2.0, "nose": 0.02}

SIDE_LABEL = "Forward head / slouching"
SIDE_LEAD_SEC = 5.0   # side view: longer lead-in so you can read the instruction, then face forward
EAR_IDX = (L_EAR, R_EAR)
SH_IDX = (L_SH, R_SH)

# ---- customize (personal setup) settings ----
C_STRAIGHT = 6.0
C_READY = 3.0
C_HOLD = 5.0
CUSTOM_STEPS = [
    ("Slouch", "slouch", "SLOUCH the way you naturally do when tired (typical, not extreme)"),
    ("Lean in", "lean", "LEAN IN to the screen, like reading small text (typical, not extreme)"),
    ("Head tilt", "head", "TILT your head sideways, ear toward shoulder (typical amount)"),
    ("Shoulder tilt", "shoulder", "RAISE one shoulder (typical amount)"),
]
SIDE_STEPS = [
    ("Forward head", "fhead", "PUSH your chin and head FORWARD (typical, not extreme)"),
    ("Slouch", "slouch", "ROUND your back and sink down (typical, not extreme)"),
]

# ---- posture test settings ----
P_STATES = [
    ("Straight", "Sit straight and relaxed", None),
    ("Slouch", "SLOUCH: let your head sink toward your shoulders", "Slouching"),
    ("Lean in", "LEAN IN: move your face close to the screen", "Leaning in"),
    ("Head tilt", "TILT your head sideways (ear toward shoulder)", "Head tilt"),
    ("Shoulder tilt", "RAISE one shoulder", "Shoulder tilt"),
]
SIDE_STATES = [
    ("Straight", "Sit straight and relaxed", None),
    ("Forward head", "FORWARD HEAD: push your chin and head forward", SIDE_LABEL),
    ("Slouch", "SLOUCH: round your back and sink down", SIDE_LABEL),
]
P_ROUNDS = 2
P_GET_READY = 3.0
P_HOLD = 6.0
ISSUE_NAMES = ["Slouching", "Leaning in", "Head tilt", "Shoulder tilt"]
FEAT_KEYS = ["shoulder_tilt", "head_tilt", "lean", "slouch", "sh_ratio"]
SIDE_FEAT_KEYS = ["angle", "nose"]
FRAMES_FILE = "posture_test_frames.csv"
SUMMARY_FILE = "posture_test_summary.csv"
SIDE_FRAMES_FILE = "posture_test_frames_side.csv"
SIDE_SUMMARY_FILE = "posture_test_summary_side.csv"

# ---- eye test settings (front view only) ----
N_PROMPTS = 10
LEAD_SEC = 2.0
PROMPT_GAP = 3.0
RESP_WINDOW = 2.0
STARE_SEC = 20
NATURAL_SEC = 30
EYE_RESULT_FILE = "eye_test_results.csv"


def base_info():
    return {"message": "", "level": "info", "eye_msg": "", "eye_level": "info", "break_msg": "",
            "new_pw": False, "new_ew": False, "rate": None, "overlay": "", "stats": None, "done": False, "beep": False}


def pct(n, d):
    return 100.0 * n / d if d else 0.0


# =====================================================================
# Posture rules for the two views
# =====================================================================
def classify_with(m, b, thr):
    """FRONT view: compare current metrics with the baseline using the given thresholds."""
    issues = []
    lean = m["lean"] / b["lean"] if b["lean"] > 0 else 1.0
    slouch = m["slouch"] / b["slouch"] if b["slouch"] > 0 else 1.0
    if lean > thr["lean"]:                       # lean-in first so it is not labelled slouching
        issues.append("Leaning in")
    elif slouch < thr["slouch"]:
        issues.append("Slouching")
    if abs(m["shoulder_tilt"] - b["shoulder_tilt"]) > thr["shoulder"]:
        issues.append("Shoulder tilt")
    if abs(m["head_tilt"] - b["head_tilt"]) > thr["head"]:
        issues.append("Head tilt")
    return issues


def rel_features(m, b):
    return {"lean": m["lean"] / b["lean"], "slouch": m["slouch"] / b["slouch"],
            "shoulder": abs(m["shoulder_tilt"] - b["shoulder_tilt"]),
            "head": abs(m["head_tilt"] - b["head_tilt"])}


def side_metrics(lm, w, h, side=None, direction=None):
    """SIDE view: numbers from the ear and shoulder on the body side nearest the camera.
    angle = angle of the ear-shoulder line above horizontal (smaller = head further forward / sunk)
    nose  = (nose - ear height) / ear-shoulder distance (bigger = head tipped down)
    Returns (metrics, points, (side, direction)) or (None, None, None)."""
    if side is None:
        vis = [(lm[EAR_IDX[i]].visibility + lm[SH_IDX[i]].visibility) / 2 for i in (0, 1)]
        side = 0 if vis[0] >= vis[1] else 1
    ear, sho = lm[EAR_IDX[side]], lm[SH_IDX[side]]
    if ear.visibility < 0.5 or sho.visibility < 0.5:
        return None, None, None
    e = (ear.x * w, ear.y * h)
    s = (sho.x * w, sho.y * h)
    n = (lm[NOSE].x * w, lm[NOSE].y * h)
    if direction is None:
        direction = 1.0 if n[0] > e[0] else -1.0     # +1 = person faces right in the image
    fwd = (e[0] - s[0]) * direction                  # ear ahead of shoulder (+ = forward head)
    up = s[1] - e[1]                                 # ear above shoulder
    d = math.hypot(fwd, up)
    if d < 1 or up <= 0:
        return None, None, None
    metrics = {"angle": math.degrees(math.atan2(up, fwd)), "nose": (n[1] - e[1]) / d}
    return metrics, {"ear": e, "shoulder": s, "nose": n}, (side, direction)


def rel_side(m, b):
    return {"angle": b["angle"] - m["angle"], "nose": m["nose"] - b["nose"]}


def classify_side(m, b, thr):
    r = rel_side(m, b)
    if r["angle"] > thr["angle"] or r["nose"] > thr["nose"]:
        return [SIDE_LABEL]
    return []


VIEW_CFG = {
    "front": dict(states=P_STATES, labels=ISSUE_NAMES, short=[n[:9] for n in ISSUE_NAMES],
                  keys=FEAT_KEYS, frames=FRAMES_FILE, summary=SUMMARY_FILE,
                  default=DEFAULT_THR, classify=classify_with),
    "side": dict(states=SIDE_STATES, labels=[SIDE_LABEL], short=["Fwd/slouch"],
                 keys=SIDE_FEAT_KEYS, frames=SIDE_FRAMES_FILE, summary=SIDE_SUMMARY_FILE,
                 default=DEFAULT_SIDE_THR, classify=classify_side),
}


def load_profile(view):
    default = VIEW_CFG[view]["default"]
    try:
        with open(PROFILE_FILES[view]) as f:
            d = json.load(f)
        thr = {k: float(d["thresholds"][k]) for k in default}
        return thr, d
    except Exception:
        return dict(default), None


def lead(view, default):
    return SIDE_LEAD_SEC if view == "side" else default


def view_hint(view):
    if view == "side":
        return "Side view: camera beside you, ear and shoulder in view. Then look straight ahead, NOT at the camera."
    return "Front view: face and both shoulders in view."


# =====================================================================
# Shared detector: runs the pre-trained MediaPipe models on a frame
# =====================================================================
class Detector:
    def __init__(self):
        self.pose = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=POSE_MODEL),
            running_mode=vision.RunningMode.VIDEO))
        self.face = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=FACE_MODEL),
            running_mode=vision.RunningMode.VIDEO, num_faces=1))
        self.t0 = time.time()
        self.last_ts = -1

    def _image(self, frame, now):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ts = max(int((now - self.t0) * 1000), self.last_ts + 1)
        self.last_ts = ts
        return img, ts

    def run(self, frame, now, need_pose=True, need_face=True):
        """FRONT view."""
        h, w = frame.shape[:2]
        img, ts = self._image(frame, now)
        metrics, ear_val = None, None
        if need_pose:
            pr = self.pose.detect_for_video(img, ts)
            if pr.pose_landmarks:
                lm = pr.pose_landmarks[0]
                metrics = get_metrics(lm, w, h)
                for i in (NOSE, L_EAR, R_EAR, L_SH, R_SH):
                    cv2.circle(frame, (int(lm[i].x * w), int(lm[i].y * h)), 5, (0, 255, 0), -1)
                cv2.line(frame, (int(lm[L_SH].x * w), int(lm[L_SH].y * h)),
                         (int(lm[R_SH].x * w), int(lm[R_SH].y * h)), (0, 255, 0), 2)
        if need_face:
            fr = self.face.detect_for_video(img, ts)
            if fr.face_landmarks:
                fl = fr.face_landmarks[0]
                ear_val = get_ear(fl, w, h)
                for i in R_EYE + L_EYE:
                    cv2.circle(frame, (int(fl[i].x * w), int(fl[i].y * h)), 2, (255, 200, 0), -1)
        return metrics, ear_val

    def run_side(self, frame, now, lock):
        """SIDE view (pose model only). lock = (side, direction) once known, else None."""
        h, w = frame.shape[:2]
        img, ts = self._image(frame, now)
        pr = self.pose.detect_for_video(img, ts)
        metrics, new_lock = None, None
        if pr.pose_landmarks:
            side, direction = lock if lock else (None, None)
            m, pts, lk = side_metrics(pr.pose_landmarks[0], w, h, side, direction)
            if m is not None:
                metrics, new_lock = m, lk
                for p in pts.values():
                    cv2.circle(frame, (int(p[0]), int(p[1])), 6, (0, 255, 0), -1)
                cv2.line(frame, (int(pts["ear"][0]), int(pts["ear"][1])),
                         (int(pts["shoulder"][0]), int(pts["shoulder"][1])), (0, 255, 0), 2)
        return metrics, new_lock


# =====================================================================
# Live monitor (front or side)
# =====================================================================
class Monitor:
    mode = "monitor"

    def __init__(self, thr, personal, view):
        self.thr = thr
        self.personal = personal
        self.view = view
        self.cfg = VIEW_CFG[view]
        self.lock = None
        self.phase = "READY"
        self.phase_start = None
        self.note = ""
        self.recent = deque(maxlen=SMOOTH_FRAMES)
        self.baseline = None
        self.baseline_ear = None
        self.calib_samples, self.calib_ears = [], []
        self.blink_det = BlinkDetector()
        self.blink_times = deque()
        self.bad_since = self.good_since = None
        self.last_issues = []
        self.monitor_start = self.live_start = self.last_time = self.last_break = None
        self.break_until = 0.0
        self.breaks = 0
        self.good_sec = self.bad_sec = 0.0
        self.posture_warnings = self.eye_warnings = self.total_blinks = 0
        self.prev_pw = self.prev_ew = False
        self.samples = []
        self.last_sample = 0.0
        self.prev_t = None

    def recalibrate(self, now):
        if self.phase == "LIVE":
            self.phase, self.phase_start = "READY", now
            self.baseline = self.baseline_ear = None
            self.lock = None
            self.recent.clear()
            self.bad_since = self.good_since = None

    def process(self, metrics, ear_val, now):
        front = self.view == "front"
        if self.phase_start is None:
            self.phase_start = now
        dt = 0.0 if self.prev_t is None else min(now - self.prev_t, 0.5)
        self.prev_t = now
        info = base_info()

        if self.phase == "READY":
            left = lead(self.view, READY_SEC) - (now - self.phase_start)
            info["message"] = (self.note + " " if self.note else "") + \
                f"Get ready: sit straight. {view_hint(self.view)} ({max(left, 0):.0f}s)"
            if left <= 0:
                self.calib_samples, self.calib_ears = [], []
                self.phase, self.phase_start = "CALIB", now

        elif self.phase == "CALIB":
            left = CALIB_SECONDS - (now - self.phase_start)
            if metrics is not None:
                self.calib_samples.append(metrics)
            if ear_val is not None:
                self.calib_ears.append(ear_val)
            info["message"] = f"Calibrating - hold still ({max(left, 0):.0f}s)"
            if left <= 0:
                enough = len(self.calib_samples) >= 20 and (len(self.calib_ears) >= 20 or not front)
                if enough:
                    self.baseline = average(self.calib_samples)
                    if front:
                        self.baseline_ear = float(np.percentile(self.calib_ears, 80))
                    else:
                        self.baseline_ear = 0.0
                    self.blink_det = BlinkDetector()
                    self.recent.clear()
                    if self.monitor_start is None:
                        self.monitor_start = self.live_start = self.last_break = now
                    self.note = ""
                    self.phase = "LIVE"
                else:
                    self.note = "Calibration failed (body not visible)."
                    self.phase, self.phase_start = "READY", now

        elif self.phase == "LIVE":
            self.last_time = now
            status, issues, pw = "NO_BODY", [], False

            if metrics is None:
                self.recent.clear()
                self.bad_since = self.good_since = None
                info["message"] = ("Move back: face and both shoulders must be visible" if front
                                   else "Side view lost: ear and shoulder must be visible")
                info["level"] = "check"
            else:
                self.recent.append(metrics)
                smooth = average(list(self.recent))
                issues = self.cfg["classify"](smooth, self.baseline, self.thr)
                if issues:
                    self.good_since = None
                    self.last_issues = issues
                    if self.bad_since is None:
                        self.bad_since = now
                else:
                    if self.good_since is None:
                        self.good_since = now
                    if self.bad_since is not None and now - self.good_since >= GOOD_GRACE_SEC:
                        self.bad_since = None
                if self.bad_since is not None and now - self.bad_since >= WARN_AFTER_SEC:
                    pw, status = True, "BAD"
                    info["message"] = "WARNING: " + ", ".join(self.last_issues)
                    info["level"] = "bad"
                    self.bad_sec += dt
                elif self.bad_since is not None:
                    status = "CHECKING"
                    info["message"] = "Checking: " + ", ".join(self.last_issues)
                    info["level"] = "check"
                else:
                    status = "GOOD"
                    info["message"] = "Posture: GOOD"
                    info["level"] = "good"
                    self.good_sec += dt

            rate, ew = None, False
            elapsed = now - self.monitor_start
            if front:
                if self.blink_det.update(ear_val, self.baseline_ear, now):
                    self.blink_times.append(now)
                    self.total_blinks += 1
                while self.blink_times and now - self.blink_times[0] > EYE_WINDOW_SEC:
                    self.blink_times.popleft()
                rate = len(self.blink_times) * 60.0 / min(elapsed, EYE_WINDOW_SEC) if elapsed >= 10 else None
                if elapsed < EYE_WINDOW_SEC:
                    info["eye_msg"] = f"Measuring blink rate... {int(EYE_WINDOW_SEC - elapsed)}s"
                elif rate < LOW_BLINK_RATE:
                    ew = True
                    info["eye_msg"] = f"EYE STRAIN: low blink rate ({rate:.0f}/min) - rest your eyes"
                    info["eye_level"] = "bad"
                else:
                    info["eye_msg"] = f"Eyes OK: {rate:.0f} blinks/min"
                    info["eye_level"] = "good"
            else:
                info["eye_msg"] = "Blink detection is off in Side view"
            info["rate"] = rate

            if now - self.last_break >= BREAK_EVERY_SEC:
                self.break_until = now + BREAK_SHOW_SEC
                self.last_break = now
                self.breaks += 1
            if now < self.break_until:
                info["break_msg"] = f"BREAK: look 20 feet away for {int(self.break_until - now)}s"

            if pw and not self.prev_pw:
                self.posture_warnings += 1
                info["new_pw"] = True
            if ew and not self.prev_ew:
                self.eye_warnings += 1
                info["new_ew"] = True
            self.prev_pw, self.prev_ew = pw, ew
            if now - self.last_sample >= 1.0:
                self.last_sample = now
                self.samples.append([round(now - self.live_start, 1), status, "+".join(issues),
                                     None if rate is None else round(rate, 1),
                                     None if ear_val is None else round(ear_val, 3)])

        thr_txt = "personal profile" if self.personal else "default"
        if front:
            info["stats"] = (f"Posture warnings: {self.posture_warnings}\n"
                             f"Blinks: {self.total_blinks}" +
                             ("" if info["rate"] is None else f"   (rate: {info['rate']:.0f}/min)") +
                             f"\nEye-strain warnings: {self.eye_warnings}\n"
                             f"View: front | Thresholds: {thr_txt}")
        else:
            info["stats"] = (f"Posture warnings: {self.posture_warnings}\n"
                             f"View: side (blink detection off)\nThresholds: {thr_txt}")
        return info

    def summary(self):
        dur = (self.last_time - self.live_start) if (self.live_start and self.last_time) else 0.0
        tot = self.good_sec + self.bad_sec
        front = self.view == "front"
        return {"duration_s": dur, "good_pct": 100.0 * self.good_sec / tot if tot > 0 else 0.0,
                "posture_warnings": self.posture_warnings, "blinks": self.total_blinks,
                "avg_rate": (self.total_blinks * 60.0 / dur) if (front and dur >= 10) else None,
                "eye_warnings": self.eye_warnings, "breaks": self.breaks}


# =====================================================================
# Customize (FRONT): guided personal setup that builds the threshold profile
# =====================================================================
class Customize:
    mode = "custom"
    view = "front"

    def __init__(self):
        self.lock = None
        self.phase = "READY"
        self.phase_start = None
        self.note = ""
        self.recent = deque(maxlen=SMOOTH_FRAMES)
        self.straight = []
        self.data = {key: [] for _, key, _ in CUSTOM_STEPS}
        self.baseline = None
        self.si = 0
        self.step_start = 0.0

    def process(self, metrics, ear_val, now):
        if self.phase_start is None:
            self.phase_start = now
        info = base_info()
        smooth = None
        if metrics is not None:
            self.recent.append(metrics)
            smooth = average(list(self.recent))
        else:
            self.recent.clear()
        t = now - self.phase_start

        if self.phase == "READY":
            left = READY_SEC - t
            info["message"] = (self.note + " " if self.note else "") + \
                f"Personal setup (front). Sit straight, face and both shoulders in view ({max(left, 0):.0f}s)"
            if left <= 0:
                self.straight = []
                self.recent.clear()
                self.phase, self.phase_start = "STRAIGHT", now

        elif self.phase == "STRAIGHT":
            if smooth is not None:
                self.straight.append(smooth)
            info["message"] = f"Step 1/5  Sit STRAIGHT and relaxed, hold still ({max(C_STRAIGHT - t, 0):.0f}s)"
            info["level"] = "good"
            if t >= C_STRAIGHT:
                if len(self.straight) < 40:
                    self.note = "Body not visible long enough."
                    self.phase, self.phase_start = "READY", now
                else:
                    self.baseline = average(self.straight)
                    self.phase, self.si, self.step_start = "STEPS", 0, now
                    self.recent.clear()

        elif self.phase == "STEPS":
            name, key, instr = CUSTOM_STEPS[self.si]
            tt = now - self.step_start
            info["stats"] = f"Personal setup (front)\nStep {self.si + 2} of {len(CUSTOM_STEPS) + 1}: {name}"
            if tt < C_READY:
                info["message"] = f"Step {self.si + 2}/5  GET READY ({C_READY - tt:.0f}s): {instr}"
                info["level"] = "check"
            elif tt < C_READY + C_HOLD:
                info["message"] = f"Step {self.si + 2}/5  RECORDING - hold ({C_READY + C_HOLD - tt:.0f}s): {instr}"
                info["level"] = "bad"
                if smooth is not None:
                    self.data[key].append(smooth)
                else:
                    info["eye_msg"] = "Body not visible!"
                    info["eye_level"] = "check"
            else:
                self.si += 1
                self.step_start = now
                self.recent.clear()
                if self.si >= len(CUSTOM_STEPS):
                    info["done"] = True
        return info

    def save_and_report(self):
        b = self.baseline
        S = [rel_features(m, b) for m in self.straight]
        thr, status, rows = {}, {}, []
        for name, key, _ in CUSTOM_STEPS:
            sv = np.array([f[key] for f in S])
            P = [rel_features(m, b) for m in self.data[key]]
            pv = np.array([f[key] for f in P])
            default = DEFAULT_THR[key]
            t, ok = default, False
            if len(pv) >= 30:
                pm = float(np.median(pv))
                if key == "slouch":
                    edge = float(np.percentile(sv, 5))
                    if pm < edge - SEPARATION_MARGIN[key]:
                        t = min(edge - PROFILE_FRACTION * (edge - pm), edge - MIN_STEP[key])
                        ok = True
                else:
                    edge = float(np.percentile(sv, 95))
                    if pm > edge + SEPARATION_MARGIN[key]:
                        t = max(edge + PROFILE_FRACTION * (pm - edge), edge + MIN_STEP[key])
                        ok = True
                rows.append((name, key, edge, pm, t, default, ok))
            else:
                rows.append((name, key, float("nan"), float("nan"), t, default, False))
            thr[key] = float(t)
            status[key] = "personal" if ok else "default (not separable)"

        with open(PROFILE_FILES["front"], "w") as f:
            json.dump({"created": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"), "view": "front",
                       "fraction": PROFILE_FRACTION, "thresholds": thr, "status": status}, f, indent=2)

        out = ["===== PERSONAL PROFILE (FRONT VIEW) =====",
               f"Straight frames: {len(self.straight)}   |   saved to {PROFILE_FILES['front']}", "",
               f"{'posture':14s}{'straight edge':>14s}{'your posture':>14s}{'threshold':>11s}{'default':>9s}  status"]
        for name, key, edge, pm, t, default, ok in rows:
            e = "   n/a" if edge != edge else f"{edge:.2f}"
            p = "   n/a" if pm != pm else f"{pm:.2f}"
            out.append(f"{name:14s}{e:>14s}{p:>14s}{t:11.2f}{default:9.2f}  {status[key]}")
        out += ["", "Reading the table:",
                "- straight edge = where your normal sitting values end (95th/5th percentile)",
                "- your posture = the median value while you performed that posture",
                "- 'default (not separable)' = your posture looked too much like straight sitting,",
                "  so the default threshold was kept for that posture."]
        return "\n".join(out)


# =====================================================================
# Customize (SIDE): personal profile for the side view
# =====================================================================
class CustomizeSide:
    mode = "custom"
    view = "side"

    def __init__(self):
        self.lock = None
        self.phase = "READY"
        self.phase_start = None
        self.note = ""
        self.recent = deque(maxlen=SMOOTH_FRAMES)
        self.straight = []
        self.data = {key: [] for _, key, _ in SIDE_STEPS}
        self.baseline = None
        self.si = 0
        self.step_start = 0.0
        self.beeped = False

    def process(self, metrics, ear_val, now):
        if self.phase_start is None:
            self.phase_start = now
        info = base_info()
        smooth = None
        if metrics is not None:
            self.recent.append(metrics)
            smooth = average(list(self.recent))
        else:
            self.recent.clear()
        t = now - self.phase_start
        total = len(SIDE_STEPS) + 1

        if self.phase == "READY":
            left = lead("side", READY_SEC) - t
            info["message"] = (self.note + " " if self.note else "") + \
                f"Personal setup (side). Sit straight. {view_hint('side')} ({max(left, 0):.0f}s)"
            if left <= 0:
                self.straight = []
                self.recent.clear()
                self.phase, self.phase_start = "STRAIGHT", now

        elif self.phase == "STRAIGHT":
            if smooth is not None:
                self.straight.append(smooth)
            info["message"] = f"Step 1/{total}  Sit STRAIGHT, look straight ahead, hold still ({max(C_STRAIGHT - t, 0):.0f}s)"
            info["level"] = "good"
            if t >= C_STRAIGHT:
                if len(self.straight) < 40:
                    self.note = "Side view not detected long enough."
                    self.phase, self.phase_start = "READY", now
                else:
                    self.baseline = average(self.straight)
                    self.phase, self.si, self.step_start = "STEPS", 0, now
                    self.recent.clear()

        elif self.phase == "STEPS":
            name, key, instr = SIDE_STEPS[self.si]
            tt = now - self.step_start
            info["stats"] = f"Personal setup (side)\nStep {self.si + 2} of {total}: {name}"
            gr = lead("side", C_READY)
            if tt < gr:
                info["message"] = (f"Step {self.si + 2}/{total}  GET READY ({gr - tt:.0f}s): {instr}. "
                                   f"When you hear the beep, hold it and look straight ahead.")
                info["level"] = "check"
            elif tt < gr + C_HOLD:
                if not self.beeped:
                    self.beeped = True
                    info["beep"] = True
                info["message"] = f"Step {self.si + 2}/{total}  RECORDING - hold ({gr + C_HOLD - tt:.0f}s): {instr}"
                info["level"] = "bad"
                if smooth is not None:
                    self.data[key].append(smooth)
                else:
                    info["eye_msg"] = "Side view lost!"
                    info["eye_level"] = "check"
            else:
                self.si += 1
                self.step_start = now
                self.beeped = False
                self.recent.clear()
                if self.si >= len(SIDE_STEPS):
                    info["done"] = True
        return info

    def save_and_report(self):
        b = self.baseline
        S = [rel_side(m, b) for m in self.straight]
        thr, status, rows = {}, {}, []
        feats = (("angle", "angle drop (deg)"), ("nose", "nose-drop rise"))
        for feat, label in feats:
            sv = np.array([f[feat] for f in S])
            edge = float(np.percentile(sv, 95))
            meds = []
            for _, key, _ in SIDE_STEPS:
                pv = np.array([rel_side(m, b)[feat] for m in self.data[key]])
                meds.append(float(np.median(pv)) if len(pv) >= 30 else float("nan"))
            default = DEFAULT_SIDE_THR[feat]
            t, ok = default, False
            if all(x == x for x in meds):
                pm = min(meds)                      # use the MILDER of the two postures
                if pm > edge + SEPARATION_MARGIN[feat]:
                    t = max(edge + PROFILE_FRACTION * (pm - edge), edge + MIN_STEP[feat])
                    ok = True
            thr[feat] = float(t)
            status[feat] = "personal" if ok else "default (not separable)"
            rows.append((label, edge, meds, t, default, ok))

        with open(PROFILE_FILES["side"], "w") as f:
            json.dump({"created": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"), "view": "side",
                       "fraction": PROFILE_FRACTION, "thresholds": thr, "status": status}, f, indent=2)

        names = [n for n, _, _ in SIDE_STEPS]
        out = ["===== PERSONAL PROFILE (SIDE VIEW) =====",
               f"Straight frames: {len(self.straight)}   |   saved to {PROFILE_FILES['side']}", "",
               f"{'measure':18s}{'straight edge':>14s}" + "".join(f"{n[:12]:>14s}" for n in names)
               + f"{'threshold':>11s}{'default':>9s}  status"]
        for (feat, _), (label, edge, meds, t, default, ok) in zip(feats, rows):
            med_txt = "".join(f"{'n/a' if m != m else f'{m:.2f}':>14s}" for m in meds)
            out.append(f"{label:18s}{edge:14.2f}{med_txt}{t:11.2f}{default:9.2f}  {status[feat]}")
        out += ["", "Reading the table:",
                "- values are CHANGES from your straight baseline (bigger = worse)",
                "- straight edge = where your normal sitting values end (95th percentile)",
                "- the threshold uses the milder of your two recorded postures",
                "- 'default (not separable)' = your posture looked too much like straight sitting,",
                "  so the default threshold was kept for that measure."]
        return "\n".join(out)


# =====================================================================
# Guided posture test (evaluation), front or side
# =====================================================================
class PostureTest:
    mode = "posture"

    def __init__(self, subject, thr, personal, view):
        self.subject = subject
        self.thr = thr
        self.personal = personal
        self.view = view
        self.cfg = VIEW_CFG[view]
        self.lock = None
        self.trials = []
        for _ in range(P_ROUNDS):
            order = self.cfg["states"][:]
            random.shuffle(order)
            self.trials += order
        self.phase = "READY"
        self.phase_start = None
        self.note = ""
        self.recent = deque(maxlen=SMOOTH_FRAMES)
        self.calib = []
        self.baseline = None
        self.ti = 0
        self.trial_start = 0.0
        self.rows = []
        self.lost = 0
        self.beeped = False

    def process(self, metrics, ear_val, now):
        if self.phase_start is None:
            self.phase_start = now
        info = base_info()
        smooth = None
        if metrics is not None:
            self.recent.append(metrics)
            smooth = average(list(self.recent))
        else:
            self.recent.clear()
        t = now - self.phase_start

        if self.phase == "READY":
            left = lead(self.view, READY_SEC) - t
            info["message"] = (self.note + " " if self.note else "") + \
                f"Posture test ({self.subject}, {self.view}). Sit straight. {view_hint(self.view)} ({max(left, 0):.0f}s)"
            if left <= 0:
                self.calib = []
                self.phase, self.phase_start = "CALIB", now

        elif self.phase == "CALIB":
            if metrics is not None:
                self.calib.append(metrics)
            ahead = ", look straight ahead" if self.view == "side" else ""
            info["message"] = f"Calibrating - sit STRAIGHT{ahead} and still ({max(CALIB_SECONDS - t, 0):.0f}s)"
            if t >= CALIB_SECONDS:
                if len(self.calib) < 20:
                    self.note = "Body not visible during calibration."
                    self.phase, self.phase_start = "READY", now
                else:
                    self.baseline = average(self.calib)
                    self.phase, self.ti, self.trial_start = "TRIAL", 0, now
                    self.recent.clear()

        elif self.phase == "TRIAL":
            name, instr, expected = self.trials[self.ti]
            tt = now - self.trial_start
            info["stats"] = (f"Posture test {self.subject} ({self.view})\nTrial {self.ti + 1} of {len(self.trials)}\n"
                             f"Thresholds: {'personal profile' if self.personal else 'default'}")
            gr = lead(self.view, P_GET_READY)
            if tt < gr:
                hint = " (then look straight ahead)" if self.view == "side" else ""
                info["message"] = f"GET READY ({gr - tt:.0f}s): {instr}{hint}"
                info["level"] = "check"
            elif tt < gr + P_HOLD:
                if not self.beeped:
                    self.beeped = True
                    info["beep"] = True
                info["message"] = f"RECORDING - hold ({gr + P_HOLD - tt:.0f}s): {instr}"
                info["level"] = "bad"
                if smooth is not None:
                    issues = self.cfg["classify"](smooth, self.baseline, self.thr)
                    self.rows.append({"state": name, "expected": expected, "issues": issues,
                                      "smooth": smooth, "baseline": self.baseline})
                    info["eye_msg"] = "System says: " + (", ".join(issues) if issues else "GOOD")
                    info["eye_level"] = "bad" if issues else "good"
                else:
                    self.lost += 1
                    info["eye_msg"] = "Body not visible!"
                    info["eye_level"] = "check"
            else:
                self.ti += 1
                self.trial_start = now
                self.beeped = False
                self.recent.clear()
                if self.ti >= len(self.trials):
                    info["done"] = True
        return info

    def result(self):
        rows, subject, cfg = self.rows, self.subject, self.cfg
        frames_file, summary_file, keys = cfg["frames"], cfg["summary"], cfg["keys"]
        out = ["===== POSTURE TEST RESULTS =====",
               f"Subject: {subject} | view: {self.view} | thresholds: "
               f"{'personal profile' if self.personal else 'default'} | "
               f"frames evaluated: {len(rows)} | frames lost: {self.lost}", "",
               "Share of frames (%) where each label was reported:",
               f"{'true state':14s}{'frames':>7s}{'Good':>6s}" + "".join(f"{n:>11s}" for n in cfg["short"])]
        for name, _, _ in cfg["states"]:
            sub = [r for r in rows if r["state"] == name]
            n = len(sub)
            good = sum(1 for r in sub if not r["issues"])
            line = f"{name:14s}{n:7d}{pct(good, n):6.0f}"
            for lab in cfg["labels"]:
                line += f"{pct(sum(1 for r in sub if lab in r['issues']), n):11.0f}"
            out.append(line)
        tp = sum(1 for r in rows if r["expected"] and r["issues"])
        fp = sum(1 for r in rows if not r["expected"] and r["issues"])
        fn = sum(1 for r in rows if r["expected"] and not r["issues"])
        tn = sum(1 for r in rows if not r["expected"] and not r["issues"])
        total = tp + fp + fn + tn
        acc = (tp + tn) / total if total else 0
        prec = tp / (tp + fp) if (tp + fp) else 0
        rec = tp / (tp + fn) if (tp + fn) else 0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0
        far = fp / (fp + tn) if (fp + tn) else 0
        out += ["", "Good vs Bad posture (any warning counts as bad):",
                f"TP={tp}  FP={fp}  FN={fn}  TN={tn}",
                f"Accuracy={acc:.2f}  Precision={prec:.2f}  Recall={rec:.2f}  F1={f1:.2f}  "
                f"False-alarm rate={far:.0%}",
                "", f"Saved to {frames_file} and {summary_file}"]

        new = not os.path.exists(frames_file)
        with open(frames_file, "a", newline="") as f:
            wr = csv.writer(f)
            if new:
                wr.writerow(["subject", "state"] + keys + ["b_" + k for k in keys] + ["issues"])
            for r in rows:
                wr.writerow([subject, r["state"]] + [round(r["smooth"][k], 4) for k in keys]
                            + [round(r["baseline"][k], 4) for k in keys] + ["+".join(r["issues"])])
        new = not os.path.exists(summary_file)
        with open(summary_file, "a", newline="") as f:
            wr = csv.writer(f)
            if new:
                wr.writerow(["date", "subject", "frames", "accuracy", "precision", "recall", "f1"])
            wr.writerow([datetime.datetime.now().strftime("%Y-%m-%d %H:%M"), subject, total,
                         round(acc, 3), round(prec, 3), round(rec, 3), round(f1, 3)])
        return "\n".join(out)


# =====================================================================
# Guided eye test (evaluation, front view only)
# =====================================================================
class EyeTest:
    mode = "eye"
    view = "front"

    def __init__(self):
        self.lock = None
        self.prompt_times = [LEAD_SEC + i * PROMPT_GAP for i in range(N_PROMPTS)]
        self.prompted_len = LEAD_SEC + N_PROMPTS * PROMPT_GAP + 1
        self.phase = "READY"
        self.phase_start = None
        self.note = ""
        self.calib = []
        self.open_ear = None
        self.det = BlinkDetector()
        self.ev_prompt, self.ev_stare, self.ev_natural = [], [], []
        self.min_ear_stare = 1.0

    def process(self, metrics, ear_val, now):
        if self.phase_start is None:
            self.phase_start = now
        info = base_info()
        t = now - self.phase_start

        if self.phase == "READY":
            left = READY_SEC - t
            info["message"] = (self.note + " " if self.note else "") + \
                f"Eye test. Sit normally and face the camera ({max(left, 0):.0f}s)"
            if left <= 0:
                self.calib = []
                self.phase, self.phase_start = "CALIB", now

        elif self.phase == "CALIB":
            if ear_val is not None:
                self.calib.append(ear_val)
            info["message"] = f"Step 1/4  Calibrating - eyes open, look at the screen ({max(CALIB_SECONDS - t, 0):.0f}s)"
            if t >= CALIB_SECONDS:
                if len(self.calib) < 10:
                    self.note = "Face not visible during calibration."
                    self.phase, self.phase_start = "READY", now
                else:
                    self.open_ear = float(np.percentile(self.calib, 80))
                    self.det = BlinkDetector()
                    self.phase, self.phase_start = "PROMPT", now

        elif self.phase == "PROMPT":
            if self.det.update(ear_val, self.open_ear, now):
                self.ev_prompt.append(t)
            idx = sum(1 for pt in self.prompt_times if t >= pt)
            info["message"] = f"Step 2/4  Blink ONCE each time you see BLINK NOW. Prompt {min(idx, N_PROMPTS)}/{N_PROMPTS}"
            info["level"] = "check"
            if any(pt <= t <= pt + 0.6 for pt in self.prompt_times):
                info["overlay"] = "BLINK NOW"
            if t >= self.prompted_len:
                self.det = BlinkDetector()
                self.phase, self.phase_start = "STARE", now

        elif self.phase == "STARE":
            if self.det.update(ear_val, self.open_ear, now):
                self.ev_stare.append(t)
            if ear_val is not None:
                self.min_ear_stare = min(self.min_ear_stare, ear_val)
            info["message"] = f"Step 3/4  STARE - do NOT blink ({max(STARE_SEC - t, 0):.0f}s)"
            info["level"] = "bad"
            info["eye_msg"] = f"Detected blinks: {len(self.ev_stare)}"
            if t >= STARE_SEC:
                self.det = BlinkDetector()
                self.phase, self.phase_start = "NATURAL", now

        elif self.phase == "NATURAL":
            if self.det.update(ear_val, self.open_ear, now):
                self.ev_natural.append(t)
            info["message"] = f"Step 4/4  Blink NATURALLY and COUNT your blinks ({max(NATURAL_SEC - t, 0):.0f}s)"
            info["level"] = "good"
            if t >= NATURAL_SEC:
                info["done"] = True

        info["stats"] = f"Eye test\nPhase: {self.phase}"
        return info

    def result(self, manual):
        detected = sum(1 for pt in self.prompt_times
                       if any(pt <= e <= pt + RESP_WINDOW for e in self.ev_prompt))
        extras = len(self.ev_prompt) - detected
        recall = detected / N_PROMPTS
        precision = detected / (detected + extras) if (detected + extras) else 0.0
        out = ["===== EYE TEST RESULTS =====",
               f"Open-eye EAR: {self.open_ear:.3f}   blink threshold: {0.70 * self.open_ear:.3f}", "",
               f"Prompted blinks detected : {detected}/{N_PROMPTS}  (recall = {recall:.0%})",
               f"Extra / double detections: {extras}  (precision = {precision:.0%})",
               f"Stare test false blinks  : {len(self.ev_stare)} in {STARE_SEC}s  (lowest EAR: {self.min_ear_stare:.2f})"]
        if manual >= 0:
            out.append(f"Natural blinking         : you counted {manual}, system counted {len(self.ev_natural)}")
        else:
            out.append(f"Natural blinking         : system counted {len(self.ev_natural)} (your count not entered)")
        out += ["", "Note: some 'extra' detections may be your real blinks between prompts.",
                f"Saved to {EYE_RESULT_FILE}"]
        new = not os.path.exists(EYE_RESULT_FILE)
        with open(EYE_RESULT_FILE, "a", newline="") as f:
            wr = csv.writer(f)
            if new:
                wr.writerow(["date", "open_ear", "detected", "of", "extras", "stare_false",
                             "natural_manual", "natural_system"])
            wr.writerow([datetime.datetime.now().strftime("%Y-%m-%d %H:%M"), round(self.open_ear, 3),
                         detected, N_PROMPTS, extras, len(self.ev_stare), manual, len(self.ev_natural)])
        return "\n".join(out)


# =====================================================================
# The single application window
# =====================================================================
class App:
    def __init__(self, root):
        self.root = root
        root.title("Posture & Eye-Strain Monitor")
        root.configure(bg=BG)
        root.protocol("WM_DELETE_WINDOW", self.on_close)
        self.det = Detector()
        self.cap = None
        self.mode = "idle"
        self.runner = None
        self.pending_eye = None
        self.photo = None
        self.fig_canvas = None
        self.thr, self.profile_info = {}, {}
        for v in VIEW_CFG:
            self.thr[v], self.profile_info[v] = load_profile(v)
        self.show_video = tk.BooleanVar(value=True)
        self.view_var = tk.StringVar(value="front")
        self.subject_var = tk.StringVar(value=self.next_subject_id("front"))
        self.blink_var = tk.StringVar()

        # ----- left: video view or results view -----
        self.left = tk.Frame(root, bg=BG)
        self.left.grid(row=0, column=0, padx=10, pady=10, sticky="n")
        self.blank = self.to_photo(self.blank_frame("Press Start Monitoring"))
        self.video = tk.Label(self.left, image=self.blank, bg="black")
        self.video.pack()
        self.privacy = tk.Label(self.left, text="Privacy: no video or images are saved. Only numbers are logged.",
                                bg=BG, fg="#455a64")
        self.privacy.pack(pady=(6, 0))

        self.results = tk.Frame(self.left, bg=BG)
        self.res_title = tk.Label(self.results, text="", font=("Segoe UI", 12, "bold"), bg=BG)
        self.res_title.pack(anchor="w")
        self.res_text = tk.Text(self.results, width=84, height=10, font=("Consolas", 10), wrap="none")
        self.res_text.pack(pady=4)
        self.fig_holder = tk.Frame(self.results, bg=BG)
        self.fig_holder.pack()
        tk.Button(self.results, text="Back to camera view", command=lambda: self.show_view("video")).pack(pady=6)

        # ----- right: controls -----
        right = tk.Frame(root, bg=BG)
        right.grid(row=0, column=1, sticky="n", padx=(0, 10), pady=10)
        tk.Label(right, text="Posture & Eye-Strain Monitor", font=("Segoe UI", 14, "bold"), bg=BG).pack(anchor="w")
        self.banner = tk.Label(right, text="Press Start Monitoring", width=34, height=3, wraplength=285,
                               font=("Segoe UI", 11, "bold"), bg=COLORS["info"], fg="white")
        self.banner.pack(pady=4, fill="x")
        self.eye_lbl = tk.Label(right, text="", wraplength=300, font=("Segoe UI", 10, "bold"), bg=BG, justify="left")
        self.eye_lbl.pack(anchor="w")
        self.break_lbl = tk.Label(right, text="", wraplength=300, font=("Segoe UI", 10, "bold"),
                                  bg=BG, fg=COLORS["break"], justify="left")
        self.break_lbl.pack(anchor="w")
        self.stats_lbl = tk.Label(right, text="Posture warnings: 0\nBlinks: 0\nEye-strain warnings: 0",
                                  font=("Segoe UI", 10), bg=BG, justify="left")
        self.stats_lbl.pack(anchor="w", pady=2)

        tk.Label(right, text="Camera view", font=("Segoe UI", 11, "bold"), bg=BG).pack(anchor="w", pady=(2, 0))
        vrow = tk.Frame(right, bg=BG)
        vrow.pack(anchor="w")
        self.rb_front = tk.Radiobutton(vrow, text="Front (facing you)", variable=self.view_var, value="front",
                                       bg=BG, command=self.on_view_change)
        self.rb_side = tk.Radiobutton(vrow, text="Side (beside you)", variable=self.view_var, value="side",
                                      bg=BG, command=self.on_view_change)
        self.rb_front.pack(side="left")
        self.rb_side.pack(side="left", padx=6)
        self.view_note = tk.Label(right, text="", bg=BG, fg="#455a64", wraplength=300, justify="left")
        self.view_note.pack(anchor="w")

        self.btn_start = tk.Button(right, text="Start Monitoring", width=32, height=2, command=self.start_monitor)
        self.btn_stop = tk.Button(right, text="Stop and Show Results", width=32, command=self.stop_monitor)
        self.btn_recal = tk.Button(right, text="Recalibrate", width=32, command=self.recalibrate)
        for b in (self.btn_start, self.btn_stop, self.btn_recal):
            b.pack(pady=1)
        tk.Checkbutton(right, text="Show video preview (monitoring continues if off)",
                       variable=self.show_video, bg=BG).pack(anchor="w")

        tk.Label(right, text="Personalisation (Beta)", font=("Segoe UI", 11, "bold"), bg=BG).pack(anchor="w", pady=(6, 0))
        self.prof_lbl = tk.Label(right, text="", bg=BG, fg="#455a64", justify="left", wraplength=300)
        self.prof_lbl.pack(anchor="w")
        self.btn_custom = tk.Button(right, text="Customize - Personal Setup (Beta)", width=32, command=self.start_custom)
        self.btn_reset = tk.Button(right, text="Reset to default thresholds", width=32, command=self.reset_profile)
        self.btn_custom.pack(pady=1)
        self.btn_reset.pack(pady=1)

        tk.Label(right, text="Evaluation Mode", font=("Segoe UI", 11, "bold"), bg=BG).pack(anchor="w", pady=(6, 0))
        row = tk.Frame(right, bg=BG)
        row.pack(anchor="w")
        tk.Label(row, text="Session ID:", bg=BG).pack(side="left")
        self.id_entry = tk.Entry(row, textvariable=self.subject_var, width=14)
        self.id_entry.pack(side="left", padx=4)
        self.btn_eye = tk.Button(right, text="Run Eye Test (front only)", width=32, command=self.start_eye_test)
        self.btn_pos = tk.Button(right, text="Run Posture Test", width=32, command=self.start_posture_test)
        self.btn_canc = tk.Button(right, text="Cancel Test / Setup", width=32, command=self.cancel_test)
        self.btn_tab = tk.Button(right, text="Show Evaluation Results", width=32, command=self.show_tables)
        for b in (self.btn_eye, self.btn_pos, self.btn_canc, self.btn_tab):
            b.pack(pady=1)

        self.input_row = tk.Frame(right, bg=BG)
        tk.Label(self.input_row, text="How many times did you blink in Step 4?\n(leave empty to skip)",
                 bg=BG, justify="left").pack(anchor="w")
        r2 = tk.Frame(self.input_row, bg=BG)
        r2.pack(anchor="w", pady=2)
        self.blink_entry = tk.Entry(r2, textvariable=self.blink_var, width=8)
        self.blink_entry.pack(side="left")
        tk.Button(r2, text="Submit", command=self.submit_blinks).pack(side="left", padx=6)
        self.on_view_change()

    # ---------- small helpers ----------
    @staticmethod
    def blank_frame(text):
        img = np.zeros((480, 640, 3), np.uint8)
        cv2.putText(img, text, (40, 245), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2)
        return img

    @staticmethod
    def to_photo(bgr):
        return ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))

    def set_banner(self, text, level="info"):
        self.banner.configure(text=text, bg=COLORS[level])

    def cur_view(self):
        return self.view_var.get()

    def is_personal(self, v):
        """True only if at least one threshold was really personalised (not just defaults kept)."""
        info = self.profile_info[v]
        return bool(info) and any(x == "personal" for x in info.get("status", {}).values())

    def on_view_change(self):
        v = self.cur_view()
        if v == "side":
            self.view_note.configure(text="Side: put the laptop beside you (90 degrees). Posture only, "
                                          "blink detection is off.")
        else:
            self.view_note.configure(text="Front: camera faces you. Posture, blinks and eye-strain.")
        self.subject_var.set(self.next_subject_id(v))
        self.update_profile_label()
        self.refresh_buttons()

    def update_profile_label(self):
        v = self.cur_view()
        info = self.profile_info[v]
        if info:
            st = info.get("status", {})
            n = sum(1 for x in st.values() if x == "personal")
            self.prof_lbl.configure(text=f"{v.capitalize()} profile (beta): saved {info.get('created', '')}\n"
                                         f"({n} of {len(VIEW_CFG[v]['default'])} thresholds personalised)")
        else:
            self.prof_lbl.configure(text=f"{v.capitalize()} profile: none (default thresholds)")

    def refresh_buttons(self):
        v = self.cur_view()
        idle = self.mode == "idle" and self.pending_eye is None
        mon = self.mode == "monitor"
        test = self.mode in ("eye", "posture", "custom")
        st = lambda c: "normal" if c else "disabled"
        self.btn_start.config(state=st(idle))
        self.btn_stop.config(state=st(mon))
        self.btn_recal.config(state=st(mon))
        self.btn_eye.config(state=st(idle and v == "front"))
        self.btn_pos.config(state=st(idle))
        self.btn_tab.config(state=st(idle))
        self.btn_custom.config(state=st(idle))
        self.btn_reset.config(state=st(idle and self.profile_info[v] is not None))
        self.btn_canc.config(state=st(test))
        self.id_entry.config(state=st(idle))
        self.rb_front.config(state=st(idle))
        self.rb_side.config(state=st(idle))

    def show_view(self, which):
        if which == "video":
            self.results.pack_forget()
            self.video.pack()
            self.privacy.pack(pady=(6, 0))
        else:
            self.video.pack_forget()
            self.privacy.pack_forget()
            self.results.pack()

    def show_text_results(self, title, text, fig=None, tall=False):
        self.res_title.config(text=title)
        lines = text.count("\n") + 1
        self.res_text.config(state="normal", height=min(max(lines, 6), 30 if tall else 22))
        self.res_text.delete("1.0", "end")
        self.res_text.insert("1.0", text)
        self.res_text.config(state="disabled")
        if self.fig_canvas is not None:
            self.fig_canvas.get_tk_widget().destroy()
            self.fig_canvas = None
        if fig is not None:
            self.fig_canvas = FigureCanvasTkAgg(fig, master=self.fig_holder)
            self.fig_canvas.draw()
            self.fig_canvas.get_tk_widget().pack()
        self.show_view("results")

    def next_subject_id(self, view):
        n = 0
        path = VIEW_CFG[view]["summary"]
        if os.path.exists(path):
            with open(path) as f:
                n = max(sum(1 for _ in f) - 1, 0)
        return ("S" if view == "front" else "SD") + str(n + 1)      # SD = side-view sessions

    def unique_subject(self, s, view):
        existing = set()
        path = VIEW_CFG[view]["summary"]
        if os.path.exists(path):
            with open(path) as f:
                existing = {r["subject"] for r in csv.DictReader(f)}
        if s not in existing:
            return s
        k = 2
        while f"{s}_{k}" in existing:
            k += 1
        return f"{s}_{k}"

    # ---------- camera loop shared by monitor, setup and tests ----------
    def begin(self, runner):
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            self.cap = None
            self.set_banner("Could not open the camera.", "bad")
            return False
        self.runner = runner
        self.mode = runner.mode
        self.refresh_buttons()
        self.show_view("video")
        self.loop()
        return True

    def end_camera(self):
        self.mode = "idle"
        if self.cap:
            self.cap.release()
            self.cap = None
        self.video.configure(image=self.blank)
        self.eye_lbl.configure(text="")
        self.break_lbl.configure(text="")

    def loop(self):
        if self.mode == "idle" or self.cap is None:
            return
        ok, frame = self.cap.read()
        if not ok:
            self.end_camera()
            self.refresh_buttons()
            self.set_banner("Camera stopped sending frames.", "bad")
            return
        now = time.time()
        if self.runner.view == "side":
            # side view is not mirrored (easier to judge); direction is detected automatically
            metrics, lock = self.det.run_side(frame, now, self.runner.lock)
            if self.runner.lock is None and lock is not None:
                self.runner.lock = lock          # keep the same body side / direction from now on
            ear_val = None
        else:
            frame = cv2.flip(frame, 1)
            metrics, ear_val = self.det.run(frame, now,
                                            need_pose=self.mode in ("monitor", "posture", "custom"),
                                            need_face=self.mode in ("monitor", "eye"))
        info = self.runner.process(metrics, ear_val, now)
        self.render(frame, info)
        if info["done"]:
            self.finish_test()
        else:
            self.root.after(1, self.loop)

    def render(self, frame, info):
        if info["overlay"]:
            cv2.putText(frame, info["overlay"], (140, 250), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0, 0, 255), 5)
        if self.mode == "monitor" and not self.show_video.get():
            disp = self.blank_frame("Preview off - monitoring continues")
        else:
            disp = cv2.resize(frame, (640, 480))
        self.photo = self.to_photo(disp)
        self.video.configure(image=self.photo)
        self.set_banner(info["message"], info["level"])
        self.eye_lbl.configure(text=info["eye_msg"], fg=COLORS[info["eye_level"]])
        self.break_lbl.configure(text=info["break_msg"])
        if info["stats"] is not None:
            self.stats_lbl.configure(text=info["stats"])
        if info["new_pw"] or info["new_ew"] or info["beep"]:
            self.root.bell()

    # ---------- monitoring ----------
    def start_monitor(self):
        if self.mode == "idle" and self.pending_eye is None:
            v = self.cur_view()
            self.begin(Monitor(dict(self.thr[v]), self.is_personal(v), v))

    def recalibrate(self):
        if self.mode == "monitor":
            self.runner.recalibrate(time.time())

    def stop_monitor(self):
        if self.mode != "monitor":
            return
        mon = self.runner
        self.end_camera()
        self.refresh_buttons()
        self.set_banner("Session ended.")
        samples = mon.samples
        if not samples:
            self.set_banner("Stopped before calibration finished, so there is no data.")
            return
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        os.makedirs("logs", exist_ok=True)
        with open(f"logs/session_{stamp}.csv", "w", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(["time_s", "posture_status", "issues", "blinks_per_min", "ear"])
            wr.writerows(samples)
        s = mon.summary()
        front = mon.view == "front"
        avg = "n/a (session too short)" if s["avg_rate"] is None else f"{s['avg_rate']:.1f} per minute"
        lines = [f"Monitored time: {s['duration_s']:.0f} s",
                 f"View: {mon.view} | thresholds used: {'personal profile' if mon.personal else 'default'}",
                 f"Good posture: {s['good_pct']:.0f}% of time",
                 f"Posture warnings: {s['posture_warnings']}"]
        if front:
            lines += [f"Total blinks: {s['blinks']}   |   average blink rate: {avg}",
                      f"Eye-strain warnings: {s['eye_warnings']}   |   20-20-20 breaks: {s['breaks']}"]
        else:
            lines += [f"Blink detection: off in side view   |   20-20-20 breaks: {s['breaks']}"]
        lines.append(f"Saved: logs/session_{stamp}.csv and .png")
        text = "\n".join(lines)

        t = [r[0] for r in samples]
        good = [1 if r[1] == "GOOD" else 0 for r in samples]
        rt = [(r[0], r[3]) for r in samples if r[3] is not None]
        fig = Figure(figsize=(6.4, 3.4), dpi=100)
        a1 = fig.add_subplot(211 if front else 111)
        a1.step(t, good, where="post", color="#1b8a3a")
        a1.fill_between(t, good, step="post", alpha=0.25, color="#1b8a3a")
        a1.set_yticks([0, 1])
        a1.set_yticklabels(["Not good", "Good"])
        a1.set_title("Posture over time", fontsize=10)
        if front:
            a2 = fig.add_subplot(212, sharex=a1)
            if rt:
                a2.plot([x for x, _ in rt], [y for _, y in rt], color="#1565c0", label="Blinks per minute")
            a2.axhline(LOW_BLINK_RATE, color="#c62828", linestyle="--", label=f"Low-rate limit ({LOW_BLINK_RATE}/min)")
            a2.set_xlabel("Time (s)")
            a2.set_ylabel("Blinks/min")
            a2.legend(loc="upper right", fontsize=8)
            a2.set_title("Blink rate", fontsize=10)
        else:
            a1.set_xlabel("Time (s)")
        fig.tight_layout()
        fig.savefig(f"logs/session_{stamp}.png")
        self.show_text_results("Session results", text, fig)

    # ---------- personalisation ----------
    def start_custom(self):
        if self.mode == "idle" and self.pending_eye is None:
            self.begin(Customize() if self.cur_view() == "front" else CustomizeSide())

    def reset_profile(self):
        if self.mode != "idle":
            return
        v = self.cur_view()
        try:
            os.remove(PROFILE_FILES[v])
        except OSError:
            pass
        self.thr[v], self.profile_info[v] = load_profile(v)
        self.update_profile_label()
        self.refresh_buttons()
        self.set_banner(f"{v.capitalize()} profile deleted. Default thresholds are active.")

    # ---------- evaluation mode (inside this window) ----------
    def start_posture_test(self):
        if self.mode != "idle" or self.pending_eye is not None:
            return
        v = self.cur_view()
        personal = self.is_personal(v)
        base = self.subject_var.get().strip() or self.next_subject_id(v)
        if personal and not base.endswith("_P"):
            base += "_P"                       # marks sessions that used the personal profile
        subject = self.unique_subject(base, v)
        self.subject_var.set(subject)
        self.begin(PostureTest(subject, dict(self.thr[v]), personal, v))

    def start_eye_test(self):
        if self.mode != "idle" or self.pending_eye is not None:
            return
        if self.cur_view() != "front":
            self.set_banner("The eye test needs the Front view. Select Front first.", "check")
            return
        self.begin(EyeTest())

    def cancel_test(self):
        if self.mode in ("eye", "posture", "custom"):
            self.end_camera()
            self.refresh_buttons()
            self.set_banner("Cancelled. Nothing was saved.")

    def finish_test(self):
        runner = self.runner
        kind = self.mode
        self.end_camera()
        if kind == "custom":
            v = runner.view
            text = runner.save_and_report()
            self.thr[v], self.profile_info[v] = load_profile(v)
            self.update_profile_label()
            self.refresh_buttons()
            self.set_banner(f"{v.capitalize()} profile saved. It is now used for monitoring and tests.", "good")
            self.show_text_results("Personal setup results (Beta)", text)
        elif kind == "posture":
            self.refresh_buttons()
            self.set_banner("Posture test finished. Results saved.", "good")
            self.subject_var.set(self.next_subject_id(runner.view))
            self.show_text_results("Posture test results", runner.result())
        else:
            self.pending_eye = runner
            self.refresh_buttons()
            self.set_banner("Eye test finished. Enter the number of blinks you counted in Step 4, then press Submit.", "check")
            self.blink_var.set("")
            self.input_row.pack(anchor="w", pady=6)
            self.blink_entry.focus_set()

    def submit_blinks(self):
        if self.pending_eye is None:
            return
        raw = self.blink_var.get().strip()
        if raw == "":
            manual = -1
        elif raw.isdigit():
            manual = int(raw)
        else:
            self.set_banner("Please enter a whole number, or leave it empty to skip.", "bad")
            return
        runner = self.pending_eye
        self.pending_eye = None
        self.input_row.pack_forget()
        self.refresh_buttons()
        self.set_banner("Eye test results saved.", "good")
        self.show_text_results("Eye test results", runner.result(manual))

    def show_tables(self):
        if self.mode != "idle" or self.pending_eye is not None:
            return
        parts = []
        try:
            out = subprocess.run([sys.executable, "compare_methods.py"], capture_output=True, text=True,
                                 timeout=60, cwd=BASE, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            parts.append("=== Front posture: calibrated vs fixed thresholds (default thresholds only) ===\n"
                         + (out.stdout or out.stderr).strip())
        except Exception as e:
            parts.append(f"compare_methods.py failed: {e}")
        for title, fn in (("Front posture test summary (IDs ending _P used the personal profile)", SUMMARY_FILE),
                          ("Side posture test summary (IDs start with SD)", SIDE_SUMMARY_FILE),
                          ("Eye test results", EYE_RESULT_FILE)):
            if os.path.exists(fn):
                with open(fn) as f:
                    parts.append(f"=== {title} ({fn}) ===\n" + f.read().strip())
            else:
                parts.append(f"=== {title}: no file yet ===")
        self.show_text_results("Evaluation results", "\n\n".join(parts), tall=True)

    def on_close(self):
        self.mode = "idle"
        if self.cap:
            self.cap.release()
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    App(root)
    root.mainloop()
