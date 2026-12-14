import os
os.environ["GLOG_minloglevel"] = "2"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
BASE = os.path.dirname(os.path.abspath(__file__))
os.chdir(BASE)

import sys, time, csv, json, random, subprocess, datetime, math, glob
from collections import deque
import numpy as np
import cv2
import tkinter as tk
from tkinter import ttk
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
GAUGE_LABELS = {"front": ["Leaning in", "Slouching", "Shoulder tilt", "Head tilt"],
                "side": ["Head forward / sunk", "Head dropped"]}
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
            "new_pw": False, "new_ew": False, "rate": None, "overlay": "", "stats": None, "done": False, "beep": False,
            "gauges": [], "live": None}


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
                info["gauges"] = self.gauges(smooth)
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

        if self.phase == "LIVE" and self.live_start is not None:
            tot = self.good_sec + self.bad_sec
            info["live"] = {"session_s": now - self.live_start,
                            "good_pct": (100.0 * self.good_sec / tot) if tot > 0 else None,
                            "warnings": self.posture_warnings, "blinks": self.total_blinks,
                            "rate": info["rate"], "eye_warnings": self.eye_warnings}
        return info

    def gauges(self, sm):
        """Load per measurement: 1.0 = exactly at the warning limit."""
        b, t = self.baseline, self.thr
        if self.view == "front":
            lean = sm["lean"] / b["lean"] if b["lean"] > 0 else 1.0
            slo = sm["slouch"] / b["slouch"] if b["slouch"] > 0 else 1.0
            sd = abs(sm["shoulder_tilt"] - b["shoulder_tilt"])
            hd = abs(sm["head_tilt"] - b["head_tilt"])
            return [(GAUGE_LABELS["front"][0], max(0.0, (lean - 1) / max(t["lean"] - 1, 1e-6)), f"{lean:.2f}x"),
                    (GAUGE_LABELS["front"][1], max(0.0, (1 - slo) / max(1 - t["slouch"], 1e-6)), f"{slo:.2f}x"),
                    (GAUGE_LABELS["front"][2], sd / max(t["shoulder"], 1e-6), f"{sd:.1f}°"),
                    (GAUGE_LABELS["front"][3], hd / max(t["head"], 1e-6), f"{hd:.1f}°")]
        r = rel_side(sm, b)
        return [(GAUGE_LABELS["side"][0], max(0.0, r["angle"]) / max(t["angle"], 1e-6), f"{r['angle']:+.1f}°"),
                (GAUGE_LABELS["side"][1], max(0.0, r["nose"]) / max(t["nose"], 1e-6), f"{r['nose']:+.2f}")]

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
# UI toolkit: flat, clean, interactive widgets
# =====================================================================
FONT = "Segoe UI"
C = {"side": "#18222d", "side_hi": "#243445", "side_text": "#b8c4d2",
     "bg": "#f3f5f8", "card": "#ffffff", "tile": "#f6f8fa", "line": "#e1e6ec",
     "text": "#1f2933", "muted": "#6b7785", "accent": "#0f766e", "accent_hi": "#0c5f58",
     "good": "#16a34a", "check": "#d97706", "bad": "#dc2626", "info": "#475569", "break": "#7c3aed"}
LEVEL = {"good": C["good"], "check": C["check"], "bad": C["bad"], "info": C["info"], "break": C["break"]}
CAM_W, CAM_H = 480, 360
HIST_WINDOW_SEC = 120.0

THR_NAMES = {"lean": "Lean in (ratio above)", "slouch": "Slouch (ratio below)",
             "shoulder": "Shoulder tilt (deg above)", "head": "Head tilt (deg above)",
             "angle": "Ear-shoulder angle drop (deg above)", "nose": "Nose-drop rise (above)"}

HELP_TEXT = [
    ("h", "Quick start"),
    ("p", "1. Sit so your face and both shoulders are in view (Front), or put the laptop beside you (Side, beta).\n"
          "2. Press Start monitoring (or the Space key). Sit straight and still for the 3 s get-ready and 4 s calibration.\n"
          "3. Work as normal. The status card turns amber, then red with a beep, if your posture stays off for 3 seconds.\n"
          "4. Press Stop to see your session summary and chart."),
    ("h", "What the colours mean"),
    ("p", "Green = posture good.   Amber = checking (off your baseline, under 3 s).   "
          "Red = warning shown.   Grey = idle or setting up.   Purple = 20-20-20 break."),
    ("h", "What is measured (Front view)"),
    ("p", "Shoulder tilt: angle of the line between your shoulders.\n"
          "Head tilt: angle of the line between your ears.\n"
          "Lean in: distance between your ears (grows as you move closer to the camera).\n"
          "Slouch: gap from shoulders up to the nose, divided by shoulder width (shrinks as your head sinks).\n"
          "Every value is compared with YOUR calibrated baseline, not a universal standard."),
    ("h", "What is measured (Side view, beta)"),
    ("p", "Ear-shoulder angle: angle of the line from shoulder to ear. Smaller = head forward or sunk.\n"
          "Nose drop: nose height below the ear, divided by the ear-shoulder distance."),
    ("h", "Eyes (Front view only)"),
    ("p", "Eye Aspect Ratio (EAR) = eye height / eye width. A blink is counted when EAR drops below 70% of your "
          "open-eye value for 2 to 20 frames. Fewer than 10 blinks per minute gives an eye-strain warning. "
          "Every 20 minutes the app reminds you to look 20 feet away for 20 seconds (the 20-20-20 rule)."),
    ("h", "The load bars"),
    ("p", "Each bar shows how close a measurement is to its warning limit. The black line is the limit (100%). "
          "Bars turn amber from 60% and red at 100%."),
    ("h", "Beta features"),
    ("p", "Personal setup records your own typical bad postures to set personal thresholds. Side view uses the "
          "same laptop camera placed beside you. Both are experimental: tested on one person only."),
    ("h", "Privacy"),
    ("p", "Everything runs on your computer. No video or images are saved. Only numbers are written to CSV files."),
    ("h", "Keyboard shortcuts"),
    ("p", "Space = start / stop monitoring     R = recalibrate     Esc = cancel a test or setup"),
]


class Tooltip:
    def __init__(self, widget, text):
        self.widget, self.text, self.tip, self.job = widget, text, None, None
        widget.bind("<Enter>", self._enter, add="+")
        widget.bind("<Leave>", self._hide, add="+")
        widget.bind("<ButtonPress>", self._hide, add="+")

    def _enter(self, _e):
        self.job = self.widget.after(550, self._show)

    def _show(self):
        if self.tip:
            return
        x = self.widget.winfo_rootx() + 12
        y = self.widget.winfo_rooty() + self.widget.winfo_height() + 6
        self.tip = tk.Toplevel(self.widget)
        self.tip.wm_overrideredirect(True)
        self.tip.wm_geometry(f"+{x}+{y}")
        tk.Label(self.tip, text=self.text, bg="#111827", fg="white", font=(FONT, 9), padx=8, pady=4,
                 wraplength=280, justify="left").pack()

    def _hide(self, _e=None):
        if self.job:
            self.widget.after_cancel(self.job)
            self.job = None
        if self.tip:
            self.tip.destroy()
            self.tip = None


class Card(tk.Frame):
    def __init__(self, parent, title=None, subtitle=None, **kw):
        super().__init__(parent, bg=C["card"], highlightbackground=C["line"], highlightthickness=1, **kw)
        if title:
            tk.Label(self, text=title, font=(FONT, 11, "bold"), bg=C["card"], fg=C["text"]
                     ).pack(anchor="w", padx=14, pady=(10, 0 if subtitle else 6))
        if subtitle:
            tk.Label(self, text=subtitle, font=(FONT, 9), bg=C["card"], fg=C["muted"], wraplength=360,
                     justify="left").pack(anchor="w", padx=14, pady=(0, 6))


class Btn(tk.Button):
    KINDS = {"primary": (C["accent"], "white", C["accent_hi"]),
             "danger": (C["bad"], "white", "#b91c1c"),
             "secondary": ("#e8edf2", C["text"], "#d6dee6")}

    def __init__(self, parent, text, command, kind="primary", **kw):
        bg, fg, hi = self.KINDS[kind]
        super().__init__(parent, text=text, command=command, bg=bg, fg=fg, activebackground=hi,
                         activeforeground=fg, relief="flat", bd=0, cursor="hand2", font=(FONT, 10, "bold"),
                         padx=14, pady=8, takefocus=0, disabledforeground="#9aa5b1", **kw)
        self.kind, self.on = kind, True
        self.bind("<Enter>", lambda e: self.on and self.config(bg=self.KINDS[self.kind][2]))
        self.bind("<Leave>", lambda e: self.on and self.config(bg=self.KINDS[self.kind][0]))

    def style(self, text=None, kind=None):
        if kind:
            self.kind = kind
        if text:
            self.config(text=text)
        bg, fg, hi = self.KINDS[self.kind]
        self.config(fg=fg, activebackground=hi, activeforeground=fg)
        self.config(bg=bg if self.on else "#eef1f4")

    def enable(self, on):
        self.on = bool(on)
        self.config(state="normal" if on else "disabled", cursor="hand2" if on else "arrow")
        self.config(bg=self.KINDS[self.kind][0] if on else "#eef1f4")


class Segmented(tk.Frame):
    def __init__(self, parent, options, command, value):
        super().__init__(parent, bg=C["line"], padx=2, pady=2)
        self.cmd, self.value, self.enabled, self.labels = command, value, True, {}
        for val, text in options:
            lb = tk.Label(self, text=text, font=(FONT, 10, "bold"), padx=14, pady=4, cursor="hand2")
            lb.pack(side="left", padx=1)
            lb.bind("<Button-1>", lambda e, v=val: self.click(v))
            self.labels[val] = lb
        self.refresh()

    def click(self, v):
        if self.enabled and v != self.value:
            self.value = v
            self.refresh()
            self.cmd(v)

    def set(self, v):
        self.value = v
        self.refresh()

    def refresh(self):
        for v, lb in self.labels.items():
            sel = v == self.value
            lb.config(bg=C["accent"] if sel else C["line"],
                      fg="white" if sel else (C["text"] if self.enabled else "#9aa5b1"),
                      cursor="hand2" if self.enabled else "arrow")

    def set_enabled(self, on):
        self.enabled = bool(on)
        self.refresh()


class Gauge(tk.Canvas):
    """Horizontal load bar. frac = 1.0 means 'at the warning limit'."""

    def __init__(self, parent, label):
        super().__init__(parent, height=36, bg=C["card"], highlightthickness=0)
        self.label, self.frac, self.text = label, 0.0, "-"
        self.bind("<Configure>", lambda e: self.draw())

    def set(self, frac, text):
        frac = min(max(frac, 0.0), 1.5)
        if abs(frac - self.frac) > 0.005 or text != self.text:
            self.frac, self.text = frac, text
            self.draw()

    def draw(self):
        self.delete("all")
        w = max(self.winfo_width(), 100)
        self.create_text(0, 9, anchor="w", text=self.label, font=(FONT, 9), fill=C["muted"])
        self.create_text(w - 1, 9, anchor="e", text=self.text, font=(FONT, 9, "bold"), fill=C["text"])
        y0, y1 = 20, 30
        self.create_rectangle(0, y0, w, y1, fill=C["line"], outline="")
        col = C["good"] if self.frac < 0.6 else (C["check"] if self.frac < 1.0 else C["bad"])
        if self.frac > 0:
            self.create_rectangle(0, y0, w * self.frac / 1.5, y1, fill=col, outline="")
        mx = w / 1.5
        self.create_line(mx, y0 - 3, mx, y1 + 3, fill=C["text"], width=2)


class Spark(tk.Canvas):
    def __init__(self, parent, height=46):
        super().__init__(parent, height=height, bg=C["tile"], highlightthickness=0)
        self._last = None
        self.bind("<Configure>", lambda e: self._last and self.draw(*self._last[0], **self._last[1]))

    def draw(self, data, ymax, limit=None, color=None, empty="no data yet", limit_label="limit"):
        self._last = ((data, ymax), dict(limit=limit, color=color, empty=empty, limit_label=limit_label))
        self.delete("all")
        w, h = max(self.winfo_width(), 100), int(self["height"])
        pad = 6
        if limit is not None:
            ly = h - pad - (h - 2 * pad) * min(limit / ymax, 1.0)
            self.create_line(0, ly, w, ly, fill=C["bad"], dash=(4, 3))
            self.create_text(w - 4, ly - 7, anchor="e", text=limit_label, font=(FONT, 8), fill=C["bad"])
        if len(data) < 2:
            self.create_text(w / 2, h / 2, text=empty, font=(FONT, 9), fill=C["muted"])
            return
        tmax = data[-1][0]
        x0 = tmax - HIST_WINDOW_SEC if tmax > HIST_WINDOW_SEC else 0.0
        pts = []
        for t, v in data:
            if t < x0:
                continue
            x = (t - x0) / HIST_WINDOW_SEC * (w - 2)
            y = h - pad - (h - 2 * pad) * min(max(v / ymax, 0.0), 1.0)
            pts += [x, y]
        if len(pts) >= 4:
            self.create_line(*pts, fill=color or C["accent"], width=2, smooth=False)


class Tile(tk.Frame):
    def __init__(self, parent, caption):
        super().__init__(parent, bg=C["tile"], highlightbackground=C["line"], highlightthickness=1)
        self.val = tk.Label(self, text="-", font=(FONT, 15, "bold"), bg=C["tile"], fg=C["text"])
        self.val.pack(pady=(3, 0))
        tk.Label(self, text=caption, font=(FONT, 8), bg=C["tile"], fg=C["muted"]).pack(pady=(0, 3))

    def set(self, text, color=None):
        self.val.config(text=text, fg=color or C["text"])


def read_csv(path):
    try:
        with open(path, newline="") as f:
            return list(csv.DictReader(f))
    except Exception:
        return []


def make_tree(parent, cols, widths, height=12):
    frame = tk.Frame(parent, bg=C["card"])
    tree = ttk.Treeview(frame, columns=[c for c, _ in cols], show="headings", height=height)
    for (c, title), wd in zip(cols, widths):
        tree.heading(c, text=title)
        tree.column(c, width=wd, anchor="center")
    sb = ttk.Scrollbar(frame, orient="vertical", command=tree.yview)
    tree.configure(yscrollcommand=sb.set)
    tree.pack(side="left", fill="both", expand=True)
    sb.pack(side="right", fill="y")
    return frame, tree


# =====================================================================
# The single application window
# =====================================================================
class App:
    PAGES = {"monitor": ("Monitor", "Live posture and eye-strain tracking"),
             "setup": ("Personal setup (Beta)", "Teach the app your own typical postures"),
             "eval": ("Evaluate", "Guided tests that measure how well the detection works"),
             "results": ("Results", "Last result, test history and saved sessions"),
             "help": ("Help", "How it works, what is measured, and what is stored")}

    def __init__(self, root):
        self.root = root
        root.title("Posture & Eye-Strain Monitor")
        root.configure(bg=C["bg"])
        root.geometry("1180x700")
        root.minsize(1100, 660)
        root.protocol("WM_DELETE_WINDOW", self.on_close)
        self.det = Detector()
        self.cap = None
        self.mode = "idle"
        self.runner = None
        self.pending_eye = None
        self.photo = None
        self.fig_canvas = None
        self.view = "front"
        self.page = "monitor"
        self.thr, self.profile_info = {}, {}
        for v in VIEW_CFG:
            self.thr[v], self.profile_info[v] = load_profile(v)
        self.show_video = tk.BooleanVar(value=True)
        self.subject_var = tk.StringVar(value=self.next_subject_id("front"))
        self.blink_var = tk.StringVar()
        self.gauges = []
        self.hist_load, self.hist_rate = [], []
        self._last_hist = -1.0
        self._ui_t = 0.0
        self._toast_job = None
        self._title_warn = False
        self._sess_img = None
        self._cmp_loaded = False
        self.setup_style()
        self.build_ui()
        root.bind("<space>", self.key_space)
        root.bind("<Key-r>", self.key_recal)
        root.bind("<Escape>", lambda e: self.cancel_test())
        self.on_view_change("front")
        self.go("monitor")

    # ---------- styling ----------
    def setup_style(self):
        st = ttk.Style()
        try:
            st.theme_use("clam")
        except tk.TclError:
            pass
        st.configure("Treeview", font=(FONT, 10), rowheight=26, background="white", fieldbackground="white",
                     foreground=C["text"], bordercolor=C["line"])
        st.configure("Treeview.Heading", font=(FONT, 10, "bold"), background=C["tile"], foreground=C["text"],
                     relief="flat")
        st.map("Treeview", background=[("selected", C["accent"])], foreground=[("selected", "white")])
        st.configure("TNotebook", background=C["bg"], borderwidth=0)
        st.configure("TNotebook.Tab", font=(FONT, 10, "bold"), padding=(14, 7), background=C["line"],
                     foreground=C["muted"])
        st.map("TNotebook.Tab", background=[("selected", C["card"])], foreground=[("selected", C["text"])])
        st.configure("Accent.Horizontal.TProgressbar", background=C["accent"], troughcolor=C["line"],
                     bordercolor=C["line"], lightcolor=C["accent"], darkcolor=C["accent"])

    # ---------- layout ----------
    def build_ui(self):
        root = self.root
        root.grid_columnconfigure(1, weight=1)
        root.grid_rowconfigure(0, weight=1)
        self.build_sidebar()
        main = tk.Frame(root, bg=C["bg"])
        main.grid(row=0, column=1, sticky="nsew")
        main.grid_columnconfigure(0, weight=1)
        main.grid_rowconfigure(1, weight=1)
        self.build_topbar(main)
        self.content = tk.Frame(main, bg=C["bg"])
        self.content.grid(row=1, column=0, sticky="nsew", padx=14, pady=12)
        self.content.grid_columnconfigure(0, weight=1)
        self.content.grid_rowconfigure(0, weight=1)
        self.build_session()
        self.build_results()
        self.build_help()
        self.toast_lbl = tk.Label(root, text="", font=(FONT, 10, "bold"), fg="white", padx=12, pady=8)

    def build_sidebar(self):
        sb = tk.Frame(self.root, bg=C["side"], width=190)
        sb.grid(row=0, column=0, sticky="ns")
        sb.grid_propagate(False)
        tk.Label(sb, text="Posture &\nEye Monitor", font=(FONT, 15, "bold"), bg=C["side"], fg="white",
                 justify="left").pack(anchor="w", padx=18, pady=(22, 2))
        tk.Label(sb, text="front-camera prototype", font=(FONT, 9), bg=C["side"], fg=C["side_text"]
                 ).pack(anchor="w", padx=18, pady=(0, 22))
        self.nav = {}
        for key, label in (("monitor", "Monitor"), ("setup", "Personal setup  (beta)"), ("eval", "Evaluate"),
                           ("results", "Results"), ("help", "Help")):
            row = tk.Frame(sb, bg=C["side"], cursor="hand2")
            row.pack(fill="x")
            bar = tk.Frame(row, bg=C["side"], width=4)
            bar.pack(side="left", fill="y")
            lb = tk.Label(row, text=label, font=(FONT, 11), bg=C["side"], fg=C["side_text"], anchor="w",
                          padx=16, pady=11)
            lb.pack(side="left", fill="x", expand=True)
            for w in (row, lb):
                w.bind("<Button-1>", lambda e, k=key: self.go(k))
                w.bind("<Enter>", lambda e, k=key: self._nav_hover(k, True))
                w.bind("<Leave>", lambda e, k=key: self._nav_hover(k, False))
            self.nav[key] = (row, bar, lb)
        tk.Label(sb, text="Runs on your computer.\nNo video or images saved.\nOnly numbers are logged.",
                 font=(FONT, 8), bg=C["side"], fg=C["side_text"], justify="left"
                 ).pack(side="bottom", anchor="w", padx=18, pady=16)

    def _nav_hover(self, key, on):
        if key == self.page:
            return
        row, bar, lb = self.nav[key]
        bg = C["side_hi"] if on else C["side"]
        for w in (row, lb, bar):
            w.config(bg=bg)

    def build_topbar(self, main):
        top = tk.Frame(main, bg=C["card"], highlightbackground=C["line"], highlightthickness=1)
        top.grid(row=0, column=0, sticky="ew")
        left = tk.Frame(top, bg=C["card"])
        left.pack(side="left", padx=18, pady=10)
        self.page_title = tk.Label(left, text="", font=(FONT, 16, "bold"), bg=C["card"], fg=C["text"])
        self.page_title.pack(anchor="w")
        self.page_sub = tk.Label(left, text="", font=(FONT, 9), bg=C["card"], fg=C["muted"])
        self.page_sub.pack(anchor="w")
        right = tk.Frame(top, bg=C["card"])
        right.pack(side="right", padx=18)
        self.pill = tk.Label(right, text="Idle", font=(FONT, 9, "bold"), fg="white", bg=C["info"], padx=10, pady=3)
        self.pill.pack(side="left", padx=(0, 16))
        tk.Label(right, text="Camera view", font=(FONT, 9), bg=C["card"], fg=C["muted"]).pack(side="left", padx=(0, 6))
        self.seg = Segmented(right, [("front", "Front"), ("side", "Side (beta)")], self.on_view_change, "front")
        self.seg.pack(side="left")
        Tooltip(self.seg, "Front: camera faces you (posture + blinks). Side: laptop beside you (forward head / "
                          "slouch only, blink detection is off).")

    def build_session(self):
        self.session = tk.Frame(self.content, bg=C["bg"])
        self.session.grid(row=0, column=0, sticky="nsew")
        self.session.grid_columnconfigure(1, weight=1)
        self.session.grid_rowconfigure(0, weight=1)

        # ----- left: camera + trends -----
        leftcol = tk.Frame(self.session, bg=C["bg"])
        leftcol.grid(row=0, column=0, sticky="n")
        cam = Card(leftcol)
        cam.pack()
        self.blank = self.to_photo(self.blank_frame("Camera is off"))
        self.video = tk.Label(cam, image=self.blank, bg="black", bd=0)
        self.video.pack(padx=8, pady=(8, 4))
        self.cam_note = tk.Label(cam, text="Preview only. Nothing is recorded.", font=(FONT, 8), bg=C["card"],
                                 fg=C["muted"])
        self.cam_note.pack(pady=(0, 4))
        self.spark_card = Card(leftcol, title="Live trends (last 2 minutes)")
        self.spark_card.pack(fill="x", pady=(10, 0))
        tk.Label(self.spark_card, text="Posture load (100% = warning limit)", font=(FONT, 8), bg=C["card"],
                 fg=C["muted"]).pack(anchor="w", padx=14)
        self.spark_load = Spark(self.spark_card)
        self.spark_load.pack(fill="x", padx=14, pady=(2, 4))
        tk.Label(self.spark_card, text="Blinks per minute", font=(FONT, 8), bg=C["card"], fg=C["muted"]
                 ).pack(anchor="w", padx=14)
        self.spark_rate = Spark(self.spark_card)
        self.spark_rate.pack(fill="x", padx=14, pady=(2, 8))

        # ----- right: status card + page panels -----
        right = tk.Frame(self.session, bg=C["bg"])
        right.grid(row=0, column=1, sticky="nsew", padx=(14, 0))
        right.grid_columnconfigure(0, weight=1)
        right.grid_rowconfigure(1, weight=1)
        st = Card(right)
        st.grid(row=0, column=0, sticky="ew")
        self.banner = tk.Label(st, text="Press Start monitoring", font=(FONT, 14, "bold"), bg=C["info"],
                               fg="white", wraplength=380, justify="left", anchor="w", padx=16, pady=10, height=2)
        self.banner.pack(fill="x", padx=1, pady=1)
        info_row = tk.Frame(st, bg=C["card"])
        info_row.pack(fill="x", padx=14, pady=(8, 2))
        self.eye_lbl = tk.Label(info_row, text="", font=(FONT, 10, "bold"), bg=C["card"], fg=C["info"],
                                wraplength=380, justify="left", anchor="w")
        self.eye_lbl.pack(fill="x")
        self.break_lbl = tk.Label(info_row, text="", font=(FONT, 10, "bold"), bg=C["card"], fg=C["break"],
                                  wraplength=380, justify="left", anchor="w")
        self.break_lbl.pack(fill="x")
        self.prog_row = tk.Frame(st, bg=C["card"])
        self.progress = ttk.Progressbar(self.prog_row, style="Accent.Horizontal.TProgressbar", maximum=100)
        self.progress.pack(side="left", fill="x", expand=True)
        self.btn_cancel = Btn(self.prog_row, "Cancel  (Esc)", self.cancel_test, kind="secondary")
        self.btn_cancel.pack(side="left", padx=(10, 0))
        self.prog_row.pack(fill="x", padx=14, pady=(2, 10))
        self.prog_row.pack_forget()
        self.status_pad = tk.Frame(st, bg=C["card"], height=6)
        self.status_pad.pack()

        self.panels = tk.Frame(right, bg=C["bg"])
        self.panels.grid(row=1, column=0, sticky="nsew", pady=(10, 0))
        self.panels.grid_columnconfigure(0, weight=1)
        self.panel = {}
        for key, builder in (("monitor", self.build_monitor_panel), ("setup", self.build_setup_panel),
                             ("eval", self.build_eval_panel)):
            f = tk.Frame(self.panels, bg=C["bg"])
            f.grid(row=0, column=0, sticky="nsew")
            f.grid_columnconfigure(0, weight=1)
            builder(f)
            self.panel[key] = f

    def build_monitor_panel(self, f):
        row = tk.Frame(f, bg=C["bg"])
        row.grid(row=0, column=0, sticky="ew")
        row.grid_columnconfigure(0, weight=1)
        self.btn_start = Btn(row, "Start monitoring   [Space]", self.toggle_monitor)
        self.btn_start.grid(row=0, column=0, sticky="ew")
        self.btn_recal = Btn(row, "Recalibrate  [R]", self.recalibrate, kind="secondary")
        self.btn_recal.grid(row=0, column=1, padx=(8, 0))
        Tooltip(self.btn_recal, "Take a new sitting baseline (sit straight and still for about 4 seconds).")
        tk.Checkbutton(f, text="Show camera preview (monitoring continues if off)", variable=self.show_video,
                       bg=C["bg"], activebackground=C["bg"], font=(FONT, 9), fg=C["muted"], takefocus=0
                       ).grid(row=1, column=0, sticky="w", pady=(6, 4))

        gc = Card(f, title="Posture load  (black line = warning limit)")
        gc.grid(row=2, column=0, sticky="ew", pady=(2, 8))
        self.gauge_frame = tk.Frame(gc, bg=C["card"])
        self.gauge_frame.pack(fill="x", padx=14, pady=(0, 10))

        tc = Card(f, title="This session")
        tc.grid(row=3, column=0, sticky="ew")
        grid = tk.Frame(tc, bg=C["card"])
        grid.pack(fill="x", padx=12, pady=(0, 8))
        self.tiles = {}
        for i, (key, cap, tip) in enumerate((
                ("time", "Time", "Monitored time since calibration."),
                ("good", "Good posture", "Share of time with no active warning."),
                ("warn", "Posture warnings", "How many separate posture warnings have fired."),
                ("blinks", "Blinks", "Blinks counted (front view only)."),
                ("rate", "Blinks / min", "Blink rate over the last minute. Below 10 gives an eye-strain warning."),
                ("eyew", "Eye-strain warnings", "How many low-blink-rate warnings have fired."))):
            t = Tile(grid, cap)
            t.grid(row=i // 3, column=i % 3, sticky="nsew", padx=3, pady=3)
            grid.grid_columnconfigure(i % 3, weight=1)
            Tooltip(t, tip)
            self.tiles[key] = t

    def build_setup_panel(self, f):
        c = Card(f, title="Personal thresholds (beta)",
                 subtitle="Records your own typical bad postures and sets limits between your straight sitting "
                          "and those postures. If a posture looks the same as straight sitting, the default limit "
                          "is kept. Takes about 35 to 45 seconds.")
        c.grid(row=0, column=0, sticky="ew")
        self.prof_lbl = tk.Label(c, text="", font=(FONT, 9, "bold"), bg=C["card"], fg=C["muted"], anchor="w")
        self.prof_lbl.pack(fill="x", padx=14, pady=(0, 6))
        self.thr_frame = tk.Frame(c, bg=C["card"])
        self.thr_frame.pack(fill="x", padx=14, pady=(0, 8))
        br = tk.Frame(c, bg=C["card"])
        br.pack(fill="x", padx=14, pady=(2, 14))
        self.btn_custom = Btn(br, "Start personal setup (beta)", self.start_custom)
        self.btn_custom.pack(side="left")
        self.btn_reset = Btn(br, "Reset to defaults", self.reset_profile, kind="secondary")
        self.btn_reset.pack(side="left", padx=(8, 0))
        tips = Card(f, title="Tips for a good setup")
        tips.grid(row=1, column=0, sticky="ew", pady=(10, 0))
        tk.Label(tips, justify="left", anchor="w", wraplength=380, font=(FONT, 9), bg=C["card"], fg=C["text"],
                 text="- Sit straight and still for the first step.\n"
                      "- Do each bad posture the way you naturally do it: typical, not extreme.\n"
                      "- Keep the same distance from the camera during the whole setup.\n"
                      "- Side view: laptop at 90 degrees beside you, ear and shoulder in view, and look straight "
                      "ahead (not at the laptop) when you hear the beep."
                 ).pack(fill="x", padx=14, pady=(0, 12))

    def build_eval_panel(self, f):
        c = Card(f, title="Guided tests",
                 subtitle="The app asks you to perform known postures or blinks and compares what it detected "
                          "with what was asked. Results are saved to CSV files.")
        c.grid(row=0, column=0, sticky="ew")
        row = tk.Frame(c, bg=C["card"])
        row.pack(fill="x", padx=14, pady=(0, 8))
        tk.Label(row, text="Session ID", font=(FONT, 10), bg=C["card"], fg=C["text"]).pack(side="left")
        self.id_entry = tk.Entry(row, textvariable=self.subject_var, width=16, relief="flat", font=(FONT, 10),
                                 highlightthickness=1, highlightbackground=C["line"], highlightcolor=C["accent"])
        self.id_entry.pack(side="left", padx=8, ipady=4)
        self.btn_pos = Btn(c, "Run posture test", self.start_posture_test)
        self.btn_pos.pack(fill="x", padx=14, pady=(2, 2))
        self.pos_desc = tk.Label(c, text="", font=(FONT, 9), bg=C["card"], fg=C["muted"], anchor="w",
                                 wraplength=380, justify="left")
        self.pos_desc.pack(fill="x", padx=14, pady=(0, 8))
        self.btn_eye = Btn(c, "Run eye test  (front view only)", self.start_eye_test)
        self.btn_eye.pack(fill="x", padx=14, pady=(2, 2))
        tk.Label(c, text="About 70 s: 10 prompted blinks, a 20 s stare and 30 s of natural blinking.",
                 font=(FONT, 9), bg=C["card"], fg=C["muted"], anchor="w", wraplength=380, justify="left"
                 ).pack(fill="x", padx=14, pady=(0, 14))

        self.input_card = Card(f, title="Enter your blink count",
                               subtitle="How many times did you blink in Step 4? Leave empty to skip.")
        row2 = tk.Frame(self.input_card, bg=C["card"])
        row2.pack(fill="x", padx=14, pady=(0, 12))
        self.blink_entry = tk.Entry(row2, textvariable=self.blink_var, width=8, relief="flat", font=(FONT, 11),
                                    highlightthickness=1, highlightbackground=C["line"], highlightcolor=C["accent"])
        self.blink_entry.pack(side="left", ipady=4)
        self.btn_submit = Btn(row2, "Submit", self.submit_blinks)
        self.btn_submit.pack(side="left", padx=8)
        self.blink_entry.bind("<Return>", lambda e: self.submit_blinks())
        self.input_card.grid(row=1, column=0, sticky="ew", pady=(10, 0))
        self.input_card.grid_remove()

    def build_results(self):
        self.results_page = tk.Frame(self.content, bg=C["bg"])
        self.results_page.grid(row=0, column=0, sticky="nsew")
        self.nb = ttk.Notebook(self.results_page)
        self.nb.pack(fill="both", expand=True)

        # Last result
        t1 = tk.Frame(self.nb, bg=C["card"])
        self.nb.add(t1, text="Last result")
        self.res_title = tk.Label(t1, text="Nothing yet. Run a session, setup or test.", font=(FONT, 12, "bold"),
                                  bg=C["card"], fg=C["text"])
        self.res_title.pack(anchor="w", padx=14, pady=(12, 4))
        tf = tk.Frame(t1, bg=C["card"])
        tf.pack(fill="x", padx=14)
        self.res_text = tk.Text(tf, width=100, height=10, font=("Consolas", 10), wrap="none", relief="flat",
                                bg=C["tile"], fg=C["text"], padx=10, pady=8, state="disabled")
        sy = ttk.Scrollbar(tf, orient="vertical", command=self.res_text.yview)
        self.res_text.configure(yscrollcommand=sy.set)
        self.res_text.pack(side="left", fill="x", expand=True)
        sy.pack(side="right", fill="y")
        self.fig_holder = tk.Frame(t1, bg=C["card"])
        self.fig_holder.pack(fill="both", expand=True, padx=14, pady=(8, 8))

        # Posture tests
        t2 = tk.Frame(self.nb, bg=C["card"])
        self.nb.add(t2, text="Posture tests")
        tk.Label(t2, text="IDs ending _P used a personal profile. SD... = side-view sessions.",
                 font=(FONT, 9), bg=C["card"], fg=C["muted"]).pack(anchor="w", padx=14, pady=(10, 4))
        fr, self.tree_pos = make_tree(t2, [("date", "Date"), ("view", "View"), ("subject", "Session"),
                                           ("frames", "Frames"), ("acc", "Accuracy"), ("prec", "Precision"),
                                           ("rec", "Recall"), ("f1", "F1")],
                                      [140, 60, 90, 70, 80, 80, 80, 70], height=14)
        fr.pack(fill="both", expand=True, padx=14, pady=(0, 12))
        self.tree_pos.tag_configure("p", foreground=C["accent"])

        # Eye tests
        t3 = tk.Frame(self.nb, bg=C["card"])
        self.nb.add(t3, text="Eye tests")
        tk.Label(t3, text="Prompted blinks detected out of 10; the stare test counts false blinks.",
                 font=(FONT, 9), bg=C["card"], fg=C["muted"]).pack(anchor="w", padx=14, pady=(10, 4))
        fr, self.tree_eye = make_tree(t3, [("date", "Date"), ("ear", "Open EAR"), ("det", "Detected"),
                                           ("extras", "Extras"), ("stare", "Stare false"),
                                           ("man", "You counted"), ("sys", "System counted")],
                                      [140, 80, 80, 70, 90, 100, 110], height=14)
        fr.pack(fill="both", expand=True, padx=14, pady=(0, 12))

        # Sessions
        t4 = tk.Frame(self.nb, bg=C["card"])
        self.nb.add(t4, text="Sessions")
        bar = tk.Frame(t4, bg=C["card"])
        bar.pack(fill="x", padx=14, pady=(10, 4))
        tk.Label(bar, text="Saved monitoring sessions (select one to see its chart).", font=(FONT, 9),
                 bg=C["card"], fg=C["muted"]).pack(side="left")
        Btn(bar, "Open logs folder", self.open_logs, kind="secondary").pack(side="right")
        body = tk.Frame(t4, bg=C["card"])
        body.pack(fill="both", expand=True, padx=14, pady=(0, 12))
        fr, self.tree_sess = make_tree(body, [("when", "Started"), ("dur", "Length"), ("good", "Good %"),
                                              ("warn", "Warnings")], [150, 70, 70, 80], height=14)
        fr.pack(side="left", fill="y")
        self.sess_img_lbl = tk.Label(body, text="Select a session", bg=C["card"], fg=C["muted"], font=(FONT, 10))
        self.sess_img_lbl.pack(side="left", fill="both", expand=True, padx=(12, 0))
        self.tree_sess.bind("<<TreeviewSelect>>", self.on_session_select)

        # Compare
        t5 = tk.Frame(self.nb, bg=C["card"])
        self.nb.add(t5, text="Calibrated vs fixed")
        bar = tk.Frame(t5, bg=C["card"])
        bar.pack(fill="x", padx=14, pady=(10, 4))
        tk.Label(bar, text="Front view, default thresholds: baseline recalibrated every session vs a fixed baseline.",
                 font=(FONT, 9), bg=C["card"], fg=C["muted"]).pack(side="left")
        Btn(bar, "Refresh", self.refresh_compare, kind="secondary").pack(side="right")
        self.cmp_text = tk.Text(t5, font=("Consolas", 10), wrap="none", relief="flat", bg=C["tile"], fg=C["text"],
                                padx=10, pady=8, state="disabled")
        self.cmp_text.pack(fill="both", expand=True, padx=14, pady=(0, 12))
        self.nb.bind("<<NotebookTabChanged>>", self.on_tab_changed)

    def build_help(self):
        self.help_page = tk.Frame(self.content, bg=C["bg"])
        self.help_page.grid(row=0, column=0, sticky="nsew")
        card = Card(self.help_page)
        card.pack(fill="both", expand=True)
        txt = tk.Text(card, font=(FONT, 10), wrap="word", relief="flat", bg=C["card"], fg=C["text"], padx=22,
                      pady=16, spacing3=4)
        sb = ttk.Scrollbar(card, orient="vertical", command=txt.yview)
        txt.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        txt.pack(fill="both", expand=True)
        txt.tag_configure("h", font=(FONT, 12, "bold"), foreground=C["accent"], spacing1=12, spacing3=4)
        txt.tag_configure("p", font=(FONT, 10), foreground=C["text"])
        for tag, body in HELP_TEXT:
            txt.insert("end", body + "\n", tag)
        txt.config(state="disabled")

    # ---------- small helpers ----------
    @staticmethod
    def blank_frame(text):
        img = np.zeros((CAM_H, CAM_W, 3), np.uint8)
        img[:] = (24, 34, 45)
        cv2.putText(img, text, (CAM_W // 2 - 110, CAM_H // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (190, 200, 210), 2)
        return img

    @staticmethod
    def to_photo(bgr):
        return ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))

    def toast(self, text, level="info", ms=3200):
        if self._toast_job:
            self.root.after_cancel(self._toast_job)
        self.toast_lbl.config(text=text, bg=LEVEL[level])
        self.toast_lbl.place(relx=1.0, rely=1.0, x=-22, y=-22, anchor="se")
        self.toast_lbl.lift()
        self._toast_job = self.root.after(ms, self.toast_lbl.place_forget)

    def set_status(self, text, level="info"):
        self.banner.configure(text=text, bg=LEVEL[level])

    def set_pill(self, text, color):
        self.pill.configure(text=text, bg=color)

    def cur_view(self):
        return self.view

    def is_personal(self, v):
        """True only if at least one threshold was really personalised (not just defaults kept)."""
        info = self.profile_info[v]
        return bool(info) and any(x == "personal" for x in info.get("status", {}).values())

    def busy(self):
        return self.mode != "idle" or self.pending_eye is not None

    # ---------- navigation ----------
    def go(self, page):
        if page != self.page and self.busy():
            self.toast("Finish or cancel the current run first.", "check")
            return
        self.page = page
        for key, (row, bar, lb) in self.nav.items():
            on = key == page
            for w in (row, lb):
                w.config(bg=C["side_hi"] if on else C["side"])
            bar.config(bg=C["accent"] if on else C["side"])
            lb.config(fg="white" if on else C["side_text"], font=(FONT, 11, "bold" if on else "normal"))
        hints = {"monitor": "Press Start monitoring", "setup": "Press Start personal setup (beta)",
                 "eval": "Choose a test to run"}
        if not self.busy() and page in hints:
            self.set_status(hints[page])
        title, sub = self.PAGES[page]
        self.page_title.config(text=title)
        self.page_sub.config(text=sub)
        for fr in (self.session, self.results_page, self.help_page):
            fr.grid_remove()
        if page in ("monitor", "setup", "eval"):
            self.session.grid()
            for k, f in self.panel.items():
                f.grid() if k == page else f.grid_remove()
            if page == "monitor":
                self.spark_card.pack(fill="x", pady=(10, 0))
            else:
                self.spark_card.pack_forget()
        elif page == "results":
            self.results_page.grid()
            self.refresh_tables()
        else:
            self.help_page.grid()
        self.refresh_buttons()

    def on_view_change(self, v):
        if self.busy():
            self.seg.set(self.view)
            return
        self.view = v
        self.seg.set(v)
        self.build_gauges(v)
        self.subject_var.set(self.next_subject_id(v))
        self.hist_load, self.hist_rate = [], []
        self.draw_sparks()
        self.refresh_setup_panel()
        n = len(VIEW_CFG[v]["states"]) * P_ROUNDS
        secs = n * (lead(v, P_GET_READY) + P_HOLD) + READY_SEC + CALIB_SECONDS
        self.pos_desc.config(text=f"About {secs:.0f} s: {n} short trials in random order "
                                  f"({', '.join(s[0] for s in VIEW_CFG[v]['states'])}).")
        self.cam_note.config(text="Preview only. Nothing is recorded." if v == "front"
                             else "Side view: laptop beside you, ear and shoulder visible.")
        self.refresh_buttons()

    # ---------- panels ----------
    def build_gauges(self, view):
        for w in self.gauge_frame.winfo_children():
            w.destroy()
        self.gauges = []
        tips = {"Leaning in": "Ear distance vs baseline. Grows when you move toward the camera.",
                "Slouching": "Nose-to-shoulder gap vs baseline. Shrinks when your head sinks.",
                "Shoulder tilt": "Change in the angle of the shoulder line.",
                "Head tilt": "Change in the angle of the ear line.",
                "Head forward / sunk": "How far the ear-shoulder angle dropped below your baseline.",
                "Head dropped": "How far the nose-drop ratio rose above your baseline."}
        for label in GAUGE_LABELS[view]:
            g = Gauge(self.gauge_frame, label)
            g.pack(fill="x", pady=(0, 2))
            Tooltip(g, tips.get(label, label))
            self.gauges.append(g)

    def refresh_setup_panel(self):
        v = self.cur_view()
        info = self.profile_info[v]
        st = (info or {}).get("status", {})
        n = sum(1 for x in st.values() if x == "personal")
        if info:
            self.prof_lbl.config(text=f"{v.capitalize()} profile (beta) saved {info.get('created', '')}: "
                                      f"{n} of {len(VIEW_CFG[v]['default'])} limits personalised")
        else:
            self.prof_lbl.config(text=f"{v.capitalize()} profile: none yet (default limits in use)")
        for w in self.thr_frame.winfo_children():
            w.destroy()
        for key, default in VIEW_CFG[v]["default"].items():
            row = tk.Frame(self.thr_frame, bg=C["card"])
            row.pack(fill="x", pady=1)
            tk.Label(row, text=THR_NAMES[key], font=(FONT, 9), bg=C["card"], fg=C["text"], anchor="w"
                     ).pack(side="left")
            personal = st.get(key) == "personal"
            tk.Label(row, text="personal" if personal else "default", font=(FONT, 8, "bold"), fg="white",
                     bg=C["accent"] if personal else "#94a3b8", padx=6).pack(side="right")
            tk.Label(row, text=f"{self.thr[v][key]:.2f}", font=(FONT, 9, "bold"), bg=C["card"], fg=C["text"]
                     ).pack(side="right", padx=8)

    def refresh_buttons(self):
        v = self.cur_view()
        idle = not self.busy()
        mon = self.mode == "monitor"
        test = self.mode in ("eye", "posture", "custom")
        self.btn_start.enable(idle or mon)
        if mon:
            self.btn_start.style("Stop and show results   [Space]", "danger")
        else:
            self.btn_start.style("Start monitoring   [Space]", "primary")
        self.btn_recal.enable(mon)
        self.btn_custom.enable(idle)
        self.btn_reset.enable(idle and self.profile_info[v] is not None)
        self.btn_pos.enable(idle)
        self.btn_eye.enable(idle and v == "front")
        self.id_entry.config(state="normal" if idle else "disabled")
        self.seg.set_enabled(idle)
        if test:
            self.prog_row.pack(fill="x", padx=14, pady=(2, 10), before=self.status_pad)
        else:
            self.prog_row.pack_forget()

    # ---------- results helpers ----------
    def show_result(self, title, text, fig=None):
        self.res_title.config(text=title)
        lines = text.count("\n") + 1
        self.res_text.config(state="normal", height=min(max(lines, 6), 10 if fig is not None else 24))
        self.res_text.delete("1.0", "end")
        self.res_text.insert("1.0", text)
        self.res_text.config(state="disabled")
        if self.fig_canvas is not None:
            self.fig_canvas.get_tk_widget().destroy()
            self.fig_canvas = None
        if fig is not None:
            self.fig_canvas = FigureCanvasTkAgg(fig, master=self.fig_holder)
            self.fig_canvas.draw()
            self.fig_canvas.get_tk_widget().pack(fill="both", expand=True)
        self.go("results")
        self.nb.select(0)

    def on_tab_changed(self, _e=None):
        try:
            name = self.nb.tab(self.nb.select(), "text")
        except tk.TclError:
            return
        if name == "Calibrated vs fixed" and not self._cmp_loaded:
            self.refresh_compare()

    @staticmethod
    def _fill(tree, rows, empty):
        tree.delete(*tree.get_children())
        if not rows:
            tree.insert("", "end", values=(empty,) + ("",) * (len(tree["columns"]) - 1))
            return
        for vals, tag in rows:
            tree.insert("", "end", values=vals, tags=(tag,) if tag else ())

    def refresh_tables(self):
        rows = []
        for view, fn in (("front", SUMMARY_FILE), ("side", SIDE_SUMMARY_FILE)):
            for r in read_csv(fn):
                rows.append(((r.get("date", ""), view, r.get("subject", ""), r.get("frames", ""),
                              r.get("accuracy", ""), r.get("precision", ""), r.get("recall", ""), r.get("f1", "")),
                             "p" if r.get("subject", "").endswith("_P") or "_P_" in r.get("subject", "") else ""))
        rows.sort(key=lambda x: x[0][0], reverse=True)
        self._fill(self.tree_pos, rows, "No posture tests yet")
        rows = []
        for r in read_csv(EYE_RESULT_FILE):
            man = r.get("natural_manual", "")
            rows.append(((r.get("date", ""), r.get("open_ear", ""), f"{r.get('detected', '')}/{r.get('of', '')}",
                          r.get("extras", ""), r.get("stare_false", ""), "-" if man in ("-1", "") else man,
                          r.get("natural_system", "")), ""))
        rows.reverse()
        self._fill(self.tree_eye, rows, "No eye tests yet")
        self.refresh_sessions()
        self._cmp_loaded = False

    def refresh_sessions(self):
        rows = []
        for path in sorted(glob.glob("logs/session_*.csv"), reverse=True):
            try:
                with open(path, newline="") as f:
                    data = list(csv.reader(f))[1:]
                if not data:
                    continue
                dur = float(data[-1][0])
                good = sum(1 for r in data if r[1] == "GOOD")
                bad = sum(1 for r in data if r[1] == "BAD")
                warns = sum(1 for i, r in enumerate(data) if r[1] == "BAD" and (i == 0 or data[i - 1][1] != "BAD"))
                stamp = os.path.basename(path)[8:-4]
                when = f"{stamp[:4]}-{stamp[4:6]}-{stamp[6:8]} {stamp[9:11]}:{stamp[11:13]}"
                rows.append(((when, f"{dur:.0f} s", f"{100 * good / (good + bad):.0f}" if good + bad else "-",
                              warns), ""))
                self._sess_paths = getattr(self, "_sess_paths", {})
                self._sess_paths[when + str(len(rows))] = path
            except Exception:
                continue
        self._sess_list = [p for p in sorted(glob.glob("logs/session_*.csv"), reverse=True)]
        self._fill(self.tree_sess, rows, "No sessions yet")

    def on_session_select(self, _e=None):
        sel = self.tree_sess.selection()
        if not sel:
            return
        idx = self.tree_sess.index(sel[0])
        if idx >= len(getattr(self, "_sess_list", [])):
            return
        png = self._sess_list[idx][:-4] + ".png"
        if not os.path.exists(png):
            self.sess_img_lbl.config(image="", text="No chart saved for this session")
            return
        img = Image.open(png)
        w = 560
        img = img.resize((w, int(img.height * w / img.width)))
        self._sess_img = ImageTk.PhotoImage(img)
        self.sess_img_lbl.config(image=self._sess_img, text="")

    def refresh_compare(self):
        self._cmp_loaded = True
        try:
            out = subprocess.run([sys.executable, "compare_methods.py"], capture_output=True, text=True,
                                 timeout=60, cwd=BASE, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            text = (out.stdout or out.stderr).strip() or "No output."
        except Exception as e:
            text = f"compare_methods.py failed: {e}"
        self.cmp_text.config(state="normal")
        self.cmp_text.delete("1.0", "end")
        self.cmp_text.insert("1.0", text)
        self.cmp_text.config(state="disabled")

    def open_logs(self):
        path = os.path.abspath("logs")
        os.makedirs(path, exist_ok=True)
        try:
            os.startfile(path)
        except AttributeError:
            try:
                subprocess.Popen(["xdg-open", path])
            except Exception:
                self.toast("Open the 'logs' folder inside the project folder.", "info")
        except Exception:
            self.toast("Could not open the folder.", "bad")

    # ---------- ids ----------
    def next_subject_id(self, view):
        n = 0
        path = VIEW_CFG[view]["summary"]
        if os.path.exists(path):
            with open(path) as f:
                n = max(sum(1 for _ in f) - 1, 0)
        return ("S" if view == "front" else "SD") + str(n + 1)

    def unique_subject(self, s, view):
        existing = {r.get("subject") for r in read_csv(VIEW_CFG[view]["summary"])}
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
            self.toast("Could not open the camera. Close other apps that use it.", "bad")
            self.set_status("Could not open the camera.", "bad")
            return False
        self.runner = runner
        self.mode = runner.mode
        self.hist_load, self.hist_rate, self._last_hist = [], [], -1.0
        self.refresh_buttons()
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
        self.set_pill("Idle", C["info"])
        if self._title_warn:
            self._title_warn = False
            self.root.title("Posture & Eye-Strain Monitor")
        for g in self.gauges:
            g.set(0.0, "-")

    def loop(self):
        if self.mode == "idle" or self.cap is None:
            return
        ok, frame = self.cap.read()
        if not ok:
            self.end_camera()
            self.refresh_buttons()
            self.set_status("Camera stopped sending frames.", "bad")
            self.toast("Camera stopped sending frames.", "bad")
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
            disp = cv2.resize(frame, (CAM_W, CAM_H))
        self.photo = self.to_photo(disp)
        self.video.configure(image=self.photo)
        self.set_status(info["message"], info["level"])
        self.eye_lbl.configure(text=info["eye_msg"], fg=LEVEL[info["eye_level"]])
        self.break_lbl.configure(text=info["break_msg"])
        warn = self.mode == "monitor" and info["level"] == "bad"
        if warn != self._title_warn:
            self._title_warn = warn
            self.root.title("WARNING - fix your posture" if warn else "Posture & Eye-Strain Monitor")
        now = time.time()
        if now - self._ui_t >= 0.2:
            self._ui_t = now
            self.update_panels(info)
        if info["new_pw"] or info["new_ew"] or info["beep"]:
            self.root.bell()

    def update_panels(self, info):
        r = self.runner
        if self.mode == "monitor":
            live = r.phase == "LIVE"
            self.set_pill("Monitoring" if live else "Calibrating", C["good"] if live else C["check"])
            g = info.get("gauges") or []
            for i, gw in enumerate(self.gauges):
                if i < len(g):
                    gw.set(g[i][1], g[i][2])
                else:
                    gw.set(0.0, "-")
            lv = info.get("live")
            front = r.view == "front"
            if lv:
                s = int(lv["session_s"])
                self.tiles["time"].set(f"{s // 60:02d}:{s % 60:02d}")
                gp = lv["good_pct"]
                self.tiles["good"].set("-" if gp is None else f"{gp:.0f}%")
                self.tiles["warn"].set(str(lv["warnings"]), C["bad"] if lv["warnings"] else None)
                self.tiles["blinks"].set(str(lv["blinks"]) if front else "-")
                rate = lv["rate"]
                self.tiles["rate"].set("-" if (not front or rate is None) else f"{rate:.0f}",
                                       C["bad"] if (front and rate is not None and rate < LOW_BLINK_RATE) else None)
                self.tiles["eyew"].set(str(lv["eye_warnings"]) if front else "-")
                if lv["session_s"] - self._last_hist >= 0.5 and g:
                    self._last_hist = lv["session_s"]
                    self.hist_load.append((lv["session_s"], max(x[1] for x in g)))
                    if front and rate is not None:
                        self.hist_rate.append((lv["session_s"], rate))
                    del self.hist_load[:-600]
                    del self.hist_rate[:-600]
                self.draw_sparks()
        elif self.mode in ("custom", "posture", "eye"):
            self.set_pill({"custom": "Setup (beta)", "posture": "Posture test", "eye": "Eye test"}[self.mode],
                          C["accent"])
            self.progress["value"] = 100.0 * self.progress_of(r)

    def draw_sparks(self):
        self.spark_load.draw(self.hist_load, 1.5, limit=1.0, color=C["accent"], limit_label="warning",
                             empty="builds up while monitoring")
        if self.view == "front":
            ymax = max([25.0] + [v for _, v in self.hist_rate])
            self.spark_rate.draw(self.hist_rate, ymax, limit=LOW_BLINK_RATE, color=C["info"],
                                 limit_label="low (10/min)", empty="available after 10 s of monitoring")
        else:
            self.spark_rate.draw([], 25.0, empty="blink detection is off in side view")

    def progress_of(self, r):
        now = time.time()
        if r.mode == "posture":
            if r.phase == "TRIAL":
                span = lead(r.view, P_GET_READY) + P_HOLD
                return min((r.ti + min(max(now - r.trial_start, 0.0), span) / span) / len(r.trials), 1.0)
            return 0.0
        if r.mode == "custom":
            steps = CUSTOM_STEPS if r.view == "front" else SIDE_STEPS
            if r.phase == "STEPS":
                span = lead(r.view, C_READY) + C_HOLD
                return min((r.si + min(max(now - r.step_start, 0.0), span) / span) / len(steps), 1.0)
            return 0.0
        t = 0.0 if r.phase_start is None else max(now - r.phase_start, 0.0)
        if r.phase == "CALIB":
            return 0.05
        if r.phase == "PROMPT":
            return 0.1 + 0.5 * min(t / r.prompted_len, 1.0)
        if r.phase == "STARE":
            return 0.6 + 0.2 * min(t / STARE_SEC, 1.0)
        if r.phase == "NATURAL":
            return 0.8 + 0.2 * min(t / NATURAL_SEC, 1.0)
        return 0.0

    # ---------- monitoring ----------
    def key_space(self, _e):
        if self.page == "monitor" and not isinstance(self.root.focus_get(), (tk.Entry, tk.Text)):
            self.toggle_monitor()

    def key_recal(self, _e):
        if self.page == "monitor" and not isinstance(self.root.focus_get(), (tk.Entry, tk.Text)):
            self.recalibrate()

    def toggle_monitor(self):
        if self.mode == "monitor":
            self.stop_monitor()
        else:
            self.start_monitor()

    def start_monitor(self):
        if not self.busy():
            v = self.cur_view()
            self.build_gauges(v)
            self.begin(Monitor(dict(self.thr[v]), self.is_personal(v), v))

    def recalibrate(self):
        if self.mode == "monitor":
            self.runner.recalibrate(time.time())
            self.toast("Recalibrating: sit straight and still.", "info")

    def stop_monitor(self):
        if self.mode != "monitor":
            return
        mon = self.runner
        self.end_camera()
        self.refresh_buttons()
        self.set_status("Session ended.")
        samples = mon.samples
        if not samples:
            self.toast("Stopped before calibration finished, so there is no data.", "check")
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
        fig = Figure(figsize=(6.4, 3.2), dpi=100)
        a1 = fig.add_subplot(211 if front else 111)
        a1.step(t, good, where="post", color="#16a34a")
        a1.fill_between(t, good, step="post", alpha=0.25, color="#16a34a")
        a1.set_yticks([0, 1])
        a1.set_yticklabels(["Not good", "Good"])
        a1.set_title("Posture over time", fontsize=10)
        if front:
            a2 = fig.add_subplot(212, sharex=a1)
            if rt:
                a2.plot([x for x, _ in rt], [y for _, y in rt], color="#0f766e", label="Blinks per minute")
            a2.axhline(LOW_BLINK_RATE, color="#dc2626", linestyle="--", label=f"Low-rate limit ({LOW_BLINK_RATE}/min)")
            a2.set_xlabel("Time (s)")
            a2.set_ylabel("Blinks/min")
            a2.legend(loc="upper right", fontsize=8)
            a2.set_title("Blink rate", fontsize=10)
        else:
            a1.set_xlabel("Time (s)")
        fig.tight_layout()
        fig.savefig(f"logs/session_{stamp}.png")
        self.toast("Session saved.", "good")
        self.show_result("Session results", text, fig)

    # ---------- personalisation ----------
    def start_custom(self):
        if not self.busy():
            self.build_gauges(self.cur_view())
            self.begin(Customize() if self.cur_view() == "front" else CustomizeSide())

    def reset_profile(self):
        if self.busy():
            return
        v = self.cur_view()
        try:
            os.remove(PROFILE_FILES[v])
        except OSError:
            pass
        self.thr[v], self.profile_info[v] = load_profile(v)
        self.refresh_setup_panel()
        self.refresh_buttons()
        self.toast(f"{v.capitalize()} profile deleted. Default limits are active.", "info")

    # ---------- evaluation mode (inside this window) ----------
    def start_posture_test(self):
        if self.busy():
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
        if self.busy():
            return
        if self.cur_view() != "front":
            self.toast("The eye test needs the Front view. Select Front first.", "check")
            return
        self.begin(EyeTest())

    def cancel_test(self):
        if self.mode in ("eye", "posture", "custom"):
            self.end_camera()
            self.refresh_buttons()
            self.set_status("Cancelled. Nothing was saved.")
            self.toast("Cancelled. Nothing was saved.", "info")

    def finish_test(self):
        runner = self.runner
        kind = self.mode
        self.end_camera()
        if kind == "custom":
            v = runner.view
            text = runner.save_and_report()
            self.thr[v], self.profile_info[v] = load_profile(v)
            self.refresh_setup_panel()
            self.refresh_buttons()
            self.toast(f"{v.capitalize()} profile saved (beta).", "good")
            self.show_result("Personal setup results (beta)", text)
        elif kind == "posture":
            self.refresh_buttons()
            self.subject_var.set(self.next_subject_id(runner.view))
            self.toast("Posture test finished. Results saved.", "good")
            self.show_result("Posture test results", runner.result())
        else:
            self.pending_eye = runner
            self.refresh_buttons()
            self.set_status("Eye test finished. Enter the number of blinks you counted in Step 4.", "check")
            self.blink_var.set("")
            self.input_card.grid()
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
            self.toast("Please enter a whole number, or leave it empty to skip.", "bad")
            return
        runner = self.pending_eye
        self.pending_eye = None
        self.input_card.grid_remove()
        self.refresh_buttons()
        self.toast("Eye test results saved.", "good")
        self.show_result("Eye test results", runner.result(manual))

    def on_close(self):
        self.mode = "idle"
        if self.cap:
            self.cap.release()
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    App(root)
    root.mainloop()
