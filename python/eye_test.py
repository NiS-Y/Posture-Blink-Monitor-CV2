import os
os.environ["GLOG_minloglevel"] = "2"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import time, csv, datetime
import numpy as np
import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from posture_v3 import get_ear, FACE_MODEL, BLINK_RATIO, MIN_CLOSED_FRAMES, MAX_CLOSED_FRAMES

CALIB_SEC = 4
N_PROMPTS = 10
LEAD_SEC = 2.0          # wait before first prompt
PROMPT_GAP = 3.0        # seconds between prompts
RESP_WINDOW = 2.0       # a blink within this time after a prompt counts as detected
STARE_SEC = 20
NATURAL_SEC = 30
RESULT_FILE = "eye_test_results.csv"


class BlinkDetector:
    def __init__(self):
        self.closed = 0
        self.last_blink = -1.0

    def update(self, ear, open_ear):
        now = time.time()
        if ear is None:
            self.closed = 0
            return False
        if ear < BLINK_RATIO * open_ear:
            self.closed += 1
            return False
        blink = (MIN_CLOSED_FRAMES <= self.closed <= MAX_CLOSED_FRAMES
                 and now - self.last_blink > 0.3)
        if blink:
            self.last_blink = now
        self.closed = 0
        return blink


def put(frame, text, y, color=(255, 255, 255), scale=0.7):
    cv2.putText(frame, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2)


def main():
    face = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=FACE_MODEL),
        running_mode=vision.RunningMode.VIDEO, num_faces=1))
    cap = cv2.VideoCapture(0)

    prompt_times = [LEAD_SEC + i * PROMPT_GAP for i in range(N_PROMPTS)]
    prompted_len = LEAD_SEC + N_PROMPTS * PROMPT_GAP + 1

    phase = "WAIT"
    phase_start = 0.0
    t0 = time.time()
    last_ts = -1
    calib_ears = []
    open_ear = None
    det = BlinkDetector()
    ev_prompt, ev_stare, ev_natural = [], [], []
    min_ear_stare = 1.0
    aborted = False

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Camera not found")
            break
        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        now = time.time()

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ts = max(int((now - t0) * 1000), last_ts + 1)
        last_ts = ts
        res = face.detect_for_video(img, ts)

        ear = None
        if res.face_landmarks:
            ear = get_ear(res.face_landmarks[0], w, h)

        t = now - phase_start

        if phase == "WAIT":
            put(frame, "EYE TEST: sit normally, face the camera.", 30, (0, 255, 255))
            put(frame, "Press SPACE to start (Q = quit)", 60, (0, 255, 255))

        elif phase == "CALIB":
            if ear is not None:
                calib_ears.append(ear)
            put(frame, f"Step 1/4  Calibrating - eyes open, look at screen: {max(CALIB_SEC - t, 0):.1f}s", 30, (0, 255, 255))
            if t >= CALIB_SEC:
                if len(calib_ears) < 10:
                    print("Face not visible during calibration. Restart.")
                    aborted = True
                    break
                open_ear = float(np.percentile(calib_ears, 80))
                print(f"Open-eye EAR = {open_ear:.3f}, blink threshold = {BLINK_RATIO * open_ear:.3f}")
                det = BlinkDetector()
                phase, phase_start = "PROMPT", now

        elif phase == "PROMPT":
            if det.update(ear, open_ear):
                ev_prompt.append(t)
            active = any(pt <= t <= pt + 0.6 for pt in prompt_times)
            idx = sum(1 for pt in prompt_times if t >= pt)
            put(frame, f"Step 2/4  Blink ONCE each time you see BLINK. Prompt {min(idx, N_PROMPTS)}/{N_PROMPTS}", 30, (0, 255, 255), 0.6)
            put(frame, "Otherwise keep your eyes open.", 60, (0, 255, 255), 0.6)
            if active:
                put(frame, "BLINK NOW", h // 2, (0, 0, 255), 2.0)
            if t >= prompted_len:
                det = BlinkDetector()
                phase, phase_start = "STARE", now

        elif phase == "STARE":
            if det.update(ear, open_ear):
                ev_stare.append(t)
            if ear is not None:
                min_ear_stare = min(min_ear_stare, ear)
            put(frame, f"Step 3/4  STARE - do NOT blink: {max(STARE_SEC - t, 0):.0f}s", 30, (0, 0, 255))
            put(frame, f"Detected blinks: {len(ev_stare)}", 60, (255, 255, 255), 0.6)
            if t >= STARE_SEC:
                det = BlinkDetector()
                phase, phase_start = "NATURAL", now

        elif phase == "NATURAL":
            if det.update(ear, open_ear):
                ev_natural.append(t)
            put(frame, f"Step 4/4  Blink NATURALLY and COUNT your blinks: {max(NATURAL_SEC - t, 0):.0f}s", 30, (0, 255, 0), 0.6)
            put(frame, "(you will type your count afterwards)", 60, (0, 255, 0), 0.6)
            if t >= NATURAL_SEC:
                phase = "DONE"
                break

        if ear is not None and open_ear is not None:
            put(frame, f"EAR {ear:.2f} (blink < {BLINK_RATIO * open_ear:.2f})", h - 15, (255, 255, 255), 0.5)

        cv2.imshow("Eye test", frame)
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

    # ---------- results ----------
    detected = sum(1 for pt in prompt_times if any(pt <= e <= pt + RESP_WINDOW for e in ev_prompt))
    extras = len(ev_prompt) - detected
    recall = detected / N_PROMPTS
    precision = detected / (detected + extras) if (detected + extras) else 0.0

    try:
        manual = int(input("\nHow many times did you blink in Step 4? Type the number: "))
    except ValueError:
        manual = -1

    print("\n===== EYE TEST RESULTS =====")
    print(f"Prompted blinks detected : {detected}/{N_PROMPTS}  (recall = {recall:.0%})")
    print(f"Extra / double detections: {extras}  (precision = {precision:.0%})")
    print(f"Stare test false blinks  : {len(ev_stare)} in {STARE_SEC}s  (lowest EAR seen: {min_ear_stare:.2f})")
    if manual >= 0:
        print(f"Natural blinking         : you counted {manual}, system counted {len(ev_natural)}")

    new = not os.path.exists(RESULT_FILE)
    with open(RESULT_FILE, "a", newline="") as f:
        wr = csv.writer(f)
        if new:
            wr.writerow(["date", "open_ear", "detected", "of", "extras", "stare_false", "natural_manual", "natural_system"])
        wr.writerow([datetime.datetime.now().strftime("%Y-%m-%d %H:%M"), round(open_ear, 3),
                     detected, N_PROMPTS, extras, len(ev_stare), manual, len(ev_natural)])
    print(f"Saved to {RESULT_FILE}")


if __name__ == "__main__":
    main()
