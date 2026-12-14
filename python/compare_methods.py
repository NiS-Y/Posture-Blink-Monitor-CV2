import csv

SH, HD, LEAN, SLOUCH = 4.0, 4.0, 1.08, 0.87
REF_SESSION = "S1"      # the fixed method is calibrated once, on this session

rows = list(csv.DictReader(open("posture_test_frames.csv")))
for r in rows:
    for k in r:
        if k not in ("subject", "state", "issues"):
            r[k] = float(r[k])

KEYS = ["shoulder_tilt", "head_tilt", "lean", "slouch"]


def classify(r, ref):
    issues = []
    lean = r["lean"] / ref["lean"]
    slouch = r["slouch"] / ref["slouch"]
    if lean > LEAN:
        issues.append("Leaning in")
    elif slouch < SLOUCH:
        issues.append("Slouching")
    if abs(r["shoulder_tilt"] - ref["shoulder_tilt"]) > SH:
        issues.append("Shoulder tilt")
    if abs(r["head_tilt"] - ref["head_tilt"]) > HD:
        issues.append("Head tilt")
    return issues


ref_rows = [r for r in rows if r["subject"] == REF_SESSION and r["state"] == "Straight"]
fixed_ref = {k: sum(r[k] for r in ref_rows) / len(ref_rows) for k in KEYS}


def evaluate(session_rows, use_calibration):
    tp = fp = fn = tn = 0
    for r in session_rows:
        ref = {k: r["b_" + k] for k in KEYS} if use_calibration else fixed_ref
        pred_bad = bool(classify(r, ref))
        true_bad = r["state"] != "Straight"
        if true_bad and pred_bad: tp += 1
        elif true_bad: fn += 1
        elif pred_bad: fp += 1
        else: tn += 1
    n = tp + fp + fn + tn
    acc = (tp + tn) / n
    prec = tp / (tp + fp) if tp + fp else 0
    rec = tp / (tp + fn) if tp + fn else 0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0
    far = fp / (fp + tn) if fp + tn else 0
    return acc, prec, rec, f1, far


print(f"Fixed method = calibrated once on session {REF_SESSION}, never recalibrated")
print("Calibrated method = new baseline at the start of every session\n")
print(f"{'session':8s}{'method':13s}{'acc':>6s}{'prec':>7s}{'recall':>8s}{'F1':>6s}{'false-alarm rate':>18s}")
for s in sorted(set(r["subject"] for r in rows)):
    sr = [r for r in rows if r["subject"] == s]
    for name, cal in (("calibrated", True), ("fixed", False)):
        a, p, rc, f1, far = evaluate(sr, cal)
        print(f"{s:8s}{name:13s}{a:6.2f}{p:7.2f}{rc:8.2f}{f1:6.2f}{far * 100:17.0f}%")
