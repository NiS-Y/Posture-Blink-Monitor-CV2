import os, urllib.request

os.makedirs("models", exist_ok=True)
base = "https://storage.googleapis.com/mediapipe-models/"
files = {
    "pose_landmarker_lite.task": base + "pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task",
    "face_landmarker.task": base + "face_landmarker/face_landmarker/float16/latest/face_landmarker.task",
}
for name, url in files.items():
    path = os.path.join("models", name)
    if not os.path.exists(path):
        print("Downloading", name, "...")
        urllib.request.urlretrieve(url, path)
print("Done. Files in models/:", os.listdir("models"))
