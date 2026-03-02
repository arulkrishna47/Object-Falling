import os
import cv2
import torch
import numpy as np
from model import FallModel

# ---------------- CONFIG ----------------
FRAMES_PER_CLIP = 8        # MUST match training
IMAGE_SIZE = 112
NUM_CLASSES = 2

# ---------------- DEVICE ----------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# ---------------- PATHS ----------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))      # src/
PROJECT_DIR = os.path.dirname(os.path.dirname(BASE_DIR))  # object falling/

VIDEO_DIR = os.path.join(PROJECT_DIR, "up_to_skill", "test_videos")
MODEL_PATH = os.path.join(PROJECT_DIR, "models", "fall_detection_model.pth")

# ---------------- LOAD MODEL ----------------
model = FallModel(num_classes=NUM_CLASSES, frames_per_clip=FRAMES_PER_CLIP)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.to(device)
model.eval()
print("Model loaded successfully")

# ---------------- PREDICT FUNCTION ----------------
def predict_video(video_path):
    cap = cv2.VideoCapture(video_path)
    frames = []
    clip_preds = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.resize(frame, (IMAGE_SIZE, IMAGE_SIZE))
        frame = frame.astype("float32") / 255.0
        frames.append(frame)

        if len(frames) == FRAMES_PER_CLIP:
            clip = torch.tensor(
                np.array(frames)
            ).permute(0, 3, 1, 2).unsqueeze(0).to(device)

            with torch.no_grad():
                output = model(clip)
                pred = torch.argmax(output, dim=1).item()
                clip_preds.append(pred)

            frames = []

    cap.release()

    if len(clip_preds) == 0:
        return "NO_FRAMES"

    final_pred = max(set(clip_preds), key=clip_preds.count)
    return "FALLING" if final_pred == 0 else "NORMAL"

# ---------------- RUN ON ALL VIDEOS ----------------
print("\nPredictions:\n")

for video in os.listdir(VIDEO_DIR):
    video_path = os.path.join(VIDEO_DIR, video)

    if not video.lower().endswith((".mp4", ".avi", ".mov")):
        continue

    result = predict_video(video_path)
    print(f"{video} → {result}")