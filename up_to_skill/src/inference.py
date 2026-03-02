import os
import cv2
import torch
import numpy as np
from model import FallModel

FRAMES_PER_CLIP = 16
IMAGE_SIZE = 112

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(os.path.dirname(BASE_DIR))
MODEL_PATH = os.path.join(PROJECT_DIR, "models", "fall_detection_model.pth")

model = FallModel(num_classes=2, frames_per_clip=FRAMES_PER_CLIP).to(device)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.eval()

cap = cv2.VideoCapture(0)
frames = []

while True:
    ret, frame = cap.read()
    if not ret:
        break

    img = cv2.resize(frame, (IMAGE_SIZE, IMAGE_SIZE))
    img = img.astype("float32") / 255.0
    frames.append(img)

    if len(frames) == FRAMES_PER_CLIP:
        input_tensor = torch.tensor(
            np.array(frames)
        ).permute(0, 3, 1, 2).unsqueeze(0).to(device)

        with torch.no_grad():
            output = model(input_tensor)
            pred = torch.argmax(output, dim=1).item()

        label = "FALLING" if pred == 0 else "NORMAL"
        color = (0, 0, 255) if pred == 0 else (0, 255, 0)

        cv2.putText(frame, label, (40, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

        frames = []

    cv2.imshow("Fall Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()