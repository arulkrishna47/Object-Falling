import os
import torch
from torch.utils.data import DataLoader
from dataset_loader import FallDataset
from model import FallModel

def main():
    BATCH_SIZE = 2
    EPOCHS = 5
    LR = 0.0001
    FRAMES_PER_CLIP = 16

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    PROJECT_DIR = os.path.dirname(os.path.dirname(BASE_DIR))

    DATASET_DIR = os.path.join(PROJECT_DIR, "up_to_skill", "dataset", "train")
    MODEL_DIR = os.path.join(PROJECT_DIR, "models")
    os.makedirs(MODEL_DIR, exist_ok=True)

    dataset = FallDataset(DATASET_DIR, frames_per_clip=FRAMES_PER_CLIP)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)

    model = FallModel(num_classes=2, frames_per_clip=FRAMES_PER_CLIP).to(device)
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        valid = 0

        for clips, labels in loader:
            if clips is None or labels is None:
                continue

            clips = clips.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = model(clips)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            valid += 1

        print(f"Epoch [{epoch+1}/{EPOCHS}] Loss: {total_loss/valid:.4f}")

    save_path = os.path.join(MODEL_DIR, "fall_detection_model.pth")
    torch.save(model.state_dict(), save_path)
    print("Model saved at:", save_path)

if __name__ == "__main__":
    main()