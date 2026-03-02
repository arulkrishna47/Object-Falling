import torch
import torch.nn as nn
import torch.nn.functional as F

class FallModel(nn.Module):
    def __init__(self, num_classes=2, frames_per_clip=8):
        super().__init__()

        self.frames_per_clip = frames_per_clip

        # -------- CNN for single frame --------
        self.cnn = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        # -------- Auto feature size detection --------
        with torch.no_grad():
            dummy = torch.zeros(1, 3, 112, 112)
            cnn_out = self.cnn(dummy)
            self.feature_size = cnn_out.view(1, -1).size(1)

        # -------- Classifier --------
        self.fc = nn.Linear(self.feature_size, num_classes)

    def forward(self, x):
        # x: (B, T, C, H, W)
        B, T, C, H, W = x.shape

        x = x.view(B * T, C, H, W)
        x = self.cnn(x)
        x = x.reshape(B, T, -1)

        # Temporal average pooling
        x = x.mean(dim=1)

        x = self.fc(x)
        return x