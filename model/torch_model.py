"""
model/torch_model.py
PyTorch CNN architecture — same structure used for training and inference.
"""

import torch
import torch.nn as nn


class IntelCNN(nn.Module):
    """
    Custom CNN for Intel Image Classification (6 classes).
    Architecture: 3 Conv blocks → GlobalAvgPool → FC layers
    """

    def __init__(self, num_classes: int = 6):
        super(IntelCNN, self).__init__()

        # Block 1
        self.block1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),          # 150 → 75
            nn.Dropout2d(0.2)
        )

        # Block 2
        self.block2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),          # 75 → 37
            nn.Dropout2d(0.2)
        )

        # Block 3
        self.block3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),          # 37 → 18
            nn.Dropout2d(0.3)
        )

        # Global Average Pooling
        self.gap = nn.AdaptiveAvgPool2d((1, 1))   # → (128, 1, 1)

        # Fully Connected
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.gap(x)
        x = self.classifier(x)
        return x


def build_model(num_classes: int = 6) -> IntelCNN:
    return IntelCNN(num_classes=num_classes)
