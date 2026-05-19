"""
model/train_torch.py — Train PyTorch CNN on Intel Image Classification Dataset
Dataset: https://www.kaggle.com/datasets/puneet6060/intel-image-classification
After downloading, set DATASET_PATH below.

Run: python model/train_torch.py
Output: model/bestmodel.pth
"""

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from model.torch_model import build_model

# ─── Config ──────────────────────────────────────────────────────────────────
DATASET_PATH = "dataset"
IMG_SIZE = 150
BATCH_SIZE = 32
EPOCHS = 30
NUM_CLASSES = 6
MODEL_SAVE_PATH = "model/bestmodel.pth"
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

print(f"Using device: {DEVICE}")

# ─── Data Transforms ─────────────────────────────────────────────────────────
train_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
])

val_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
])

# ─── Dataset & DataLoader ─────────────────────────────────────────────────────
train_dataset = datasets.ImageFolder(
    os.path.join(DATASET_PATH, "seg_train", "seg_train"),
    transform=train_transform
)
val_dataset = datasets.ImageFolder(
    os.path.join(DATASET_PATH, "seg_test", "seg_test"),
    transform=val_transform
)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

print(f"Classes: {train_dataset.classes}")
print(f"Train samples: {len(train_dataset)} | Val samples: {len(val_dataset)}")

# ─── Model, Loss, Optimizer ───────────────────────────────────────────────────
model = build_model(num_classes=NUM_CLASSES).to(DEVICE)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=3)

# ─── Training Loop ────────────────────────────────────────────────────────────
best_val_acc = 0.0

for epoch in range(1, EPOCHS + 1):
    # Train
    model.train()
    train_loss, train_correct = 0.0, 0

    for images, labels in train_loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        train_loss += loss.item() * images.size(0)
        train_correct += (outputs.argmax(1) == labels).sum().item()

    train_loss /= len(train_dataset)
    train_acc = train_correct / len(train_dataset)

    # Validate
    model.eval()
    val_loss, val_correct = 0.0, 0

    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)
            loss = criterion(outputs, labels)
            val_loss += loss.item() * images.size(0)
            val_correct += (outputs.argmax(1) == labels).sum().item()

    val_loss /= len(val_dataset)
    val_acc = val_correct / len(val_dataset)

    scheduler.step(val_loss)

    print(f"Epoch [{epoch:02d}/{EPOCHS}] "
          f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | "
          f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}")

    # Save best model
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save(model.state_dict(), MODEL_SAVE_PATH)
        print(f"  ✅ Best model saved (val_acc={val_acc:.4f})")

print(f"\nTraining complete. Best Val Accuracy: {best_val_acc:.4f}")
print(f"Model saved to {MODEL_SAVE_PATH}")
