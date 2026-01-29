import torch
from torch.utils.data import DataLoader
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as T

from model import AgriVisionNet
from dataset import CottonDataset

# ------------------------
# Device
# ------------------------
device = "cuda" if torch.cuda.is_available() else "cpu"

# ------------------------
# Data Transforms
# ------------------------
train_tfms = T.Compose([
    T.RandomResizedCrop(224),
    T.RandomRotation(25),
    T.ColorJitter(brightness=0.3, contrast=0.3),
    T.RandomHorizontalFlip(),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225])
])

# ------------------------
# Dataset & Loader
# ------------------------
train_ds = CottonDataset(
    root_dir="dataset/train",
    csv_file="dataset/health_labels.csv",
    transform=train_tfms
)

train_dl = DataLoader(train_ds, batch_size=16, shuffle=True)

# ------------------------
# Model
# ------------------------
model = AgriVisionNet().to(device)

phase_loss_fn = nn.CrossEntropyLoss()
health_loss_fn = nn.BCEWithLogitsLoss()

optimizer = optim.Adam(model.parameters(), lr=1e-4)

# ------------------------
# Training Loop
# ------------------------
EPOCHS = 5  # keep small for dummy data

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0

    for images, phase_labels, health_labels in train_dl:
        images = images.to(device)
        phase_labels = phase_labels.to(device)
        health_labels = health_labels.float().to(device)

        phase_logits, health_logits = model(images)

        loss_phase = phase_loss_fn(phase_logits, phase_labels)
        loss_health = health_loss_fn(
            health_logits.squeeze(), health_labels
        )

        loss = loss_phase + 0.5 * loss_health

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f"Epoch [{epoch+1}/{EPOCHS}] - Loss: {total_loss:.4f}")

# ------------------------
# Save Model
# ------------------------
torch.save(model.state_dict(), "agrivision_model.pth")
print("✅ Model saved as agrivision_model.pth")
