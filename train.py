import argparse
import os
import time
import copy

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from torch.optim.lr_scheduler import ReduceLROnPlateau
from sklearn.model_selection import train_test_split

from model import build_model

IMG_SIZE    = 64
BATCH_SIZE  = 32
EPOCHS      = 50
LR          = 1e-3
PATIENCE    = 5
VAL_SPLIT   = 0.2
DEVICE      = "cuda" if torch.cuda.is_available() else "cpu"
NUM_WORKERS = 0

TRAIN_TRANSFORMS = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

VAL_TRANSFORMS = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def get_dataloaders(data_dir: str):
    train_dataset_full = datasets.ImageFolder(data_dir, transform=TRAIN_TRANSFORMS)
    val_dataset_full   = datasets.ImageFolder(data_dir, transform=VAL_TRANSFORMS)

    targets = train_dataset_full.targets
    train_idx, val_idx = train_test_split(
        list(range(len(targets))),
        test_size=VAL_SPLIT,
        stratify=targets,
        random_state=42,
    )

    train_ds = Subset(train_dataset_full, train_idx)
    val_ds   = Subset(val_dataset_full,   val_idx)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=NUM_WORKERS, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)

    print(f"Classes ({len(train_dataset_full.classes)}): {train_dataset_full.classes}")
    print(f"Train samples: {len(train_idx)} | Val samples: {len(val_idx)}")
    return train_loader, val_loader, train_dataset_full.classes


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = running_correct = 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss    += loss.item() * images.size(0)
        running_correct += (outputs.argmax(1) == labels).sum().item()
    return running_loss / len(loader.dataset), running_correct / len(loader.dataset)


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss = running_correct = 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)
        running_loss    += loss.item() * images.size(0)
        running_correct += (outputs.argmax(1) == labels).sum().item()
    return running_loss / len(loader.dataset), running_correct / len(loader.dataset)


def train(data_dir: str, save_path: str = "models/arsl_cnn.pth", epochs: int = EPOCHS):
    train_loader, val_loader, class_names = get_dataloaders(data_dir)

    model     = build_model(num_classes=len(class_names), device=DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", patience=2, factor=0.5)

    best_val_acc = 0.0
    best_weights = copy.deepcopy(model.state_dict())
    patience_ctr = 0

    print(f"\nTraining on {DEVICE}  |  {epochs} max epochs  |  early-stop patience={PATIENCE}\n")
    print(f"{'Epoch':>6}  {'Train Loss':>10}  {'Train Acc':>9}  {'Val Loss':>8}  {'Val Acc':>8}  {'LR':>8}  {'Time':>6}")
    print("-" * 72)

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, DEVICE)
        val_loss,   val_acc   = evaluate(model, val_loader, criterion, DEVICE)
        scheduler.step(val_loss)

        current_lr = optimizer.param_groups[0]["lr"]
        elapsed    = time.time() - t0
        print(f"{epoch:>6}  {train_loss:>10.4f}  {train_acc:>9.4f}  {val_loss:>8.4f}  {val_acc:>8.4f}  {current_lr:>8.6f}  {elapsed:>5.1f}s")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_weights = copy.deepcopy(model.state_dict())
            patience_ctr = 0
        else:
            patience_ctr += 1

        if patience_ctr >= PATIENCE:
            print(f"\nEarly stopping at epoch {epoch}. Best val accuracy: {best_val_acc:.4f}")
            break

    model.load_state_dict(best_weights)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save({
        "model_state_dict": model.state_dict(),
        "class_names":      class_names,
        "num_classes":      len(class_names),
        "img_size":         IMG_SIZE,
    }, save_path)
    print(f"\nBest model saved to: {save_path}  (val_acc={best_val_acc:.4f})")
    return model, class_names


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir",  type=str, default="dataset")
    parser.add_argument("--save_path", type=str, default="models/arsl_cnn.pth")
    parser.add_argument("--epochs",    type=int, default=EPOCHS)
    args = parser.parse_args()
    train(args.data_dir, args.save_path, args.epochs)
