import random

import mlflow
import numpy as np
import torch
import torch.nn as nn

from pathlib import Path
from torch.optim import Adam

from pytorch_model import create_model
from pytorch_preprocessing import create_dataloader


SEED = 42
LEARNING_RATE = 0.001
BATCH_SIZE = 32
EPOCHS = 5
WEIGHT_DECAY = 0.0001

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def create_training_components():
    model = create_model().to(DEVICE)

    criterion = nn.CrossEntropyLoss()

    optimizer = Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    return model, criterion, optimizer

def train_one_epoch(model, loader, criterion, optimizer):
    model.train()

    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)
        correct += (outputs.argmax(dim=1) == labels).sum().item()
        total += labels.size(0)

    return total_loss / total, correct / total


def validate_one_epoch(model, loader, criterion):
    model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)
            loss = criterion(outputs, labels)

            total_loss += loss.item() * images.size(0)
            correct += (outputs.argmax(dim=1) == labels).sum().item()
            total += labels.size(0)

    return total_loss / total, correct / total

def train_model():
    set_seed()

    train_loader = create_dataloader(
        "training",
        batch_size=BATCH_SIZE
    )

    validation_loader = create_dataloader(
        "validation",
        batch_size=BATCH_SIZE
    )

    model, criterion, optimizer = create_training_components()

    Path("models").mkdir(exist_ok=True)

    mlflow.set_experiment("Food11_PyTorch_Experiments")

    best_val_loss = float("inf")

    with mlflow.start_run(run_name="mobilenetv2_baseline"):
        mlflow.log_params({
            "architecture": "MobileNetV2",
            "learning_rate": LEARNING_RATE,
            "batch_size": BATCH_SIZE,
            "epochs": EPOCHS,
            "weight_decay": WEIGHT_DECAY,
            "seed": SEED,
            "optimizer": "Adam"
        })

        for epoch in range(EPOCHS):
            train_loss, train_acc = train_one_epoch(
                model,
                train_loader,
                criterion,
                optimizer
            )

            val_loss, val_acc = validate_one_epoch(
                model,
                validation_loader,
                criterion
            )

            mlflow.log_metrics({
                "train_loss": train_loss,
                "train_accuracy": train_acc,
                "val_loss": val_loss,
                "val_accuracy": val_acc
            }, step=epoch + 1)

            print(
                f"Epoch {epoch + 1}/{EPOCHS} | "
                f"Train Loss: {train_loss:.4f} | "
                f"Train Acc: {train_acc:.4f} | "
                f"Val Loss: {val_loss:.4f} | "
                f"Val Acc: {val_acc:.4f}"
            )

            if val_loss < best_val_loss:
                best_val_loss = val_loss

                torch.save(
                    model.state_dict(),
                    "models/best_pytorch_model.pth"
                )

        mlflow.log_metric("best_val_loss", best_val_loss)
        mlflow.log_artifact("models/best_pytorch_model.pth")

if __name__ == "__main__":
    train_model()