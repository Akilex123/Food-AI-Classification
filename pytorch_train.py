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

if __name__ == "__main__":
    set_seed()

    model, criterion, optimizer = create_training_components()

    print("Device:", DEVICE)
    print("Model:", type(model).__name__)
    print("Loss:", type(criterion).__name__)
    print("Optimizer:", type(optimizer).__name__)