"""
Funciones de entrenamiento y evaluación para la CNN.
Advertencia: el modelo solo identifica patrones visuales y no reemplaza una evaluación dermatológica profesional.
"""
from pathlib import Path
from typing import Dict, Tuple

import torch
from sklearn.metrics import classification_report
from torch import nn, optim
from torch.utils.data import DataLoader

from model.cnn import SimpleSkinCNN
from utils.data import CLASS_NAMES


def train_one_epoch(model: nn.Module, loader: DataLoader, criterion, optimizer, device) -> float:
    model.train()
    running_loss = 0.0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * images.size(0)
    return running_loss / len(loader.dataset)


def evaluate(model: nn.Module, loader: DataLoader, criterion, device) -> Tuple[float, float, Dict]:
    model.eval()
    running_loss = 0.0
    correct = 0
    y_true, y_pred = [], []
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            running_loss += loss.item() * images.size(0)
            preds = torch.argmax(outputs, dim=1)
            correct += (preds == labels).sum().item()
            y_true.extend(labels.cpu().tolist())
            y_pred.extend(preds.cpu().tolist())

    avg_loss = running_loss / len(loader.dataset)
    accuracy = correct / len(loader.dataset)
    report = classification_report(y_true, y_pred, target_names=CLASS_NAMES, zero_division=0, output_dict=True)
    return avg_loss, accuracy, report


def fit(
    data_dir: str,
    epochs: int = 5,
    batch_size: int = 32,
    lr: float = 1e-3,
    num_workers: int = 2,
    device_str: str = "cpu",
    checkpoint_path: str = "artifacts/skin_cnn.pt",
):
    """Entrena el modelo y guarda un checkpoint con pesos y metadatos."""

    from utils.data import build_dataloaders  # import tardío para evitar ciclos

    device = torch.device(device_str)
    train_loader, val_loader, test_loader = build_dataloaders(data_dir, batch_size, num_workers)

    model = SimpleSkinCNN(num_classes=len(CLASS_NAMES)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    best_val_loss = float("inf")
    checkpoint = Path(checkpoint_path)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(epochs):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc, val_report = evaluate(model, val_loader, criterion, device)
        print(
            f"Epoch {epoch+1}/{epochs} | "
            f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}"
        )
        torch.save(
            {
                "model_state": model.state_dict(),
                "class_names": CLASS_NAMES,
                "val_report": val_report,
            },
            checkpoint,
        )

    test_loss, test_acc, test_report = evaluate(model, test_loader, criterion, device)
    print(f"Test Loss: {test_loss:.4f} | Test Acc: {test_acc:.4f}")
    return model, {"val_report": val_report, "test_report": test_report, "test_acc": test_acc}
