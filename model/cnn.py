"""
Definición de una CNN sencilla para análisis de piel.
No es un dispositivo médico y no ofrece diagnósticos.
"""
from typing import Tuple

import torch
from torch import nn

from utils.data import CLASS_NAMES


class SimpleSkinCNN(nn.Module):
    def __init__(self, num_classes: int = len(CLASS_NAMES)):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(128 * 28 * 28, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)


def load_model(weights_path: str, device: torch.device) -> Tuple[SimpleSkinCNN, list]:
    """Carga el modelo y los nombres de clase."""
    model = SimpleSkinCNN()
    state = torch.load(weights_path, map_location=device)
    model.load_state_dict(state["model_state"])
    model.to(device)
    model.eval()
    return model, state.get("class_names", CLASS_NAMES)
