"""Servicio de predicción para imágenes de piel.
No proporciona diagnóstico médico, solo una lectura orientativa de patrones visuales."""
from io import BytesIO
from typing import Dict

import torch
from PIL import Image
from torchvision import transforms

from model.cnn import load_model


def preprocess_image(image_bytes: bytes, image_size: int = 224) -> torch.Tensor:
    tfms = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    image = Image.open(BytesIO(image_bytes)).convert("RGB")
    return tfms(image).unsqueeze(0)


def predict(image_bytes: bytes, weights_path: str, device_str: str = "cpu") -> Dict:
    device = torch.device(device_str)
    model, class_names = load_model(weights_path, device)
    tensor = preprocess_image(image_bytes)
    tensor = tensor.to(device)
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)
        conf, pred_idx = torch.max(probs, dim=1)
    return {
        "resultado": class_names[pred_idx.item()].replace("_", " "),
        "confianza": float(conf.item()),
    }
