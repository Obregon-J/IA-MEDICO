"""
Funciones para cargar y preparar datasets de imágenes de piel.
No sustituye consejo ni diagnóstico médico profesional.
"""
from pathlib import Path
from typing import Tuple

import torch
from torchvision import datasets, transforms

# Etiquetas orientativas centradas en patrones visuales, no patologías.
CLASS_NAMES = [
    "piel_saludable",
    "posible_irritacion",
    "posible_acne",
    "posible_manchas",
    "resequedad_severa",
]


def build_transforms(image_size: int = 224) -> Tuple[transforms.Compose, transforms.Compose]:
    """Crea transformaciones para entrenamiento y validación.

    Args:
        image_size: tamaño final de las imágenes.
    Returns:
        (train_tfms, val_tfms)
    """

    train_tfms = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.ColorJitter(brightness=0.1, contrast=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    val_tfms = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    return train_tfms, val_tfms


def build_dataloaders(data_dir: str, batch_size: int = 32, num_workers: int = 2):
    """Crea DataLoaders a partir de un directorio con subcarpetas por clase.

    La estructura esperada es la estándar de ``ImageFolder``::
        data_dir/
            train/
                piel_saludable/
                posible_irritacion/
                ...
            val/
                ...
            test/
                ...

    Args:
        data_dir: ruta al directorio raíz del dataset.
        batch_size: tamaño de batch para entrenamiento.
        num_workers: hilos para carga de datos.
    """

    data_root = Path(data_dir)
    if not data_root.exists():
        raise FileNotFoundError(f"No se encontró el dataset en {data_dir}")

    train_tfms, val_tfms = build_transforms()

    train_ds = datasets.ImageFolder(root=str(data_root / "train"), transform=train_tfms)
    val_ds = datasets.ImageFolder(root=str(data_root / "val"), transform=val_tfms)
    test_ds = datasets.ImageFolder(root=str(data_root / "test"), transform=val_tfms)

    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True
    )
    val_loader = torch.utils.data.DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True
    )
    test_loader = torch.utils.data.DataLoader(
        test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True
    )

    return train_loader, val_loader, test_loader
