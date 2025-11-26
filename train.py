"""Script CLI para entrenar el modelo de análisis de piel.
No genera diagnósticos médicos. Úsese solo con datasets etiquetados de forma responsable.
"""
import argparse

from utils.training import fit


def parse_args():
    parser = argparse.ArgumentParser(description="Entrenamiento de CNN para análisis orientativo de piel")
    parser.add_argument("--data_dir", required=True, help="Ruta al directorio del dataset (ImageFolder con train/val/test)")
    parser.add_argument("--epochs", type=int, default=5, help="Número de épocas")
    parser.add_argument("--batch_size", type=int, default=32, help="Tamaño de batch")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--num_workers", type=int, default=2, help="Workers para DataLoader")
    parser.add_argument("--device", default="cpu", help="cpu o cuda")
    parser.add_argument("--checkpoint", default="artifacts/skin_cnn.pt", help="Ruta para guardar pesos")
    return parser.parse_args()


def main():
    args = parse_args()
    fit(
        data_dir=args.data_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        num_workers=args.num_workers,
        device_str=args.device,
        checkpoint_path=args.checkpoint,
    )


if __name__ == "__main__":
    main()
