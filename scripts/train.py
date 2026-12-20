"""Train a YOLO detector on the local dataset."""
from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=str(ROOT / "data.yaml"))
    parser.add_argument("--model", default="yolo11n.pt")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--project", default=str(ROOT / "runs" / "train"))
    parser.add_argument("--name", default="digits_yolo11n")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--fliplr", type=float, default=0.5)
    parser.add_argument("--flipud", type=float, default=0.0)
    parser.add_argument("--degrees", type=float, default=0.0)
    parser.add_argument("--mosaic", type=float, default=1.0)
    parser.add_argument("--erasing", type=float, default=0.4)
    parser.add_argument("--cls", type=float, default=0.5)
    parser.add_argument("--close-mosaic", type=int, default=10)
    args = parser.parse_args()

    model = YOLO(args.model)
    model.train(
        data=args.data,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        device=args.device,
        project=args.project,
        name=args.name,
        exist_ok=True,
        workers=args.workers,
        patience=args.patience,
        pretrained=True,
        plots=True,
        save=True,
        seed=0,
        deterministic=True,
        verbose=True,
        fliplr=args.fliplr,
        flipud=args.flipud,
        degrees=args.degrees,
        mosaic=args.mosaic,
        erasing=args.erasing,
        cls=args.cls,
        close_mosaic=args.close_mosaic,
    )


if __name__ == "__main__":
    main()
