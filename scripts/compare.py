"""Compare one validation variable, e.g. image size or confidence."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import yaml
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True)
    parser.add_argument("--data", default=str(ROOT / "data.yaml"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--variable", choices=["imgsz", "conf"], default="imgsz")
    parser.add_argument("--values", nargs="+", default=["320", "416", "640"])
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--out", default=str(ROOT / "runs" / "compare" / "digits_val"))
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model = YOLO(args.weights)
    data = yaml.safe_load(Path(args.data).read_text(encoding="utf-8"))
    data_root = Path(data["path"])
    if not data_root.is_absolute():
        data_root = ROOT / data_root
    val_dir = data_root / data["val"]
    images = sorted(val_dir.glob("*.jpg"))

    rows = []
    for raw in args.values:
        imgsz = int(raw) if args.variable == "imgsz" else args.imgsz
        conf = float(raw) if args.variable == "conf" else args.conf
        metrics = model.val(
            data=args.data,
            split="val",
            imgsz=imgsz,
            conf=conf,
            device=args.device,
            project=str(out),
            name=f"{args.variable}_{raw}",
            exist_ok=True,
            plots=False,
        )
        t0 = time.perf_counter()
        for img in images:
            model.predict(str(img), imgsz=imgsz, conf=conf, device=args.device, verbose=False)
        elapsed = time.perf_counter() - t0
        row = {
            "variable": args.variable,
            "value": raw,
            "imgsz": imgsz,
            "conf": conf,
            "precision": float(metrics.box.mp),
            "recall": float(metrics.box.mr),
            "map50": float(metrics.box.map50),
            "map50_95": float(metrics.box.map),
            "images": len(images),
            "seconds": elapsed,
            "ms_per_image": 1000.0 * elapsed / max(1, len(images)),
        }
        rows.append(row)
        print(row)

    (out / "compare.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
