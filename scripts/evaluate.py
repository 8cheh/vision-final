"""Evaluate a trained detector and compute per-class error counts."""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import yaml
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]


def load_names(data_yaml: Path):
    data = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    names = data["names"]
    if isinstance(names, dict):
        return [names[k] for k in sorted(names, key=lambda x: int(x))]
    return list(names)


def yolo_to_xyxy(row, w, h):
    cls, xc, yc, bw, bh = row
    x1 = (xc - bw / 2) * w
    y1 = (yc - bh / 2) * h
    x2 = (xc + bw / 2) * w
    y2 = (yc + bh / 2) * h
    return int(cls), [x1, y1, x2, y2]


def iou(a, b):
    xx1 = max(a[0], b[0])
    yy1 = max(a[1], b[1])
    xx2 = min(a[2], b[2])
    yy2 = min(a[3], b[3])
    inter = max(0.0, xx2 - xx1) * max(0.0, yy2 - yy1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter + 1e-9
    return inter / union


def read_gt(label_path: Path, w, h):
    rows = []
    if not label_path.exists():
        return rows
    for line in label_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        parts = line.split()
        cls = int(parts[0])
        vals = [float(x) for x in parts[1:]]
        rows.append(yolo_to_xyxy((cls, *vals), w, h))
    return rows


def match_image(gts, preds, iou_thr):
    used_p = set()
    used_g = set()
    pairs = []
    ious = []
    for gi, (gc, gb) in enumerate(gts):
        for pi, (pc, pb, conf) in enumerate(preds):
            ious.append((iou(gb, pb), gi, pi))
    ious.sort(reverse=True)
    matches = []
    for score, gi, pi in ious:
        if score < iou_thr:
            break
        if gi in used_g or pi in used_p:
            continue
        used_g.add(gi)
        used_p.add(pi)
        matches.append((gi, pi, score))
    return matches, used_g, used_p


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True)
    parser.add_argument("--data", default=str(ROOT / "data.yaml"))
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou-match", type=float, default=0.5)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", default=str(ROOT / "runs" / "eval" / "digits_test"))
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    names = load_names(Path(args.data))
    data = yaml.safe_load(Path(args.data).read_text(encoding="utf-8"))
    data_root = Path(data["path"])
    if not data_root.is_absolute():
        data_root = ROOT / data_root
    img_dir = data_root / data[args.split]
    lbl_dir = Path(str(img_dir).replace("images", "labels"))

    model = YOLO(args.weights)
    metrics = model.val(
        data=args.data,
        split=args.split,
        imgsz=args.imgsz,
        conf=args.conf,
        device=args.device,
        project=str(out),
        name="ultralytics_val",
        exist_ok=True,
        plots=True,
    )

    per_class = {
        name: {"correct": 0, "misclass": 0, "miss": 0, "fp": 0, "gt": 0}
        for name in names
    }
    confusion_pairs = defaultdict(int)
    error_cases = []
    t0 = time.perf_counter()
    n_images = 0

    for img_path in sorted(img_dir.glob("*.jpg")):
        img = cv2.imread(str(img_path))
        h, w = img.shape[:2]
        gts = read_gt(lbl_dir / f"{img_path.stem}.txt", w, h)
        result = model.predict(img, imgsz=args.imgsz, conf=args.conf, device=args.device, verbose=False)[0]
        preds = []
        if result.boxes is not None:
            for box in result.boxes:
                xyxy = box.xyxy[0].tolist()
                preds.append((int(box.cls[0]), xyxy, float(box.conf[0])))
        matches, used_g, used_p = match_image(gts, preds, args.iou_match)
        n_images += 1
        vis = img.copy()
        has_error = False

        for gc, gb in gts:
            per_class[names[gc]]["gt"] += 1
            x1, y1, x2, y2 = [int(v) for v in gb]
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 200, 0), 1)

        for gi, pi, score in matches:
            gc, gb = gts[gi]
            pc, pb, conf = preds[pi]
            if gc == pc:
                per_class[names[gc]]["correct"] += 1
            else:
                per_class[names[gc]]["misclass"] += 1
                confusion_pairs[f"{names[gc]}->{names[pc]}"] += 1
                has_error = True
            x1, y1, x2, y2 = [int(v) for v in pb]
            color = (0, 220, 0) if gc == pc else (0, 165, 255)
            cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
            cv2.putText(vis, f"{names[pc]} {conf:.2f}", (x1, max(16, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

        for gi, (gc, gb) in enumerate(gts):
            if gi not in used_g:
                per_class[names[gc]]["miss"] += 1
                has_error = True
                x1, y1, x2, y2 = [int(v) for v in gb]
                cv2.putText(vis, f"miss {names[gc]}", (x1, min(h - 8, y2 + 16)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)

        for pi, (pc, pb, conf) in enumerate(preds):
            if pi not in used_p:
                per_class[names[pc]]["fp"] += 1
                has_error = True
                x1, y1, x2, y2 = [int(v) for v in pb]
                cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 0, 255), 2)
                cv2.putText(vis, f"fp {names[pc]} {conf:.2f}", (x1, max(16, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)

        if has_error:
            case_path = out / "error_cases" / img_path.name
            case_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(case_path), vis)
            error_cases.append(img_path.name)

    elapsed = time.perf_counter() - t0
    summary = {
        "weights": args.weights,
        "split": args.split,
        "imgsz": args.imgsz,
        "conf": args.conf,
        "iou_match": args.iou_match,
        "images": n_images,
        "seconds": elapsed,
        "ms_per_image": 1000.0 * elapsed / max(1, n_images),
        "precision": float(metrics.box.mp),
        "recall": float(metrics.box.mr),
        "map50": float(metrics.box.map50),
        "map50_95": float(metrics.box.map),
        "per_class": per_class,
        "confusion_pairs": dict(confusion_pairs),
        "error_cases": error_cases,
        "focus_6_9": {
            "6": per_class.get("6"),
            "9": per_class.get("9"),
            "6_to_9": confusion_pairs.get("6->9", 0),
            "9_to_6": confusion_pairs.get("9->6", 0),
        },
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
