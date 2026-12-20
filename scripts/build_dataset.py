"""Build YOLO train/val/test splits from session folders."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import yaml

ROOT = Path(__file__).resolve().parents[1]


def file_hash(path: Path) -> str:
    h = hashlib.md5()
    h.update(path.read_bytes())
    return h.hexdigest()


def parse_label(path: Path):
    rows = []
    if not path.exists():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 5:
            raise ValueError(f"bad label {path}: {line}")
        cls = int(parts[0])
        vals = [float(x) for x in parts[1:]]
        rows.append((cls, *vals))
    return rows


def draw_yolo(img, rows, names):
    vis = img.copy()
    h, w = vis.shape[:2]
    for cls, xc, yc, bw, bh in rows:
        x1 = int((xc - bw / 2) * w)
        y1 = int((yc - bh / 2) * h)
        x2 = int((xc + bw / 2) * w)
        y2 = int((yc + bh / 2) * h)
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 220, 0), 2)
        cv2.putText(vis, str(names[cls]), (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 220, 0), 2)
    return vis


def build(raw_dir: Path, out_dir: Path, session_splits: dict, names: list[str], example_dir: Path):
    for split in ("train", "val", "test"):
        for kind in ("images", "labels"):
            target = out_dir / kind / split
            if target.exists():
                shutil.rmtree(target)
            target.mkdir(parents=True, exist_ok=True)

    stats = {
        split: {
            "images": 0,
            "boxes": 0,
            "negatives": 0,
            "multi": 0,
            "images_per_class": Counter(),
            "boxes_per_class": Counter(),
            "sessions": [],
        }
        for split in ("train", "val", "test")
    }
    hashes = {}
    problems = []
    example_dir.mkdir(parents=True, exist_ok=True)
    saved_examples = 0
    seen_example_cls = set()

    sessions = sorted([p for p in raw_dir.iterdir() if p.is_dir()])
    for session_dir in sessions:
        sid = session_dir.name
        if sid not in session_splits:
            problems.append(f"unknown session {sid}")
            continue
        split = session_splits[sid]
        stats[split]["sessions"].append(sid)
        images = sorted(session_dir.glob("*.jpg"))
        for img_path in images:
            label_path = img_path.with_suffix(".txt")
            if not label_path.exists():
                problems.append(f"missing label {label_path}")
                continue
            digest = file_hash(img_path)
            if digest in hashes:
                problems.append(f"duplicate image {img_path.name} == {hashes[digest]}")
                continue
            hashes[digest] = f"{split}/{img_path.name}"
            rows = parse_label(label_path)
            for cls, xc, yc, bw, bh in rows:
                if cls < 0 or cls >= len(names):
                    problems.append(f"bad class {cls} in {label_path}")
                if not (0 <= xc <= 1 and 0 <= yc <= 1 and 0 < bw <= 1 and 0 < bh <= 1):
                    problems.append(f"bad box in {label_path}")
            dst_img = out_dir / "images" / split / img_path.name
            dst_lbl = out_dir / "labels" / split / label_path.name
            shutil.copy2(img_path, dst_img)
            shutil.copy2(label_path, dst_lbl)

            stats[split]["images"] += 1
            stats[split]["boxes"] += len(rows)
            if not rows:
                stats[split]["negatives"] += 1
            if len(rows) >= 2:
                stats[split]["multi"] += 1
            present = set()
            for cls, *_ in rows:
                stats[split]["boxes_per_class"][names[cls]] += 1
                present.add(names[cls])
            for name in present:
                stats[split]["images_per_class"][name] += 1

            if saved_examples < 12 and rows:
                key = tuple(sorted({cls for cls, *_ in rows}))
                if key not in seen_example_cls or len(rows) >= 2 or any(cls in (6, 9) for cls, *_ in rows):
                    img = cv2.imread(str(img_path))
                    vis = draw_yolo(img, rows, names)
                    cv2.imwrite(str(example_dir / f"{split}_{img_path.stem}.jpg"), vis)
                    seen_example_cls.add(key)
                    saved_examples += 1

    data = {
        "path": str(out_dir.resolve()).replace("\\", "/"),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {i: n for i, n in enumerate(names)},
    }
    yaml_path = out_dir / "data.yaml"
    yaml_path.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")

    serializable = {}
    for split, item in stats.items():
        serializable[split] = {
            "images": item["images"],
            "boxes": item["boxes"],
            "negatives": item["negatives"],
            "multi": item["multi"],
            "sessions": item["sessions"],
            "images_per_class": dict(item["images_per_class"]),
            "boxes_per_class": dict(item["boxes_per_class"]),
        }
    report = {"stats": serializable, "problems": problems, "yaml": str(yaml_path)}
    (out_dir / "split_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(serializable, indent=2, ensure_ascii=False))
    if problems:
        print("PROBLEMS:")
        for p in problems:
            print(" -", p)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=["digits", "gates"], default="digits")
    args = parser.parse_args()
    if args.task == "digits":
        raw = ROOT / "dataset" / "raw"
        out = ROOT / "dataset"
        names = [str(i) for i in range(10)]
        examples = ROOT / "reports" / "label_examples"
        splits = {}
        for p in raw.iterdir():
            if not p.is_dir():
                continue
            if "_train_" in p.name:
                splits[p.name] = "train"
            elif "_val_" in p.name:
                splits[p.name] = "val"
            elif "_test_" in p.name:
                splits[p.name] = "test"
        # Keep data.yaml path relative for portability.
        report = build(raw, out, splits, names, examples)
        data = yaml.safe_load((out / "data.yaml").read_text(encoding="utf-8"))
        data["path"] = "dataset"
        (out / "data.yaml").write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")
        (ROOT / "data.yaml").write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")
    else:
        raw = ROOT / "optional_gate" / "dataset" / "raw"
        out = ROOT / "optional_gate" / "dataset"
        names = ["gate"]
        examples = ROOT / "optional_gate" / "reports" / "label_examples"
        splits = {}
        for p in raw.iterdir():
            if not p.is_dir():
                continue
            if "_train_" in p.name:
                splits[p.name] = "train"
            elif "_val_" in p.name:
                splits[p.name] = "val"
            elif "_test_" in p.name:
                splits[p.name] = "test"
        build(raw, out, splits, names, examples)
        data = yaml.safe_load((out / "data.yaml").read_text(encoding="utf-8"))
        data["path"] = "optional_gate/dataset"
        (out / "data.yaml").write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")


if __name__ == "__main__":
    main()
