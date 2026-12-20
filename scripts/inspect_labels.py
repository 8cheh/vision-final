"""Save a contact sheet of labeled samples for visual QA."""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import yaml

ROOT = Path(__file__).resolve().parents[1]


def draw(img, label_path, names):
    vis = img.copy()
    h, w = vis.shape[:2]
    if label_path.exists():
        for line in label_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            cls, xc, yc, bw, bh = line.split()
            cls = int(cls)
            xc, yc, bw, bh = map(float, (xc, yc, bw, bh))
            x1 = int((xc - bw / 2) * w)
            y1 = int((yc - bh / 2) * h)
            x2 = int((xc + bw / 2) * w)
            y2 = int((yc + bh / 2) * h)
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 220, 0), 2)
            cv2.putText(vis, str(names[cls]), (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 220, 0), 2)
    return vis


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=str(ROOT / "data.yaml"))
    parser.add_argument("--split", default="train")
    parser.add_argument("--out", default=str(ROOT / "reports" / "qa_train.jpg"))
    parser.add_argument("--n", type=int, default=12)
    args = parser.parse_args()

    data = yaml.safe_load(Path(args.data).read_text(encoding="utf-8"))
    names = data["names"]
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names, key=lambda x: int(x))]
    root = Path(data["path"])
    if not root.is_absolute():
        root = ROOT / root
    img_dir = root / data[args.split]
    lbl_dir = Path(str(img_dir).replace("images", "labels"))
    images = sorted(img_dir.glob("*.jpg"))
    step = max(1, len(images) // args.n)
    chosen = images[::step][: args.n]
    tiles = []
    for path in chosen:
        img = cv2.imread(str(path))
        vis = draw(img, lbl_dir / f"{path.stem}.txt", names)
        vis = cv2.resize(vis, (426, 240))
        tiles.append(vis)
    while len(tiles) % 3:
        tiles.append(tiles[-1] * 0)
    rows = [cv2.hconcat(tiles[i : i + 3]) for i in range(0, len(tiles), 3)]
    sheet = cv2.vconcat(rows)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), sheet)
    print(f"saved {out} from {len(chosen)} images")


if __name__ == "__main__":
    main()
