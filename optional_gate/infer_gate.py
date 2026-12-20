"""Gate detection, depth and horizontal angle overlay."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2
from ultralytics import YOLO

FX = 762.7222992602944
FY = 762.7222992602944
CX = 640.0
CY = 360.0
GATE_W = 1.5
GATE_H = 1.2


def estimate(box):
    x1, y1, x2, y2 = box
    w = max(1.0, x2 - x1)
    h = max(1.0, y2 - y1)
    u = 0.5 * (x1 + x2)
    z_w = FX * GATE_W / w
    z_h = FY * GATE_H / h
    z = 0.5 * (z_w + z_h)
    theta = math.degrees(math.atan((u - CX) / FX))
    return {"w": w, "h": h, "u": u, "z_w": z_w, "z_h": z_h, "z": z, "theta": theta}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    model = YOLO(args.weights)
    cap = cv2.VideoCapture(args.source)
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {args.source}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if fps < 1 or fps > 120:
        fps = 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

    frames = 0
    samples = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        result = model.predict(frame, imgsz=args.imgsz, conf=args.conf, device=args.device, verbose=False)[0]
        vis = frame.copy()
        if result.boxes is not None:
            for box in result.boxes:
                xyxy = box.xyxy[0].tolist()
                conf = float(box.conf[0])
                est = estimate(xyxy)
                x1, y1, x2, y2 = [int(v) for v in xyxy]
                cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 220, 255), 2)
                text = f"gate {conf:.2f}  Z={est['z']:.2f}m  th={est['theta']:.1f}deg"
                cv2.putText(vis, text, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 255), 2)
                if frames % 15 == 0:
                    samples.append({"frame": frames, "conf": conf, **est})
        writer.write(vis)
        frames += 1

    cap.release()
    writer.release()
    summary = {
        "source": args.source,
        "out": str(out),
        "frames": frames,
        "fx": FX,
        "fy": FY,
        "cx": CX,
        "cy": CY,
        "samples": samples[:40],
    }
    out.with_suffix(".json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in summary if k != "samples"}, indent=2))


if __name__ == "__main__":
    main()
