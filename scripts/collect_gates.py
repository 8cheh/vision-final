"""Collect gate frames and held-out videos from AquaVision."""
from __future__ import annotations

import argparse
import random
from pathlib import Path

from playwright.sync_api import sync_playwright

from aqua_collect import (
    grab_frame,
    launch_page,
    reset_gates,
    save_sample,
    set_pose,
    set_water,
    start_record,
    stop_record,
    write_json,
    yolo_line,
)

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "optional_gate" / "dataset" / "raw"
VIDEO_DIR = ROOT / "videos" / "raw"

SESSIONS = [
    {"id": "gate_train_01", "split": "train", "water": "training", "seed": 101},
    {"id": "gate_train_02", "split": "train", "water": "clear", "seed": 202},
    {"id": "gate_train_03", "split": "train", "water": "overcast", "seed": 303},
    {"id": "gate_train_04", "split": "train", "water": "green", "seed": 404},
    {"id": "gate_val_01", "split": "val", "water": "training", "seed": 505},
    {"id": "gate_test_01", "split": "test", "water": "clear", "seed": 606},
    {"id": "gate_test_02", "split": "test", "water": "overcast", "seed": 707},
]


def visible_gates(gt, min_vis=0.70, min_area=700):
    kept = []
    for gate in gt["gates"]:
        x1, y1, x2, y2 = gate["clip"]
        if gate["visRatio"] < min_vis or gate["area"] < min_area:
            continue
        if (x2 - x1) < 24 or (y2 - y1) < 24:
            continue
        if gate["depth"] < 0.4:
            continue
        if not (0 <= gate["cx"] < 1280 and 0 <= gate["cy"] < 720):
            continue
        kept.append(gate)
    return kept


def session_poses(rng: random.Random, dense: bool):
    poses = []
    # Start area looking toward the three gates.
    zs = [6.2, 5.4, 4.6, 3.8, 3.0, 2.2, 1.4, 0.6, -0.2, -1.0, -1.8] if dense else [6.0, 4.8, 3.6, 2.4, 1.2, 0.0, -1.2]
    xs = [-1.6, -0.6, 0.2, 1.0, 1.8] if dense else [-1.2, 0.1, 1.4]
    ys = [1.15, 1.32, 1.55] if dense else [1.25, 1.40]
    for z in zs:
        for x in xs:
            for y in ys:
                heading = rng.uniform(-0.22, 0.22)
                pitch = rng.uniform(-0.08, 0.08)
                poses.append((x + rng.uniform(-0.08, 0.08), y, z + rng.uniform(-0.08, 0.08), heading, pitch))
    rng.shuffle(poses)
    return poses


def collect_session(page, session):
    rng = random.Random(session["seed"])
    reset_gates(page)
    set_water(page, session["water"])
    out_dir = RAW / session["id"]
    if out_dir.exists():
        for p in out_dir.glob("*"):
            p.unlink()
    out_dir.mkdir(parents=True, exist_ok=True)

    poses = session_poses(rng, dense=session["split"] == "train")
    saved = 0
    multi = 0
    meta_frames = []
    for x, y, z, heading, pitch in poses:
        set_pose(page, x, y, z, heading=heading, pitch=pitch, view_name="front")
        img, gt = grab_frame(page)
        gates = visible_gates(gt)
        labels = []
        for gate in gates:
            line = yolo_line(0, gate["clip"])
            if line:
                labels.append(line)
        if not labels:
            continue
        if len(labels) >= 2:
            multi += 1
        name = f"{session['id']}_{saved:04d}"
        save_sample(img, labels, out_dir / f"{name}.jpg")
        meta_frames.append({"file": f"{name}.jpg", "n": len(labels), "pose": {"x": x, "y": y, "z": z}})
        saved += 1

    meta = {"session": session, "images": saved, "multi_gate_images": multi, "frames": meta_frames}
    write_json(out_dir / "session.json", meta)
    print(f"{session['id']}: images={saved} multi={multi}")
    return meta


def drive_and_record(page, video_path: Path, water: str):
    reset_gates(page)
    set_water(page, water)
    page.click("#cam")
    start_record(page)
    waypoints = []
    for z in [6.0 - i * 0.28 for i in range(24)]:
        x = 0.15 * math_sin(z)
        y = 1.28 + 0.08 * math_sin(z * 1.7)
        heading = 0.12 * math_sin(z * 0.9)
        waypoints.append((x, y, z, heading, 0.02))
    # Lateral passes to change bearing.
    for x in [-1.4 + i * 0.22 for i in range(14)]:
        waypoints.append((x, 1.32, 3.4, 0.0, 0.0))
    for x in [1.6 - i * 0.22 for i in range(12)]:
        waypoints.append((x, 1.38, 1.1, 0.05, 0.0))
    for x, y, z, heading, pitch in waypoints:
        set_pose(page, x, y, z, heading=heading, pitch=pitch, view_name="front")
        page.wait_for_timeout(160)
    stop_record(page, video_path)
    print(f"saved video {video_path} ({video_path.stat().st_size / 1e6:.1f} MB)")


def math_sin(v: float) -> float:
    import math
    return math.sin(v)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--videos-only", action="store_true")
    parser.add_argument("--frames-only", action="store_true")
    args = parser.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)
    VIDEO_DIR.mkdir(parents=True, exist_ok=True)

    with sync_playwright() as p:
        browser, page = launch_page(p, headed=True)
        try:
            if not args.videos_only:
                summaries = [collect_session(page, s) for s in SESSIONS]
                write_json(RAW / "gate_sessions.json", summaries)
            if not args.frames_only:
                drive_and_record(page, VIDEO_DIR / "gate_infer_a.webm", "training")
                drive_and_record(page, VIDEO_DIR / "gate_infer_b.webm", "overcast")
        finally:
            browser.close()


if __name__ == "__main__":
    main()
