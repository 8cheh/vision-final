"""Collect digit frames and held-out videos from AquaVision."""
from __future__ import annotations

import argparse
import random
from pathlib import Path

from playwright.sync_api import sync_playwright

from aqua_collect import (
    grab_frame,
    launch_page,
    reset_digits,
    save_sample,
    set_pose,
    set_water,
    start_record,
    stop_record,
    write_json,
    yolo_line,
)

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "dataset" / "raw"
VIDEO_DIR = ROOT / "videos" / "raw"

SESSIONS = [
    {"id": "digit_train_01", "split": "train", "water": "training", "shuffle": False, "seed": 11},
    {"id": "digit_train_02", "split": "train", "water": "clear", "shuffle": True, "seed": 22},
    {"id": "digit_train_03", "split": "train", "water": "overcast", "shuffle": True, "seed": 33},
    {"id": "digit_train_04", "split": "train", "water": "green", "shuffle": True, "seed": 44},
    {"id": "digit_train_05", "split": "train", "water": "training", "shuffle": True, "seed": 55},
    {"id": "digit_val_01", "split": "val", "water": "training", "shuffle": True, "seed": 66},
    {"id": "digit_val_02", "split": "val", "water": "overcast", "shuffle": True, "seed": 77},
    {"id": "digit_test_01", "split": "test", "water": "clear", "shuffle": True, "seed": 88},
    {"id": "digit_test_02", "split": "test", "water": "green", "shuffle": True, "seed": 99},
]

# Extra train-only sessions. Val/test stay frozen.
EXTRA_TRAIN_SESSIONS = [
    {"id": "digit_train_06", "split": "train", "water": "clear", "shuffle": True, "seed": 106},
    {"id": "digit_train_07", "split": "train", "water": "training", "shuffle": True, "seed": 117},
    {"id": "digit_train_08", "split": "train", "water": "overcast", "shuffle": True, "seed": 128},
    {"id": "digit_train_09", "split": "train", "water": "green", "shuffle": True, "seed": 139},
    {"id": "digit_train_10", "split": "train", "water": "green", "shuffle": True, "seed": 150},
    {"id": "digit_train_11", "split": "train", "water": "overcast", "shuffle": True, "seed": 161},
    {"id": "digit_train_12", "split": "train", "water": "training", "shuffle": True, "seed": 172},
    {"id": "digit_train_13", "split": "train", "water": "clear", "shuffle": True, "seed": 183},
    {"id": "digit_train_14", "split": "train", "water": "green", "shuffle": True, "seed": 194},
    {"id": "digit_train_15", "split": "train", "water": "overcast", "shuffle": True, "seed": 205},
]


def visible_cards(gt, min_side=22, min_vis=0.82, min_area=420):
    kept = []
    for card in gt["cards"]:
        x1, y1, x2, y2 = card["clip"]
        if card["visRatio"] < min_vis or card["area"] < min_area:
            continue
        if (x2 - x1) < min_side or (y2 - y1) < min_side:
            continue
        if not (0 <= card["cx"] < 1280 and 0 <= card["cy"] < 720):
            continue
        if card["digit"] < 0:
            continue
        kept.append(card)
    return kept


def session_poses(rng: random.Random, dense: bool):
    poses = []
    rope_x = -3.46
    zs = [4.95 - i * 0.42 for i in range(19)]
    heights = [0.70, 0.88, 1.10, 1.40, 1.85, 2.35] if dense else [0.74, 1.05, 1.55, 2.30]
    for z in zs:
        for y in heights:
            x = rope_x + rng.uniform(-0.28, 0.28)
            heading = rng.uniform(-0.18, 0.18)
            poses.append((x, y, z + rng.uniform(-0.06, 0.06), heading, 0.0))
    # High corridor poses for multi-digit views.
    for z in [4.55 - i * 0.55 for i in range(13)]:
        poses.append((rope_x + rng.uniform(-0.12, 0.12), 2.48, z, rng.uniform(-0.08, 0.08), 0.0))
    # A few empty-floor negatives away from the rope.
    for _ in range(6 if dense else 4):
        poses.append((rng.uniform(-1.2, 1.8), rng.uniform(0.9, 1.8), rng.uniform(-2.0, 3.5), 0.0, 0.0))
    rng.shuffle(poses)
    return poses


def collect_session(page, session):
    rng = random.Random(session["seed"])
    reset_digits(page, shuffle=session["shuffle"])
    set_water(page, session["water"])
    out_dir = RAW / session["id"]
    if out_dir.exists():
        for p in out_dir.glob("*"):
            p.unlink()
    out_dir.mkdir(parents=True, exist_ok=True)

    dense = session["split"] == "train"
    poses = session_poses(rng, dense=dense)
    saved = 0
    class_hits = {str(i): 0 for i in range(10)}
    multi = 0
    negatives = 0
    meta_frames = []

    for i, (x, y, z, heading, pitch) in enumerate(poses):
        set_pose(page, x, y, z, heading=heading, pitch=pitch, view_name="down")
        img, gt = grab_frame(page)
        cards = visible_cards(gt)
        labels = []
        for card in cards:
            line = yolo_line(int(card["digit"]), card["clip"])
            if line:
                labels.append(line)
                class_hits[str(card["digit"])] += 1
        if not labels:
            # Keep a limited number of negatives.
            if negatives >= (8 if dense else 4):
                continue
            negatives += 1
        if len(labels) >= 2:
            multi += 1
        name = f"{session['id']}_{saved:04d}"
        save_sample(img, labels, out_dir / f"{name}.jpg")
        meta_frames.append(
            {
                "file": f"{name}.jpg",
                "pose": {"x": x, "y": y, "z": z, "heading": heading, "pitch": pitch},
                "n": len(labels),
                "digits": [int(c["digit"]) for c in cards],
            }
        )
        saved += 1

    meta = {
        "session": session,
        "images": saved,
        "negatives": negatives,
        "multi_digit_images": multi,
        "class_hits": class_hits,
        "frames": meta_frames,
    }
    write_json(out_dir / "session.json", meta)
    print(
        f"{session['id']}: images={saved} multi={multi} neg={negatives} "
        f"hits={class_hits}"
    )
    return meta


def drive_and_record(page, video_path: Path, water: str, shuffle: bool, seed: int):
    rng = random.Random(seed)
    reset_digits(page, shuffle=shuffle)
    set_water(page, water)
    page.click("#cam")
    start_record(page)

    # Cover the full rope with changing height, offset and a reverse pass.
    waypoints = []
    for i, z in enumerate([4.90 - k * 0.38 for k in range(21)]):
        y = 0.78 if i % 3 == 0 else (1.35 if i % 3 == 1 else 2.40)
        x = -3.46 + (0.22 if i % 2 == 0 else -0.22)
        waypoints.append((x, y, z, 0.10 if i % 2 == 0 else -0.10))
    for z in [ -2.7 + k * 0.50 for k in range(15)]:
        waypoints.append((-3.46, 2.45, z, 0.0))
    # Extra close and offset views so each digit appears in varied sizes/positions.
    for z in [4.70 - k * 0.76 for k in range(10)]:
        waypoints.append((-3.46 + rng.choice([-0.30, 0.30]), 0.72, z, 0.0))

    for x, y, z, heading in waypoints:
        set_pose(page, x, y, z, heading=heading, pitch=0.0, view_name="down")
        page.wait_for_timeout(180)

    stop_record(page, video_path)
    print(f"saved video {video_path} ({video_path.stat().st_size / 1e6:.1f} MB)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--videos-only", action="store_true")
    parser.add_argument("--frames-only", action="store_true")
    parser.add_argument("--extra-train", action="store_true", help="Collect only EXTRA_TRAIN_SESSIONS")
    args = parser.parse_args()

    RAW.mkdir(parents=True, exist_ok=True)
    VIDEO_DIR.mkdir(parents=True, exist_ok=True)

    with sync_playwright() as p:
        browser, page = launch_page(p, headed=True)
        try:
            if args.extra_train:
                summaries = [collect_session(page, s) for s in EXTRA_TRAIN_SESSIONS]
                write_json(RAW / "digit_extra_train_sessions.json", summaries)
            elif not args.videos_only:
                summaries = [collect_session(page, s) for s in SESSIONS]
                write_json(RAW / "digit_sessions.json", summaries)
            if not args.frames_only and not args.extra_train:
                drive_and_record(page, VIDEO_DIR / "digit_infer_a.webm", "training", True, 123)
                drive_and_record(page, VIDEO_DIR / "digit_infer_b.webm", "overcast", True, 456)
        finally:
            browser.close()


if __name__ == "__main__":
    main()
