"""Short smoke test for pose capture and YOLO labels."""
from pathlib import Path

import cv2
from playwright.sync_api import sync_playwright

from aqua_collect import grab_frame, launch_page, reset_digits, reset_gates, save_sample, set_pose, set_water, yolo_line
from collect_digits import visible_cards
from collect_gates import visible_gates

OUT = Path(__file__).resolve().parents[1] / "reports" / "probe"


def draw(img, items, color):
    vis = img.copy()
    for it in items:
        x1, y1, x2, y2 = [int(round(v)) for v in it["clip"]]
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
        label = str(it.get("digit", "gate"))
        cv2.putText(vis, label, (x1, max(16, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    return vis


def main():
    with sync_playwright() as p:
        browser, page = launch_page(p, headed=True)
        reset_digits(page, shuffle=True)
        set_water(page, "training")
        set_pose(page, -3.46, 2.48, 4.2, view_name="down")
        img, gt = grab_frame(page)
        cards = visible_cards(gt)
        print("multi cards", [(c["digit"], round(c["area"])) for c in cards])
        cv2.imwrite(str(OUT / "smoke_digits.jpg"), draw(img, cards, (0, 220, 0)))
        labels = [yolo_line(int(c["digit"]), c["clip"]) for c in cards]
        save_sample(img, [x for x in labels if x], OUT / "smoke_digits_sample.jpg")

        reset_gates(page)
        set_pose(page, 0.0, 1.32, 5.2, view_name="front")
        img, gt = grab_frame(page)
        gates = visible_gates(gt)
        print("gates", [(g["index"], round(g["x2"] - g["x1"]), round(g["y2"] - g["y1"])) for g in gates])
        cv2.imwrite(str(OUT / "smoke_gates.jpg"), draw(img, gates, (0, 0, 255)))
        browser.close()


if __name__ == "__main__":
    main()
