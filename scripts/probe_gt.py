"""Verify projected digit/gate boxes against captured canvas frames."""
from __future__ import annotations

import base64
import json
from pathlib import Path

import cv2
import numpy as np
from playwright.sync_api import sync_playwright

from sim_gt import GT_JS

URL = "https://green-leaf-55cb.ovo-wxy07.workers.dev/"
OUT = Path(__file__).resolve().parents[1] / "reports" / "probe"
OUT.mkdir(parents=True, exist_ok=True)


def grab(page):
    data_url = page.evaluate("() => document.getElementById('cam').toDataURL('image/jpeg', 0.92)")
    raw = base64.b64decode(data_url.split(",", 1)[1])
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    gt = page.evaluate(GT_JS)
    return img, gt


def draw_digits(img, gt):
    vis = img.copy()
    for c in gt["cards"]:
        if c["visRatio"] < 0.15 or c["area"] < 80:
            continue
        x1, y1, x2, y2 = [int(round(v)) for v in c["clip"]]
        color = (0, 180, 255) if c["digit"] in (6, 9) else (0, 220, 0)
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
        cv2.putText(vis, str(c["digit"]), (x1, max(16, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    return vis


def draw_gates(img, gt):
    vis = img.copy()
    for g in gt["gates"]:
        if g["visRatio"] < 0.1 or g["area"] < 200:
            continue
        x1, y1, x2, y2 = [int(round(v)) for v in g["clip"]]
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 0, 255), 2)
        cv2.putText(vis, f"gate{g['index']}", (x1, max(16, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    return vis


def main() -> None:
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome", headless=False)
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        page.goto(URL, wait_until="networkidle")
        page.wait_for_timeout(1200)
        page.click("#cam")

        img, gt = grab(page)
        cv2.imwrite(str(OUT / "digits_default.jpg"), draw_digits(img, gt))
        (OUT / "digits_default.json").write_text(json.dumps(gt, indent=2), encoding="utf-8")

        page.keyboard.down("r")
        page.wait_for_timeout(1800)
        page.keyboard.up("r")
        page.wait_for_timeout(200)
        img, gt = grab(page)
        cv2.imwrite(str(OUT / "digits_high.jpg"), draw_digits(img, gt))
        (OUT / "digits_high.json").write_text(json.dumps(gt, indent=2), encoding="utf-8")

        page.select_option("#scene", "gates")
        page.wait_for_timeout(800)
        img, gt = grab(page)
        cv2.imwrite(str(OUT / "gates_front.jpg"), draw_gates(img, gt))
        (OUT / "gates_front.json").write_text(json.dumps(gt, indent=2), encoding="utf-8")
        print("saved overlays to", OUT)
        browser.close()


if __name__ == "__main__":
    main()
