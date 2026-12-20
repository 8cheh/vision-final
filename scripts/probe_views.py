"""Probe multi-digit and gate framing under different poses."""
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
    data_url = page.evaluate("() => document.getElementById('cam').toDataURL('image/jpeg', 0.9)")
    raw = base64.b64decode(data_url.split(",", 1)[1])
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    gt = page.evaluate(GT_JS)
    return img, gt


def hold(page, keys, ms):
    for k in keys:
        page.keyboard.down(k)
    page.wait_for_timeout(ms)
    for k in keys:
        page.keyboard.up(k)
    page.wait_for_timeout(120)


def draw_digits(img, gt):
    vis = img.copy()
    n = 0
    for c in gt["cards"]:
        if c["area"] < 60 or c["visRatio"] < 0.2:
            continue
        n += 1
        x1, y1, x2, y2 = [int(round(v)) for v in c["clip"]]
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 220, 0), 2)
        cv2.putText(vis, str(c["digit"]), (x1, max(16, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 220, 0), 2)
    cv2.putText(vis, f"visible={n} y={gt['body']['y']:.2f}", (16, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    return vis, n


def draw_gates(img, gt):
    vis = img.copy()
    for g in gt["gates"]:
        x1, y1, x2, y2 = [int(round(v)) for v in [g["x1"], g["y1"], g["x2"], g["y2"]]]
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 0, 255), 2)
        cv2.putText(
            vis,
            f"g{g['index']} {g['x1']:.0f},{g['y1']:.0f},{g['x2']:.0f},{g['y2']:.0f}",
            (max(8, x1), max(18, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 255),
            1,
        )
        for px, py in [(g["x1"], g["y1"]), (g["x2"], g["y1"]), (g["x2"], g["y2"]), (g["x1"], g["y2"])]:
            cv2.circle(vis, (int(px), int(py)), 4, (0, 255, 255), -1)
    return vis


def main() -> None:
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome", headless=False)
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        page.goto(URL, wait_until="networkidle")
        page.wait_for_timeout(1000)
        page.click("#cam")

        hold(page, ["r"], 2800)
        img, gt = grab(page)
        vis, n = draw_digits(img, gt)
        cv2.imwrite(str(OUT / "digits_maxhigh.jpg"), vis)
        print("maxhigh visible", n, "y", gt["body"]["y"])

        hold(page, ["s"], 900)
        img, gt = grab(page)
        vis, n = draw_digits(img, gt)
        cv2.imwrite(str(OUT / "digits_maxhigh_back.jpg"), vis)
        print("maxhigh back visible", n)

        hold(page, ["g"], 700)
        img, gt = grab(page)
        vis, n = draw_digits(img, gt)
        cv2.imwrite(str(OUT / "digits_pitch.jpg"), vis)
        print("pitch visible", n)

        page.click("#reset")
        page.wait_for_timeout(300)
        page.select_option("#scene", "gates")
        page.wait_for_timeout(600)
        img, gt = grab(page)
        cv2.imwrite(str(OUT / "gates_unclip.jpg"), draw_gates(img, gt))
        slim = [{k: g[k] for k in ("index", "x1", "y1", "x2", "y2", "visRatio", "depth", "dist")} for g in gt["gates"]]
        (OUT / "gates_unclip.json").write_text(json.dumps(slim, indent=2), encoding="utf-8")
        print(json.dumps(slim, indent=2))
        browser.close()


if __name__ == "__main__":
    main()
