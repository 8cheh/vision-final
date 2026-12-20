"""Record a held-out digit demo video with clear, varied views of 0-9."""
from __future__ import annotations

from pathlib import Path

from playwright.sync_api import sync_playwright

from aqua_collect import launch_page, reset_digits, set_pose, set_water, start_record, stop_record

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "videos" / "raw" / "digit_infer_demo.webm"


def card_stations():
    # Approximate card centres along the 8 m rope.
    return [4.80 - i * 7.6 / 9 for i in range(10)]


def hold_pose(page, x, y, z, heading=0.0, frames=8):
    set_pose(page, x, y, z, heading=heading, pitch=0.0, view_name="down")
    page.wait_for_timeout(frames * 40)


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser, page = launch_page(p, headed=True)
        try:
            reset_digits(page, shuffle=True)
            set_water(page, "training")
            page.click("#cam")
            start_record(page)

            # Pass 1: close views, each card large and near centre.
            for z in card_stations():
                hold_pose(page, -3.46, 0.74, z + 0.08, heading=0.0, frames=10)
                hold_pose(page, -3.22, 0.86, z + 0.04, heading=-0.12, frames=8)

            # Pass 2: medium height, opposite offset.
            for z in card_stations():
                hold_pose(page, -3.70, 1.20, z, heading=0.10, frames=8)

            # Pass 3: high corridor for multi-digit and smaller scale.
            z = 4.70
            while z > -2.90:
                hold_pose(page, -3.46, 2.46, z, heading=0.0, frames=6)
                z -= 0.42

            # Pass 4: reverse medium pass for extra position changes.
            for z in reversed(card_stations()):
                hold_pose(page, -3.40, 1.55, z - 0.05, heading=0.0, frames=6)

            stop_record(page, OUT)
            print(f"saved {OUT} ({OUT.stat().st_size / 1e6:.1f} MB)")
        finally:
            browser.close()


if __name__ == "__main__":
    main()
