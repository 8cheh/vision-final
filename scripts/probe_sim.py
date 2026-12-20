"""Probe AquaVision internals: camera, cards, gates, canvas capture."""
from __future__ import annotations

import json
from pathlib import Path

from playwright.sync_api import sync_playwright

URL = "https://green-leaf-55cb.ovo-wxy07.workers.dev/"
OUT = Path(__file__).resolve().parents[1] / "reports" / "probe"
OUT.mkdir(parents=True, exist_ok=True)

PROBE_JS = r"""
() => {
  const info = {
    hasTHREE: typeof THREE !== 'undefined',
    hasCards: typeof cards !== 'undefined',
    hasPrints: typeof prints !== 'undefined',
    hasEye: typeof eye !== 'undefined',
    hasCam: typeof cam !== 'undefined',
    hasGate: typeof gate !== 'undefined',
    fx: typeof fx !== 'undefined' ? fx : null,
    view: typeof view !== 'undefined' ? view : null,
    canvas: cam ? {w: cam.width, h: cam.height} : null,
    fov: eye ? eye.fov : null,
    aspect: eye ? eye.aspect : null,
    near: eye ? eye.near : null,
    far: eye ? eye.far : null,
    body: typeof body !== 'undefined' ? {x: body.position.x, y: body.position.y, z: body.position.z} : null,
  };
  if (typeof cards !== 'undefined') {
    info.nCards = cards.length;
    info.cardChildren = cards[0].children.length;
    info.digits = cards.map(card => prints.indexOf(card.children[1].material));
    const wp = new THREE.Vector3();
    cards[0].getWorldPosition(wp);
    info.card0 = {x: wp.x, y: wp.y, z: wp.z};
  }
  if (typeof gate !== 'undefined') {
    info.gates = [gate, gate2, gate3].map(g => ({x: g.position.x, y: g.position.y, z: g.position.z, ry: g.rotation.y}));
  }
  return info;
}
"""


def main() -> None:
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome", headless=False, args=["--autoplay-policy=no-user-gesture-required"])
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        page.goto(URL, wait_until="networkidle")
        page.wait_for_timeout(1500)
        info = page.evaluate(PROBE_JS)
        (OUT / "probe.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
        data_url = page.evaluate("() => document.getElementById('cam').toDataURL('image/jpeg', 0.92)")
        import base64
        raw = base64.b64decode(data_url.split(",", 1)[1])
        (OUT / "canvas.jpg").write_bytes(raw)
        print(json.dumps(info, indent=2))
        browser.close()


if __name__ == "__main__":
    main()
