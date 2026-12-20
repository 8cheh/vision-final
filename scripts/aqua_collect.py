"""Shared Playwright helpers for AquaVision capture."""
from __future__ import annotations

import base64
import json
from pathlib import Path

import cv2
import numpy as np
from playwright.sync_api import Page, sync_playwright

from sim_gt import GT_JS

URL = "https://green-leaf-55cb.ovo-wxy07.workers.dev/"

SET_POSE_JS = """
({x, y, z, heading, pitch, viewName}) => {
  halt();
  body.position.set(x, y, z);
  heading = heading || 0;
  pitch = pitch || 0;
  body.rotation.order = 'YXZ';
  body.rotation.set(pitch, -heading, 0);
  if (viewName) {
    view = viewName;
  }
  viewpoint();
  renderWater();
  return {x: body.position.x, y: body.position.y, z: body.position.z, view};
}
"""

SET_WATER_JS = """
(name) => {
  water.value = name;
  updateConditions();
  renderWater();
  return water.value;
}
"""

RECORD_START_JS = """
() => {
  if (window.__aquaRec) return false;
  const stream = cam.captureStream(30);
  const mimeType = ['video/webm;codecs=vp8', 'video/webm'].find(m => MediaRecorder.isTypeSupported(m));
  const rec = new MediaRecorder(stream, {mimeType, videoBitsPerSecond: 6500000});
  const chunks = [];
  rec.ondataavailable = e => { if (e.data.size) chunks.push(e.data); };
  window.__aquaRec = {rec, chunks, stream, mimeType};
  rec.start(200);
  return true;
}
"""

RECORD_STOP_JS = """
async () => {
  const state = window.__aquaRec;
  if (!state) return null;
  const stopped = new Promise(resolve => { state.rec.onstop = resolve; });
  if (state.rec.state !== 'inactive') state.rec.stop();
  await stopped;
  state.stream.getTracks().forEach(t => t.stop());
  const blob = new Blob(state.chunks, {type: state.mimeType || 'video/webm'});
  window.__aquaRec = null;
  const buf = await blob.arrayBuffer();
  const bytes = new Uint8Array(buf);
  let binary = '';
  const chunk = 0x8000;
  for (let i = 0; i < bytes.length; i += chunk) {
    binary += String.fromCharCode.apply(null, bytes.subarray(i, i + chunk));
  }
  return btoa(binary);
}
"""


def launch_page(playwright, headed: bool = True):
    browser = playwright.chromium.launch(
        channel="chrome",
        headless=not headed,
        args=["--autoplay-policy=no-user-gesture-required"],
    )
    page = browser.new_page(viewport={"width": 1440, "height": 900})
    page.goto(URL, wait_until="domcontentloaded", timeout=60000)
    page.wait_for_selector("#cam", timeout=30000)
    page.wait_for_timeout(1500)
    page.click("#cam")
    return browser, page


def grab_frame(page: Page):
    data_url = page.evaluate("() => document.getElementById('cam').toDataURL('image/jpeg', 0.93)")
    raw = base64.b64decode(data_url.split(",", 1)[1])
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    gt = page.evaluate(GT_JS)
    return img, gt


def set_pose(page: Page, x, y, z, heading=0.0, pitch=0.0, view_name=None):
    page.evaluate(
        SET_POSE_JS,
        {"x": x, "y": y, "z": z, "heading": heading, "pitch": pitch, "viewName": view_name},
    )
    page.wait_for_timeout(40)


def set_water(page: Page, name: str):
    page.evaluate(SET_WATER_JS, name)
    page.wait_for_timeout(40)


def reset_digits(page: Page, shuffle: bool):
    page.select_option("#scene", "digits")
    page.wait_for_timeout(250)
    page.click("#reset")
    page.wait_for_timeout(150)
    if shuffle:
        page.click("#shuffle")
        page.wait_for_timeout(150)
    page.evaluate("() => { view = 'down'; viewpoint(); renderWater(); }")


def reset_gates(page: Page):
    page.select_option("#scene", "gates")
    page.wait_for_timeout(300)
    page.click("#reset")
    page.wait_for_timeout(150)
    page.evaluate("() => { view = 'front'; viewpoint(); renderWater(); }")


def yolo_line(cls_id: int, clip, width=1280, height=720) -> str | None:
    x1, y1, x2, y2 = clip
    x1 = min(max(x1, 0.0), width - 1.0)
    y1 = min(max(y1, 0.0), height - 1.0)
    x2 = min(max(x2, 0.0), width - 1.0)
    y2 = min(max(y2, 0.0), height - 1.0)
    bw, bh = x2 - x1, y2 - y1
    if bw < 8 or bh < 8:
        return None
    xc = ((x1 + x2) / 2.0) / width
    yc = ((y1 + y2) / 2.0) / height
    return f"{cls_id} {xc:.6f} {yc:.6f} {bw / width:.6f} {bh / height:.6f}"


def save_sample(img, label_lines, image_path: Path):
    image_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(image_path), img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    image_path.with_suffix(".txt").write_text("\n".join(label_lines) + ("\n" if label_lines else ""), encoding="utf-8")


def start_record(page: Page):
    ok = page.evaluate(RECORD_START_JS)
    if not ok:
        raise RuntimeError("recorder already running")


def stop_record(page: Page, out_path: Path):
    b64 = page.evaluate(RECORD_STOP_JS)
    if not b64:
        raise RuntimeError("no recording data")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(base64.b64decode(b64))
    return out_path


def write_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
