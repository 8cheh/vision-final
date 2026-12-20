"""Shared in-page helpers for AquaVision ground-truth projection."""

GT_JS = r"""
() => {
  const W = 1280, H = 720;
  const camObj = eye;
  camObj.updateMatrixWorld(true);
  camObj.updateProjectionMatrix();

  function projectWorld(v) {
    const p = v.clone().project(camObj);
    return {
      x: (p.x * 0.5 + 0.5) * W,
      y: (-p.y * 0.5 + 0.5) * H,
      z: p.z,
      visible: p.z > -1 && p.z < 1
    };
  }

  function boxFromCorners(corners) {
    const pts = corners.map(c => {
      const w = new THREE.Vector3(c[0], c[1], c[2]);
      return projectWorld(w);
    });
    const xs = pts.map(p => p.x);
    const ys = pts.map(p => p.y);
    let x1 = Math.min(...xs), y1 = Math.min(...ys);
    let x2 = Math.max(...xs), y2 = Math.max(...ys);
    const inFront = pts.every(p => p.visible);
    const ix1 = Math.max(0, x1), iy1 = Math.max(0, y1);
    const ix2 = Math.min(W - 1, x2), iy2 = Math.min(H - 1, y2);
    const bw = ix2 - ix1, bh = iy2 - iy1;
    const area = Math.max(0, bw) * Math.max(0, bh);
    const full = Math.max(1, (x2 - x1) * (y2 - y1));
    return {
      x1, y1, x2, y2,
      clip: [ix1, iy1, ix2, iy2],
      inFront,
      area,
      visRatio: area / full,
      cx: (x1 + x2) / 2,
      cy: (y1 + y2) / 2
    };
  }

  function cardBoxes() {
    const out = [];
    for (let i = 0; i < cards.length; i++) {
      const card = cards[i];
      card.updateMatrixWorld(true);
      const digit = prints.indexOf(card.children[1].material);
      const local = [
        [-0.056, 0.0022, -0.0475],
        [ 0.056, 0.0022, -0.0475],
        [ 0.056, 0.0022,  0.0475],
        [-0.056, 0.0022,  0.0475],
      ];
      const world = local.map(([x,y,z]) => {
        const v = new THREE.Vector3(x, y, z);
        card.localToWorld(v);
        return [v.x, v.y, v.z];
      });
      const box = boxFromCorners(world);
      const center = new THREE.Vector3();
      card.getWorldPosition(center);
      const camPos = new THREE.Vector3();
      camObj.getWorldPosition(camPos);
      out.push({
        index: i,
        digit,
        ...box,
        dist: camPos.distanceTo(center),
        underline: digit === 6 || digit === 9
      });
    }
    return out;
  }

  function gateBoxes() {
    const gates = [gate, gate2, gate3];
    const out = [];
    for (let i = 0; i < gates.length; i++) {
      const g = gates[i];
      g.updateMatrixWorld(true);
      // Pipe axes span 1.5 m by 1.2 m. Expand by pipe radius plus a small
      // margin so the box covers the full visible red frame.
      const hw = 0.75 + 0.028, yb = 0.60 - 0.028, yt = 1.80 + 0.028, hz = 0.028;
      const local = [
        [-hw, yb, -hz], [ hw, yb, -hz], [ hw, yt, -hz], [-hw, yt, -hz],
        [-hw, yb,  hz], [ hw, yb,  hz], [ hw, yt,  hz], [-hw, yt,  hz],
      ];
      const world = local.map(([x,y,z]) => {
        const v = new THREE.Vector3(x, y, z);
        g.localToWorld(v);
        return [v.x, v.y, v.z];
      });
      const box = boxFromCorners(world);
      const center = new THREE.Vector3(0, 1.2, 0);
      g.localToWorld(center);
      const camPos = new THREE.Vector3();
      camObj.getWorldPosition(camPos);
      const camDir = new THREE.Vector3();
      camObj.getWorldDirection(camDir);
      const toGate = center.clone().sub(camPos);
      const depth = toGate.dot(camDir);
      out.push({
        index: i,
        ...box,
        dist: camPos.distanceTo(center),
        depth,
        width_m: 1.5,
        height_m: 1.2,
        center: {x: center.x, y: center.y, z: center.z}
      });
    }
    return out;
  }

  const camPos = new THREE.Vector3();
  camObj.getWorldPosition(camPos);
  return {
    view,
    fx,
    fy: fx,
    cx: 640,
    cy: 360,
    body: {x: body.position.x, y: body.position.y, z: body.position.z},
    cam: {x: camPos.x, y: camPos.y, z: camPos.z},
    cards: cardBoxes(),
    gates: gateBoxes()
  };
}
"""
