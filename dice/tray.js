/* A felt tray with real rigid-body dice (cannon-es for the physics, three.js for the picture).
   Nothing is faked: each throw gives the dice a random position, velocity and spin, and the result is
   whichever face ends up pointing up once everything has stopped moving. */
import * as THREE from "./lib/three.module.min.js";
import * as CANNON from "./lib/cannon-es.js";

const HALF = 3.3;                      // half the tray's width/depth
const GRAV = -48;                      // snappy, die-sized gravity (die edge = 1 unit)
const VALUES = [1, 6, 2, 5, 3, 4];     // face values in BoxGeometry order: +x -x +y -y +z -z (opposites add to 7)
const NORMALS = [[1,0,0],[-1,0,0],[0,1,0],[0,-1,0],[0,0,1],[0,0,-1]];
const PIPS = { 1:[4], 2:[0,8], 3:[0,4,8], 4:[0,2,6,8], 5:[0,2,4,6,8], 6:[0,2,3,5,6,8] };

function faceTexture(v) {
  const S = 256, c = document.createElement("canvas"); c.width = c.height = S;
  const g = c.getContext("2d");
  const bg = g.createLinearGradient(0, 0, S, S); bg.addColorStop(0, "#fbf8f1"); bg.addColorStop(1, "#e6e1d4");
  g.fillStyle = bg; g.fillRect(0, 0, S, S);
  g.strokeStyle = "#d3cdbd"; g.lineWidth = 12; g.strokeRect(6, 6, S - 12, S - 12);   // soft edge, reads as a bevel
  for (const i of PIPS[v]) {
    const x = S * (0.26 + 0.24 * (i % 3)), y = S * (0.26 + 0.24 * Math.floor(i / 3));
    const r = v === 1 ? S * 0.15 : S * 0.085, col = v === 1 ? "#d9423f" : "#202228";
    const rg = g.createRadialGradient(x - r * .3, y - r * .3, r * .1, x, y, r);
    rg.addColorStop(0, col); rg.addColorStop(1, v === 1 ? "#a82f2d" : "#0c0d10");
    g.fillStyle = rg; g.beginPath(); g.arc(x, y, r, 0, Math.PI * 2); g.fill();
  }
  const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace; t.anisotropy = 4; return t;
}

export function createTray() {
  let renderer;
  try { renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true }); } catch (e) { return null; }
  if (!renderer.getContext()) return null;
  renderer.setPixelRatio(Math.min(devicePixelRatio || 1, 2));
  renderer.shadowMap.enabled = true; renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  const canvas = renderer.domElement; canvas.style.cssText = "display:block;width:100%;height:100%;touch-action:none";

  /* ---------- picture ---------- */
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(38, 1, 0.1, 100);
  scene.add(new THREE.HemisphereLight(0xffffff, 0x445544, 1.05));
  const sun = new THREE.DirectionalLight(0xffffff, 1.6); sun.position.set(4, 13, 6); sun.castShadow = true;
  sun.shadow.mapSize.set(1024, 1024); Object.assign(sun.shadow.camera, { left: -7, right: 7, top: 7, bottom: -7, near: 1, far: 30 });
  sun.shadow.bias = -0.0004; scene.add(sun);
  const floor = new THREE.Mesh(new THREE.PlaneGeometry(HALF * 2 + 2, HALF * 2 + 2), new THREE.MeshStandardMaterial({ color: 0x1f6b3d, roughness: 1 }));
  floor.rotation.x = -Math.PI / 2; floor.receiveShadow = true; scene.add(floor);
  const wood = new THREE.MeshStandardMaterial({ color: 0x6b4a2f, roughness: .7 });
  for (const [x, z, w, d] of [[0, -HALF - .35, HALF * 2 + 1.4, .7], [0, HALF + .35, HALF * 2 + 1.4, .7], [-HALF - .35, 0, .7, HALF * 2], [HALF + .35, 0, .7, HALF * 2]]) {
    const m = new THREE.Mesh(new THREE.BoxGeometry(w, 1.1, d), wood); m.position.set(x, .35, z); m.castShadow = m.receiveShadow = true; scene.add(m);
  }
  const mats = VALUES.map(v => new THREE.MeshStandardMaterial({ map: faceTexture(v), roughness: .4, metalness: 0 }));
  const geo = new THREE.BoxGeometry(1, 1, 1);

  /* ---------- physics ---------- */
  const world = new CANNON.World({ gravity: new CANNON.Vec3(0, GRAV, 0) });
  world.solver.iterations = 14;
  const mDie = new CANNON.Material("die"), mTray = new CANNON.Material("tray");
  world.addContactMaterial(new CANNON.ContactMaterial(mDie, mTray, { friction: .32, restitution: .34 }));
  world.addContactMaterial(new CANNON.ContactMaterial(mDie, mDie, { friction: .22, restitution: .3 }));
  const plane = (x, y, z, ex, ey, ez) => {
    const b = new CANNON.Body({ mass: 0, material: mTray, shape: new CANNON.Plane() });
    b.quaternion.setFromEuler(ex, ey, ez); b.position.set(x, y, z); world.addBody(b);
  };
  plane(0, 0, 0, -Math.PI / 2, 0, 0);            // floor, normal up
  plane(-HALF, 0, 0, 0, Math.PI / 2, 0);         // walls, normals pointing inwards
  plane(HALF, 0, 0, 0, -Math.PI / 2, 0);
  plane(0, 0, -HALF, 0, 0, 0);
  plane(0, 0, HALF, 0, Math.PI, 0);
  plane(0, 12, 0, Math.PI / 2, 0, 0);            // ceiling so a hard shake can't launch dice out

  const dice = [];                                // { mesh, body }
  let impactCb = null, gestureCb = null, lastImpact = 0;
  function addDie() {
    const mesh = new THREE.Mesh(geo, mats); mesh.castShadow = true; scene.add(mesh);
    const body = new CANNON.Body({ mass: 1, material: mDie, shape: new CANNON.Box(new CANNON.Vec3(.5, .5, .5)), linearDamping: .06, angularDamping: .22 });
    body.addEventListener("collide", e => {
      const v = Math.abs(e.contact.getImpactVelocityAlongNormal()), now = performance.now();
      if (v > 1.6 && now - lastImpact > 35 && impactCb) { lastImpact = now; impactCb(Math.min(1, v / 14)); }
    });
    world.addBody(body); dice.push({ mesh, body });
  }
  function removeDie() { const d = dice.pop(); scene.remove(d.mesh); world.removeBody(d.body); }
  function sync() { for (const { mesh, body } of dice) { mesh.position.copy(body.position); mesh.quaternion.copy(body.quaternion); } }

  /* put a die on the floor with `v` facing up (and a random turn so a row doesn't look stamped) */
  function showFace(d, v, x) {
    const n = NORMALS[VALUES.indexOf(v)], up = new CANNON.Quaternion(), yaw = new CANNON.Quaternion();
    up.setFromVectors(new CANNON.Vec3(...n), new CANNON.Vec3(0, 1, 0));
    yaw.setFromAxisAngle(new CANNON.Vec3(0, 1, 0), (Math.random() - .5) * 1.2);
    yaw.mult(up, d.body.quaternion);
    d.body.position.set(x, .5, 0); d.body.velocity.setZero(); d.body.angularVelocity.setZero();
  }
  function read(body) {                           // which face points up, and how flat the die is lying
    let best = -2, v = 1;
    NORMALS.forEach((n, i) => { const y = body.quaternion.vmult(new CANNON.Vec3(...n)).y; if (y > best) { best = y; v = VALUES[i]; } });
    return { v, flat: best };
  }
  function setCount(n) {
    if (dice.length === n) { kick(); return; }
    while (dice.length < n) addDie();
    while (dice.length > n) removeDie();
    const pool = [3, 5, 2, 4, 6];
    dice.forEach((d, i) => showFace(d, pool[i % 5], (i - (dice.length - 1) / 2) * 1.7));
    sync(); kick();
  }
  function showValues(vals) { setCount(vals.length); dice.forEach((d, i) => showFace(d, vals[i], (i - (vals.length - 1) / 2) * 1.7)); sync(); kick(); }

  /* ---------- throwing ---------- */
  let rolling = false, elapsed = 0, calm = 0, nudges = 0, done = null;
  const rand = (a, b) => a + Math.random() * (b - a);
  function roll(opt = {}) {
    if (rolling) return Promise.reject(new Error("already rolling"));
    let dx = opt.dx, dz = opt.dz;
    if (dx === undefined) { dx = rand(-.45, .45); dz = -1; }                 // default: thrown from the near side
    const len = Math.hypot(dx, dz) || 1; dx /= len; dz /= len;
    const power = Math.max(0, Math.min(1, opt.power === undefined ? .5 : opt.power)), n = dice.length;
    dice.forEach((d, i) => {
      const side = (i - (n - 1) / 2) * 1.2 + rand(-.25, .25), b = d.body;
      const lim = HALF - .9;     // dice start at different heights so they never begin inside each other
      b.position.set(Math.max(-lim, Math.min(lim, -dx * (HALF - 1.1) - dz * side)), 2.4 + i * 1.15 + rand(0, .4), Math.max(-lim, Math.min(lim, -dz * (HALF - 1.1) + dx * side)));
      b.quaternion.setFromEuler(rand(0, 6.28), rand(0, 6.28), rand(0, 6.28));
      const sp = 7 + power * 8 + rand(0, 2);
      b.velocity.set(dx * sp, rand(-1, 2), dz * sp);
      const w = 14 + power * 16, ax = new CANNON.Vec3(rand(-1, 1), rand(-1, 1), rand(-1, 1)); ax.normalize();
      b.angularVelocity.set(ax.x * w, ax.y * w, ax.z * w);
    });
    rolling = true; elapsed = 0; calm = 0; nudges = 0; kick();
    return new Promise(res => { done = res; });
  }
  function checkSettled(dt) {
    elapsed += dt;
    const still = dice.every(({ body }) => body.velocity.length() < .22 && body.angularVelocity.length() < .35);
    calm = still ? calm + dt : 0;
    for (const { body } of dice) if (body.position.y < -2 || Math.abs(body.position.x) > HALF + 1 || Math.abs(body.position.z) > HALF + 1) { body.position.set(0, 3, 0); body.velocity.setZero(); }  // safety net
    if (elapsed < .5 || (calm < .35 && elapsed < 12)) return;
    const reads = dice.map(d => read(d.body));
    // leaning on a wall or on another die = not a fair result yet; a die lying flat on top of another is fine after a few tries
    const cocked = dice.filter((d, i) => reads[i].flat < .94 || (nudges < 3 && d.body.position.y > .75));
    if (cocked.length && nudges < 6 && elapsed < 12) {
      nudges++; calm = 0;
      for (const { body } of cocked) {                 // a hop towards the middle of the tray, with some spin
        body.velocity.set(-body.position.x * 1.2 + rand(-1.5, 1.5), 5.5, -body.position.z * 1.2 + rand(-1.5, 1.5));
        body.angularVelocity.set(rand(-7, 7), rand(-7, 7), rand(-7, 7));
      }
      return;
    }
    // last resort (rare): a die still leaning topples over onto the face that was already most upward
    dice.forEach((d, i) => {
      if (reads[i].flat >= .94) return;
      const up = new CANNON.Vec3(0, 1, 0), n = d.body.quaternion.vmult(new CANNON.Vec3(...NORMALS[VALUES.indexOf(reads[i].v)])), fix = new CANNON.Quaternion();
      fix.setFromVectors(n, up); fix.mult(d.body.quaternion, d.body.quaternion);
      d.body.position.y = Math.max(d.body.position.y, .5); d.body.velocity.setZero(); d.body.angularVelocity.setZero();
    });
    sync(); renderer.render(scene, camera);
    rolling = false; const cb = done; done = null; cb && cb(reads.map(r => r.v));
  }

  /* ---------- loop, sizing, gestures ---------- */
  let raf = 0, last = 0, idle = 0, host = null;
  function frame(t) {
    raf = 0; const dt = Math.min(.05, (t - last) / 1000); last = t;
    world.step(1 / 120, dt, 10); sync(); if (rolling) checkSettled(dt);
    renderer.render(scene, camera);
    idle = rolling ? 0 : idle + 1;
    if (rolling || idle < 40) raf = requestAnimationFrame(frame);
  }
  function kick() { idle = 0; if (!raf) { last = performance.now(); raf = requestAnimationFrame(frame); } }
  function resize() {
    if (!host) return;
    const w = Math.max(host.clientWidth, 1), h = Math.max(host.clientHeight, 1);
    renderer.setSize(w, h, false); camera.aspect = w / h;
    const vf = camera.fov * Math.PI / 180, hf = 2 * Math.atan(Math.tan(vf / 2) * camera.aspect), ext = HALF + 1.1;
    const dist = Math.max(ext / Math.tan(hf / 2), ext * .92 / Math.tan(vf / 2));
    const dir = new THREE.Vector3(0, 14, 4.2).normalize();
    camera.position.copy(dir.multiplyScalar(dist)); camera.lookAt(0, 0, 0); camera.updateProjectionMatrix(); kick();
  }
  new ResizeObserver(() => resize()).observe(document.documentElement);
  addEventListener("resize", resize);
  let down = null;
  canvas.addEventListener("pointerdown", e => { down = { x: e.clientX, y: e.clientY, t: performance.now() }; });
  canvas.addEventListener("pointerup", e => {
    if (!down || !gestureCb) return;
    const dx = e.clientX - down.x, dy = e.clientY - down.y, dt = Math.max(performance.now() - down.t, 30), dist = Math.hypot(dx, dy); down = null;
    if (dist > 40 && dt < 700) gestureCb({ dx, dz: dy, power: Math.min(1, dist / dt / 2.2) });   // a flick throws in that direction
    else gestureCb({});                                                                         // a tap throws normally
  });
  return {
    attach(el) { if (host === el && canvas.parentNode === el) return; host = el; el.replaceChildren(canvas); resize(); },
    setCount, showValues, roll,
    isRolling: () => rolling,
    onImpact(cb) { impactCb = cb; }, onGesture(cb) { gestureCb = cb; },
    _debug: { read: () => dice.map(d => read(d.body)), dice },
  };
}
