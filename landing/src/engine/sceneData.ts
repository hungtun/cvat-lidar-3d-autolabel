export type ActorKind = 'car' | 'truck' | 'van' | 'pedestrian' | 'motorcycle';
export type QcIssueId = 'floating' | 'kerb' | 'flip180' | 'duplicate';

export const LOOP_FRAMES = 40;
export const ROAD_HALF_SPAN = 40; // Exact 80m corridor = 1 wrap per 40 frames (2.0m/frame)

export type ActorPathType = 'linear_wrap' | 'moto_weave' | 'crosswalk_loop' | 'parked';

export interface StaticPoint {
  x: number;
  y: number;
  z: number;
  kind: 'ground' | 'lane' | 'curb' | 'building' | 'pole' | 'tree';
  dist: number;
  intensity: number;
}

export interface LocalPoint {
  lx: number;
  ly: number;
  lz: number;
  isPose?: boolean;
}

export interface RoadActor {
  id: string;
  trackLabel: string;
  kind: ActorKind;
  source: 'auto' | 'manual';
  conf: number;
  lqs: number;
  orientPFront: number; // front/back probability from the 2D heading model
  pathType: ActorPathType;
  x0: number;
  y0: number;
  z0: number;
  dirX: number;
  dirY: number;
  phase?: number;
  yaw: number;
  l: number;
  w: number;
  h: number;
  qcIssue?: QcIssueId;
  points: LocalPoint[];
}

export interface CameraDef {
  id: string;
  short: string;
  angle: number;
  halfFov: number;
}

export const NUSCENES_CAMERAS: CameraDef[] = [
  { id: 'CAM_FRONT', short: 'FRONT', angle: 0, halfFov: 0.56 },
  { id: 'CAM_FRONT_LEFT', short: 'F·LEFT', angle: Math.PI / 3, halfFov: 0.56 },
  { id: 'CAM_BACK_LEFT', short: 'B·LEFT', angle: (2 * Math.PI) / 3, halfFov: 0.56 },
  { id: 'CAM_BACK', short: 'BACK', angle: Math.PI, halfFov: 0.62 },
  { id: 'CAM_BACK_RIGHT', short: 'B·RIGHT', angle: -(2 * Math.PI) / 3, halfFov: 0.56 },
  { id: 'CAM_FRONT_RIGHT', short: 'F·RIGHT', angle: -Math.PI / 3, halfFov: 0.56 },
];

export const QC_METADATA: Record<
  QcIssueId,
  {
    actorId: string;
    code: string;
    severity: 'POOR' | 'REVIEW' | 'FIT GROUND';
    metric: string;
    fixedMetric: string;
    title: string;
    sub: string;
    frame: number;
    fixLabel: string;
  }
> = {
  floating: {
    actorId: 'truck-04',
    code: 'GF·01',
    severity: 'POOR',
    metric: 'ΔZ +0.42m',
    fixedMetric: 'L1 · 0.00m ✓',
    title: 'Đáy hộp lơ lửng khỏi GroundField',
    sub: 'Patchwork++ CZM + GroundGrid spiral fill',
    frame: 18,
    fixLabel: 'Fit ground (L1)',
  },
  kerb: {
    actorId: 'car-14',
    code: 'GF·3b',
    severity: 'FIT GROUND',
    metric: 'Bậc 15 cm',
    fixedMetric: 'Roll 3.9° ✓',
    title: 'Xe 1 bên bánh leo vỉa hè (kerb)',
    sub: 'TRAVEL edge guard 10–35 cm · nghiêng roll',
    frame: 18,
    fixLabel: 'Áp kerb roll',
  },
  flip180: {
    actorId: 'ped-12',
    code: 'QC·02',
    severity: 'POOR',
    metric: 'Δθ 178°',
    fixedMetric: 'Đúng hướng ✓',
    title: 'Lật hướng 180° trong chuỗi track',
    sub: 'So với hướng chạy và đa số frame của track',
    frame: 18,
    fixLabel: 'Fix 180° flips',
  },
  duplicate: {
    actorId: 'van-09',
    code: 'QC·03',
    severity: 'REVIEW',
    metric: 'IoU 0.48',
    fixedMetric: 'Merged ✓',
    title: 'Trùng lặp cuboid BEV (> 0.30)',
    sub: 'Strict non-overlap NMS (IoU / IoS)',
    frame: 18,
    fixLabel: 'Gộp hộp trùng',
  },
};

function mulberry32(seed: number) {
  let a = seed;
  return function () {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function buildActorPoints(kind: ActorKind, l: number, w: number, h: number, seed: number): LocalPoint[] {
  const rand = mulberry32(seed);
  const pts: LocalPoint[] = [];

  if (kind === 'pedestrian') {
    for (let i = 0; i < 64; i++) {
      const z = (rand() - 0.5) * h;
      const zNorm = (z + h / 2) / h;
      const radiusScale = zNorm > 0.82 ? 0.24 : zNorm > 0.48 ? 0.46 : 0.32;
      const ang = rand() * Math.PI * 2;
      const r = (0.55 + rand() * 0.45) * radiusScale;
      pts.push({
        lx: Math.cos(ang) * l * r,
        ly: Math.sin(ang) * w * r * 1.1,
        lz: z,
      });
    }
    // 3D Pose Keypoints (shoulders, hips, nose)
    pts.push({ lx: 0, ly: w * 0.38, lz: h * 0.28, isPose: true });
    pts.push({ lx: 0, ly: -w * 0.38, lz: h * 0.28, isPose: true });
    pts.push({ lx: 0, ly: w * 0.22, lz: -h * 0.02, isPose: true });
    pts.push({ lx: 0, ly: -w * 0.22, lz: -h * 0.02, isPose: true });
    pts.push({ lx: l * 0.28, ly: 0, lz: h * 0.41, isPose: true });
    return pts;
  }

  const count = kind === 'truck' ? 240 : kind === 'van' ? 175 : kind === 'car' ? 140 : 88;
  for (let i = 0; i < count; i++) {
    const u = rand() - 0.5;
    const v = rand() - 0.5;
    const t = rand();
    let lx = u * l;
    let ly = v * w;
    let lz = (rand() - 0.5) * h;

    if (t < 0.34) {
      ly = (rand() < 0.5 ? -0.5 : 0.5) * w + (rand() - 0.5) * 0.05;
    } else if (t < 0.62) {
      lx = (rand() < 0.5 ? -0.5 : 0.5) * l + (rand() - 0.5) * 0.05;
    } else if (t < 0.88) {
      if (kind === 'car' && (u > 0.22 || u < -0.34)) {
        lz = h * 0.06 + (rand() - 0.5) * 0.06;
      } else if (kind === 'truck' && u > 0.28) {
        lz = h * 0.26 + (rand() - 0.5) * 0.08;
      } else {
        lz = h * 0.48 + (rand() - 0.5) * 0.05;
      }
    }

    if (kind === 'car' && lz > h * 0.08) {
      if (lx > l * 0.22) lz = h * 0.08;
      if (lx < -l * 0.36) lz = h * 0.1;
      ly *= 0.88;
    }

    pts.push({ lx, ly, lz });
  }
  return pts;
}

export function buildStaticIntersection(): StaticPoint[] {
  const rand = mulberry32(4202612);
  const pts: StaticPoint[] = [];

  // 1. 32-beam concentric LIDAR_TOP asphalt scan rings
  const ringCount = 28;
  for (let rIdx = 1; rIdx <= ringCount; rIdx++) {
    const baseR = 2.8 + Math.pow(rIdx / ringCount, 1.32) * 44;
    const n = Math.floor(46 + rIdx * 4.2);
    for (let i = 0; i < n; i++) {
      const ang = (i / n) * Math.PI * 2 + (rand() - 0.5) * 0.018;
      const r = baseR + (rand() - 0.5) * 0.24;
      const x = Math.cos(ang) * r;
      const y = Math.sin(ang) * r;

      const onRoad = Math.abs(y) < 8.8 || Math.abs(x) < 8.8;
      if (onRoad) {
        const isCrosswalkX =
          Math.abs(Math.abs(x) - 10.6) < 1.3 && Math.abs(y) < 8.0 && Math.floor(Math.abs(y) * 1.1) % 2 === 0;
        const isCrosswalkY =
          Math.abs(Math.abs(y) - 10.6) < 1.3 && Math.abs(x) < 8.0 && Math.floor(Math.abs(x) * 1.1) % 2 === 0;
        const isCenterDashX = Math.abs(y) < 0.22 && Math.abs(x) > 12.5 && Math.floor(Math.abs(x) / 2.8) % 2 === 0;
        const isCenterDashY = Math.abs(x) < 0.22 && Math.abs(y) > 12.5 && Math.floor(Math.abs(y) / 2.8) % 2 === 0;
        const isLane = isCrosswalkX || isCrosswalkY || isCenterDashX || isCenterDashY;

        pts.push({
          x,
          y,
          z: (rand() - 0.5) * 0.04,
          kind: isLane ? 'lane' : 'ground',
          dist: r,
          intensity: isLane ? 0.92 : 0.26 + rand() * 0.18,
        });
      } else if (rand() < 0.62) {
        const nearCurb = Math.abs(x) < 9.5 || Math.abs(y) < 9.5;
        pts.push({
          x,
          y,
          z: nearCurb ? 0.22 + rand() * 0.05 : 0.24 + (rand() - 0.5) * 0.04,
          kind: 'curb',
          dist: r,
          intensity: nearCurb ? 0.68 : 0.3,
        });
      }
    }
  }

  // 2. Crosswalk stripe reinforcement
  for (const side of [-1, 1]) {
    for (let s = -6.8; s <= 6.8; s += 1.65) {
      for (let k = 0; k < 9; k++) {
        const bx = side * (10.5 + (rand() - 0.5) * 2.1);
        const by = s + (rand() - 0.5) * 0.55;
        pts.push({ x: bx, y: by, z: 0.02, kind: 'lane', dist: Math.hypot(bx, by), intensity: 0.95 });
        const cx = s + (rand() - 0.5) * 0.55;
        const cy = side * (10.5 + (rand() - 0.5) * 2.1);
        pts.push({ x: cx, y: cy, z: 0.02, kind: 'lane', dist: Math.hypot(cx, cy), intensity: 0.95 });
      }
    }
  }

  // 3. Corner building L-facades
  const corners = [
    { sx: 1, sy: 1, h: 6.2 },
    { sx: -1, sy: 1, h: 4.8 },
    { sx: 1, sy: -1, h: 5.4 },
    { sx: -1, sy: -1, h: 4.2 },
  ];
  corners.forEach((c) => {
    const start = 15.4;
    const span = 14.5;
    for (let i = 0; i < 140; i++) {
      const alongX = i % 2 === 0;
      const d = start + rand() * span;
      const x = c.sx * (alongX ? d : start + (rand() - 0.5) * 0.14);
      const y = c.sy * (alongX ? start + (rand() - 0.5) * 0.14 : d);
      const z = 0.25 + rand() * c.h;
      pts.push({ x, y, z, kind: 'building', dist: Math.hypot(x, y), intensity: 0.42 });
    }
  });

  // 4. Street trees (muted optical sage)
  const trees = [
    [12.4, 12.2, 4.4],
    [-12.6, 12.8, 3.9],
    [12.8, -12.6, 4.1],
    [-12.2, -12.4, 4.5],
    [22.5, 11.8, 4.0],
    [-21.5, -11.9, 3.8],
  ];
  trees.forEach(([tx, ty, th]) => {
    for (let k = 0; k < 14; k++) {
      pts.push({
        x: tx + (rand() - 0.5) * 0.25,
        y: ty + (rand() - 0.5) * 0.25,
        z: 0.2 + (k / 14) * (th * 0.58),
        kind: 'pole',
        dist: Math.hypot(tx, ty),
        intensity: 0.55,
      });
    }
    for (let k = 0; k < 75; k++) {
      const u = rand() * Math.PI * 2;
      const v = Math.acos(2 * rand() - 1);
      const rad = Math.cbrt(rand()) * 2.15;
      const x = tx + rad * Math.sin(v) * Math.cos(u);
      const y = ty + rad * Math.sin(v) * Math.sin(u);
      const z = th * 0.72 + rad * Math.cos(v) * 0.78;
      pts.push({ x, y, z, kind: 'tree', dist: Math.hypot(x, y), intensity: 0.45 });
    }
  });

  // 5. Crisp streetlamp poles
  for (const [px, py] of [
    [9.4, 9.4],
    [-9.4, 9.4],
    [9.4, -9.4],
    [-9.4, -9.4],
  ]) {
    for (let k = 0; k < 20; k++) {
      pts.push({
        x: px + (rand() - 0.5) * 0.08,
        y: py + (rand() - 0.5) * 0.08,
        z: 0.2 + (k / 20) * 5.2,
        kind: 'pole',
        dist: Math.hypot(px, py),
        intensity: 0.85,
      });
    }
  }

  return pts;
}

export interface GlobalMapPoint {
  x: number;
  y: number;
  z: number;
  kind: 'road' | 'lane' | 'wall' | 'curb' | 'parked';
  /** Normalized frame fraction [0,1] when this point gets added as stack depth grows 1f → 40f */
  tier: number;
}

/**
 * Dense voxel-stacked world-frame points rendered ONLY in Global Map mode (40f accumulation).
 * Gives an unmistakable visual leap from 1 sparse LiDAR frame to a solid multi-frame world map.
 */
export function buildGlobalMapExtraPoints(): GlobalMapPoint[] {
  const rand = mulberry32(88421);
  const pts: GlobalMapPoint[] = [];

  // 1. Dense road & intersection asphalt accumulation
  for (let i = 0; i < 620; i++) {
    const alongX = i % 2 === 0;
    const s = (rand() - 0.5) * 92;
    const t = (rand() - 0.5) * 16.4;
    pts.push({
      x: alongX ? s : t,
      y: alongX ? t : s,
      z: (rand() - 0.5) * 0.06,
      kind: 'road',
      tier: rand(),
    });
  }

  // 2. Crisp accumulated lane divider dashes & curb edges extending far along both streets
  for (const s of [-36, -30, -24, -18, 18, 24, 30, 36]) {
    for (let k = 0; k < 10; k++) {
      const off = (rand() - 0.5) * 2.4;
      pts.push({ x: s + off, y: (rand() - 0.5) * 0.25, z: 0.03, kind: 'lane', tier: rand() * 0.8 });
      pts.push({ x: (rand() - 0.5) * 0.25, y: s + off, z: 0.03, kind: 'lane', tier: rand() * 0.8 });
    }
  }
  for (let i = 0; i < 340; i++) {
    const alongX = i % 2 === 0;
    const side = rand() < 0.5 ? -1 : 1;
    const s = (rand() - 0.5) * 86;
    if (Math.abs(s) < 9.2) continue;
    pts.push({
      x: alongX ? s : side * (9.0 + (rand() - 0.5) * 0.25),
      y: alongX ? side * (9.0 + (rand() - 0.5) * 0.25) : s,
      z: 0.22 + (rand() - 0.5) * 0.05,
      kind: 'curb',
      tier: rand() * 0.85,
    });
  }

  // 3. Solid multi-frame building corridor facades at all 4 blocks
  for (const sx of [-1, 1]) {
    for (const sy of [-1, 1]) {
      const base = 15.2;
      for (let i = 0; i < 165; i++) {
        const alongX = i % 2 === 0;
        const d = base + rand() * 26;
        const z = 0.2 + rand() * (sx > 0 ? 5.6 : 4.5);
        pts.push({
          x: sx * (alongX ? d : base + (rand() - 0.5) * 0.16),
          y: sy * (alongX ? base + (rand() - 0.5) * 0.16 : d),
          z,
          kind: 'wall',
          tier: rand(),
        });
      }
    }
  }

  // 4. Extra fully-filled roadside parked vehicles visible once frames are stacked!
  const parkedCars: [number, number, number, number, number, number][] = [
    [25.5, 6.2, 4.4, 1.9, 1.5, 0],
    [32.0, 6.2, 4.5, 1.95, 1.55, 0],
    [-28.5, 6.0, 4.4, 1.9, 1.5, Math.PI],
    [-26.0, -6.2, 5.1, 2.05, 1.9, 0],
    [6.4, 21.5, 4.4, 1.9, 1.5, Math.PI / 2],
    [6.4, 28.0, 4.5, 1.95, 1.55, Math.PI / 2],
    [3.5, -5.6, 6.8, 2.5, 2.7, 0], // Blocker truck #04B for CheckID occlusion
  ];
  parkedCars.forEach(([cx, cy, l, w, h, yaw]) => {
    const cyaw = Math.cos(yaw);
    const syaw = Math.sin(yaw);
    for (let k = 0; k < 56; k++) {
      let lx = (rand() - 0.5) * l;
      let ly = (rand() - 0.5) * w;
      let lz = rand() * h;
      const f = rand();
      if (f < 0.35) ly = (rand() < 0.5 ? -0.5 : 0.5) * w;
      else if (f < 0.65) lx = (rand() < 0.5 ? -0.5 : 0.5) * l;
      else lz = h * 0.92;
      pts.push({
        x: cx + lx * cyaw - ly * syaw,
        y: cy + lx * syaw + ly * cyaw,
        z: 0.12 + lz,
        kind: 'parked',
        tier: k < 12 ? 0.05 : rand(),
      });
    }
  });

  return pts;
}

export function buildRoadActors(): RoadActor[] {
  const defs: Omit<RoadActor, 'points'>[] = [
    {
      id: 'truck-04',
      trackLabel: 'truck #04',
      kind: 'truck',
      source: 'auto',
      conf: 0.91,
      lqs: 0.92,
      orientPFront: 0.93,
      pathType: 'linear_wrap',
      x0: 15.0,
      y0: -4.1,
      z0: 1.42,
      dirX: 1,
      dirY: 0,
      yaw: 0,
      l: 7.2,
      w: 2.55,
      h: 2.84,
      qcIssue: 'floating',
    },
    {
      id: 'car-01',
      trackLabel: 'car #01',
      kind: 'car',
      source: 'auto',
      conf: 0.94,
      lqs: 0.95,
      orientPFront: 0.84,
      pathType: 'linear_wrap',
      x0: 10.2,
      y0: 3.6,
      z0: 0.78,
      dirX: -1,
      dirY: 0,
      yaw: Math.PI,
      l: 4.5,
      w: 1.96,
      h: 1.54,
    },
    {
      id: 'car-14',
      trackLabel: 'car #14',
      kind: 'car',
      source: 'auto',
      conf: 0.89,
      lqs: 0.88,
      orientPFront: 0.81,
      pathType: 'parked',
      // Parked straddling the south-east curb (left wheels road, right wheels 15cm pavement!)
      x0: 19.2,
      y0: -8.7,
      z0: 0.82,
      dirX: 0,
      dirY: 0,
      yaw: 0,
      l: 4.45,
      w: 1.92,
      h: 1.52,
      qcIssue: 'kerb',
    },
    {
      id: 'car-07',
      trackLabel: 'car #07',
      kind: 'car',
      source: 'manual',
      conf: 1.0,
      lqs: 1.0,
      orientPFront: 0.96,
      pathType: 'linear_wrap',
      x0: -14.8,
      y0: -3.8,
      z0: 0.76,
      dirX: 1,
      dirY: 0,
      yaw: 0,
      l: 4.35,
      w: 1.92,
      h: 1.5,
    },
    {
      id: 'van-09',
      trackLabel: 'van #09',
      kind: 'van',
      source: 'auto',
      conf: 0.88,
      lqs: 0.81,
      orientPFront: 0.78,
      pathType: 'linear_wrap',
      x0: -3.9,
      y0: 14.5,
      z0: 1.08,
      dirX: 0,
      dirY: -1,
      yaw: -Math.PI / 2,
      l: 5.3,
      w: 2.1,
      h: 2.16,
      qcIssue: 'duplicate',
    },
    {
      id: 'ped-12',
      trackLabel: 'ped #12',
      kind: 'pedestrian',
      source: 'auto',
      conf: 0.87,
      lqs: 0.79,
      orientPFront: 0.88,
      pathType: 'crosswalk_loop',
      x0: 10.4,
      y0: 0,
      z0: 0.88,
      dirX: 0,
      dirY: -1,
      phase: 1.32,
      yaw: -Math.PI / 2,
      l: 0.74,
      w: 0.82,
      h: 1.74,
      qcIssue: 'flip180',
    },
    {
      id: 'ped-15',
      trackLabel: 'ped #15',
      kind: 'pedestrian',
      source: 'auto',
      conf: 0.84,
      lqs: 0.86,
      orientPFront: 0.82,
      pathType: 'crosswalk_loop',
      x0: -10.5,
      y0: 0,
      z0: 0.86,
      dirX: 0,
      dirY: 1,
      phase: 4.1,
      yaw: Math.PI / 2,
      l: 0.72,
      w: 0.78,
      h: 1.7,
    },
    {
      id: 'moto-19',
      trackLabel: 'Two_wheels #19',
      kind: 'motorcycle',
      source: 'auto',
      conf: 0.82,
      lqs: 0.74,
      orientPFront: 0.57,
      pathType: 'moto_weave',
      x0: 4.1,
      y0: -13.6,
      z0: 0.82,
      dirX: 0,
      dirY: 1,
      yaw: Math.PI / 2,
      l: 2.2,
      w: 0.94,
      h: 1.66, // Includes rider absorbed into box (guideline Two_wheels)
    },
    {
      id: 'car-23',
      trackLabel: 'car #23',
      kind: 'car',
      source: 'manual',
      conf: 1.0,
      lqs: 1.0,
      orientPFront: 0.91,
      pathType: 'parked',
      x0: -20.5,
      y0: 5.9,
      z0: 0.77,
      dirX: 0,
      dirY: 0,
      yaw: Math.PI,
      l: 4.4,
      w: 1.94,
      h: 1.52,
    },
  ];

  return defs.map((d, idx) => ({
    ...d,
    points: buildActorPoints(d.kind, d.l, d.w, d.h, 9100 + idx * 137),
  }));
}

function wrapSigned(val: number, halfSpan: number): number {
  const span = halfSpan * 2;
  return ((((val + halfSpan) % span) + span) % span) - halfSpan;
}

function smoothstep(edge0: number, edge1: number, x: number): number {
  const t = Math.max(0, Math.min(1, (x - edge0) / (edge1 - edge0)));
  return t * t * (3 - 2 * t);
}

/**
 * Pure, O(1), mathematically periodic actor kinematics.
 * Guarantees pose(frame + 40) === pose(frame) with smooth LiDAR horizon fade.
 */
export function getActorPose(actor: RoadActor, frame: number) {
  const u = ((((frame - 18) % LOOP_FRAMES) + LOOP_FRAMES) % LOOP_FRAMES) / LOOP_FRAMES;
  const twoPi = Math.PI * 2;
  const travel = u * (ROAD_HALF_SPAN * 2);

  if (actor.pathType === 'parked') {
    return { x: actor.x0, y: actor.y0, z: actor.z0, yaw: actor.yaw, visibility: 1 };
  }

  if (actor.pathType === 'crosswalk_loop') {
    const theta = u * twoPi + (actor.phase ?? 0);
    const amp = 6.4;
    const y = Math.cos(theta) * amp;
    const dy = -Math.sin(theta) * amp * twoPi;
    const x = actor.x0 + Math.sin(theta) * 0.55;
    const dx = Math.cos(theta) * 0.55 * twoPi;
    const bob = Math.abs(Math.sin(theta * 6)) * 0.035;
    return { x, y, z: actor.z0 + bob, yaw: Math.atan2(dy, dx), visibility: 1 };
  }

  if (actor.pathType === 'moto_weave') {
    const y = wrapSigned(actor.y0 + travel, ROAD_HALF_SPAN);
    const x = actor.x0 + Math.sin(u * twoPi) * 0.85;
    const dx = Math.cos(u * twoPi) * 0.85 * twoPi;
    const dy = ROAD_HALF_SPAN * 2;
    const visibility = 1 - smoothstep(31.5, ROAD_HALF_SPAN - 0.8, Math.abs(y));
    return { x, y, z: actor.z0, yaw: Math.atan2(dy, dx), visibility };
  }

  const x = actor.dirX !== 0 ? wrapSigned(actor.x0 + actor.dirX * travel, ROAD_HALF_SPAN) : actor.x0;
  const y = actor.dirY !== 0 ? wrapSigned(actor.y0 + actor.dirY * travel, ROAD_HALF_SPAN) : actor.y0;
  const along = actor.dirX !== 0 ? Math.abs(x) : Math.abs(y);
  const visibility = 1 - smoothstep(31.5, ROAD_HALF_SPAN - 0.8, along);
  return { x, y, z: actor.z0, yaw: actor.yaw, visibility };
}

export function getBestCamerasForPoint(x: number, y: number): { best: CameraDef; second: CameraDef } {
  const ang = Math.atan2(y, x);
  const scored = NUSCENES_CAMERAS.map((cam) => {
    let diff = Math.abs(ang - cam.angle);
    if (diff > Math.PI) diff = Math.PI * 2 - diff;
    return { cam, diff };
  }).sort((a, b) => a.diff - b.diff);
  return { best: scored[0].cam, second: scored[1].cam };
}
