import React, { useEffect, useMemo, useRef } from 'react';
import { CANVAS_PALETTES, ThemeMode } from '../lib/utils';
import {
  buildGlobalMapExtraPoints,
  buildRoadActors,
  buildStaticIntersection,
  getActorPose,
  getBestCamerasForPoint,
  LOOP_FRAMES,
  NUSCENES_CAMERAS,
  QC_METADATA,
  QcIssueId,
  RoadActor,
} from '../engine/sceneData';

export interface StageControlState {
  theme: ThemeMode;
  activeChapter: number; // 0: hero, 1: global-map, 2: multi-frame, 3: bev, 4: qc, 5: metrics
  scrollProgress: number;
  autoLabelOn: boolean;
  sweepTrigger: number;
  explodeZ: boolean;
  frame: number;
  isPlaying: boolean;
  // Chapter 02: Global Map & CheckID
  globalStackFrames: number; // 1 (sparse single frame) .. 40 (dense voxel-stacked map!)
  globalShowTraj: boolean;
  globalShowCheckId: boolean;
  checkIdMerged: boolean;
  // Chapter 04: 360° Best View
  selectedActorId: string;
  // Chapter 05: Fit Ground & Auto QC
  activeQcIssue: QcIssueId;
  fixedIssues: Record<QcIssueId, boolean>;
  surgicalUndone: boolean;
}

interface PersistentLidarStageProps {
  stateRef: React.MutableRefObject<StageControlState>;
  onSelectActor: (id: string) => void;
  onCursorWorldUpdate?: (coords: { x: number; y: number; z: number; dist: number; visible: boolean }) => void;
  onFrameTick?: (frame: number) => void;
}

const BOX_EDGES: [number, number][] = [
  [0, 1],
  [1, 2],
  [2, 3],
  [3, 0],
  [4, 5],
  [5, 6],
  [6, 7],
  [7, 4],
  [0, 4],
  [1, 5],
  [2, 6],
  [3, 7],
];

/** 3D cuboid corners supporting yaw (Z) + roll (X) for kerb tilting! */
function boxCorners(
  cx: number,
  cy: number,
  cz: number,
  l: number,
  w: number,
  h: number,
  yaw: number,
  roll = 0
): [number, number, number][] {
  const hl = l / 2;
  const hw = w / 2;
  const hh = h / 2;
  const cr = Math.cos(roll);
  const sr = Math.sin(roll);
  const cyaw = Math.cos(yaw);
  const syaw = Math.sin(yaw);

  const local: [number, number, number][] = [
    [hl, hw, -hh],
    [hl, -hw, -hh],
    [-hl, -hw, -hh],
    [-hl, hw, -hh],
    [hl, hw, hh],
    [hl, -hw, hh],
    [-hl, -hw, hh],
    [-hl, hw, hh],
  ];

  return local.map(([lx, ly, lz]) => {
    // Roll around vehicle longitudinal X axis (for one-side kerb mount!)
    const ry = ly * cr - lz * sr;
    const rz = ly * sr + lz * cr;
    // Yaw around vertical Z axis
    return [
      cx + lx * cyaw - ry * syaw,
      cy + lx * syaw + ry * cyaw,
      cz + rz,
    ];
  });
}

function lerp(a: number, b: number, t: number) {
  return a + (b - a) * t;
}

export const PersistentLidarStage: React.FC<PersistentLidarStageProps> = ({
  stateRef,
  onSelectActor,
  onCursorWorldUpdate,
  onFrameTick,
}) => {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const staticPts = useMemo(() => buildStaticIntersection(), []);
  const globalExtraPts = useMemo(() => buildGlobalMapExtraPoints(), []);
  const actors = useMemo(() => buildRoadActors(), []);

  const hitboxesRef = useRef<{ id: string; sx: number; sy: number; r: number }[]>([]);

  const orbitRef = useRef({
    dragging: false,
    moved: false,
    lastX: 0,
    lastY: 0,
    yawOffset: 0,
    pitchOffset: 0,
    targetYawOffset: 0,
    targetPitchOffset: 0,
    mouseX: -9999,
    mouseY: -9999,
    mouseInside: false,
  });

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d', { alpha: false });
    if (!ctx) return;

    const resize = () => {
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const w = window.innerWidth;
      const h = window.innerHeight;
      canvas.width = Math.floor(w * dpr);
      canvas.height = Math.floor(h * dpr);
      canvas.style.width = `${w}px`;
      canvas.style.height = `${h}px`;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    };
    resize();
    window.addEventListener('resize', resize);

    // Pitch convention: pitch > 0 = looking DOWN from above; pitch < 0 = looking UP from below ground
    const cam = {
      yaw: -0.62,
      pitch: 0.62,
      dist: 42,
      focusX: 2.5,
      focusY: -0.5,
      focusZ: 0.6,
      screenOffsetX: 0.08,
      screenOffsetY: -0.02,
      explode: 0,
      opacity: 1,
      undoLift: 0,
      globalAlpha: 0,
      stackDepth: 1, // smoothly animated 0 (1 frame sparse) .. 1 (40 frames dense stacked!)
      bevAlpha: 0,
      mergeAnim: 0,
    };

    const fixAnim: Record<QcIssueId, number> = {
      floating: 0,
      kerb: 0,
      flip180: 0,
      duplicate: 0,
    };

    let lastSweepTrigger = stateRef.current.sweepTrigger;
    let sweepRadius = 60;
    let lastNow = performance.now();
    let elapsedPhase = 0;
    let frameFloat = stateRef.current.frame;
    let lastFrameEmit = performance.now();
    let isTabHidden = document.hidden;
    let rafId = 0;

    // Reusable O(1) buffers (zero per-frame heap growth)
    const hitboxesPool: { id: string; sx: number; sy: number; r: number }[] = [];
    const pendingLabels: {
      ax: number;
      ay: number;
      lx: number;
      ly: number;
      w: number;
      text: string;
      stroke: string;
      textColor: string;
      highlight: boolean;
      alpha: number;
    }[] = [];

    const project = (
      wx: number,
      wy: number,
      wz: number,
      w: number,
      h: number
    ): { sx: number; sy: number; scale: number; depth: number } | null => {
      const dx = wx - cam.focusX;
      const dy = wy - cam.focusY;
      const dz = wz - cam.focusZ;

      const cy = Math.cos(cam.yaw);
      const sy = Math.sin(cam.yaw);
      const rx = dx * cy - dy * sy;
      const ry = dx * sy + dy * cy;

      const cp = Math.cos(cam.pitch);
      const sp = Math.sin(cam.pitch);
      const camY = ry * cp + dz * sp;
      const camZ = -ry * sp + dz * cp;

      const depth = cam.dist - camY;
      if (depth <= 2.5) return null;
      const fov = Math.min(w, h) * 1.18;
      const scale = fov / depth;
      return {
        sx: w * (0.5 + cam.screenOffsetX) + rx * scale,
        sy: h * (0.5 + cam.screenOffsetY) - camZ * scale,
        scale,
        depth,
      };
    };

    const actorColor = (actor: RoadActor, pal: (typeof CANVAS_PALETTES)['paper']) => {
      if (actor.source === 'manual') return { hex: pal.sage, rgb: pal.sageRgb };
      if (actor.kind === 'pedestrian' || actor.kind === 'motorcycle')
        return { hex: pal.ochre, rgb: pal.ochreRgb };
      return { hex: pal.cobalt, rgb: pal.cobaltRgb };
    };

    const drawWireframeCuboid = (
      cx: number,
      cy: number,
      cz: number,
      l: number,
      w: number,
      h: number,
      yaw: number,
      stroke: string,
      fillFront: string,
      lineWidth: number,
      dashed: boolean,
      vw: number,
      vh: number,
      roll = 0
    ) => {
      const corners = boxCorners(cx, cy, cz, l, w, h, yaw, roll);
      const proj = corners.map(([x, y, z]) => project(x, y, z, vw, vh));
      if (proj.some((p) => !p)) return null;

      ctx.save();
      if (dashed) ctx.setLineDash([4, 3]);
      ctx.strokeStyle = stroke;
      ctx.lineWidth = lineWidth;
      ctx.beginPath();
      for (let i = 0; i < BOX_EDGES.length; i++) {
        const [a, b] = BOX_EDGES[i];
        const pa = proj[a]!;
        const pb = proj[b]!;
        ctx.moveTo(pa.sx, pa.sy);
        ctx.lineTo(pb.sx, pb.sy);
      }
      ctx.stroke();

      const f0 = proj[0]!;
      const f1 = proj[1]!;
      const f5 = proj[5]!;
      const f4 = proj[4]!;
      ctx.setLineDash([]);
      ctx.beginPath();
      ctx.moveTo(f0.sx, f0.sy);
      ctx.lineTo(f1.sx, f1.sy);
      ctx.lineTo(f5.sx, f5.sy);
      ctx.lineTo(f4.sx, f4.sy);
      ctx.closePath();
      ctx.fillStyle = fillFront;
      ctx.fill();
      ctx.restore();

      return proj as { sx: number; sy: number; scale: number; depth: number }[];
    };

    const render = (now: number) => {
      if (isTabHidden) {
        rafId = 0;
        return;
      }

      const dt = Math.min(0.05, Math.max(0, (now - lastNow) * 0.001));
      lastNow = now;
      elapsedPhase = (elapsedPhase + dt) % (Math.PI * 2 * 120);
      const t = elapsedPhase;
      const st = stateRef.current;
      const pal = CANVAS_PALETTES[st.theme];
      const vw = window.innerWidth;
      const vh = window.innerHeight;
      const isDesktop = vw >= 960;

      // Seamless infinite periodic playback (holds cleanly during close-up Ch 05 QC inspection)
      const shouldAdvance = st.isPlaying && !(st.activeChapter === 4 && !st.surgicalUndone);
      if (shouldAdvance) {
        frameFloat = (frameFloat + dt * 2.2) % LOOP_FRAMES;
        st.frame = frameFloat;
        if (onFrameTick && now - lastFrameEmit > 120) {
          lastFrameEmit = now;
          onFrameTick(Math.floor(frameFloat) % LOOP_FRAMES);
        }
      } else {
        let diff = st.frame - frameFloat;
        if (diff > LOOP_FRAMES / 2) diff -= LOOP_FRAMES;
        if (diff < -LOOP_FRAMES / 2) diff += LOOP_FRAMES;
        frameFloat = (frameFloat + diff * Math.min(1, dt * 8) + LOOP_FRAMES) % LOOP_FRAMES;
      }

      if (st.sweepTrigger !== lastSweepTrigger) {
        lastSweepTrigger = st.sweepTrigger;
        sweepRadius = 0.5;
      }
      if (sweepRadius < 62) {
        sweepRadius += dt * 36;
      }

      // Chapter Camera Choreography (ALL aerial looking DOWN, EXCEPT Ch 05 Fit Ground / QC looking UP at -8°!)
      let tYaw = -0.58 + Math.sin(t * 0.14) * 0.14;
      let tPitch = 0.62 + Math.cos(t * 0.11) * 0.03; // +35.5° aerial
      let tDist = 42;
      let tFx = 2.5;
      let tFy = -0.5;
      let tFz = 0.6;
      let tOffX = isDesktop ? 0.08 : 0;
      let tOffY = -0.02;
      let tExplode = st.explodeZ ? 1 : 0;
      let tOpacity = 1;
      let tGlobalAlpha = 0;
      let tBevAlpha = 0;

      if (st.activeChapter === 1) {
        // Ch 02: Global Map & CheckID — Wide high-altitude stacked world corridor looking DOWN
        tYaw = -0.44 + Math.sin(t * 0.09) * 0.08;
        tPitch = 0.94; // ~54° looking down over the whole stacked trajectory map
        tDist = isDesktop ? 56 : 66;
        tFx = 4;
        tFy = -1;
        tFz = 0;
        tOffX = isDesktop ? 0.14 : 0;
        tOffY = -0.02;
        tExplode = 0;
        tGlobalAlpha = 1;
      } else if (st.activeChapter === 2) {
        // Ch 03: Multi-Frame Batch Edit — Calm softly-faded top-down backdrop behind ortho tiles
        tYaw = -0.52 + t * 0.02;
        tPitch = 1.08; // ~62° aerial
        tDist = 60;
        tFx = 0;
        tFy = 0;
        tFz = 0;
        tOffX = 0;
        tOffY = 0;
        tExplode = 0;
        tOpacity = 0.14;
      } else if (st.activeChapter === 3) {
        // Ch 04: 360° BEV Best View & Orient Anything — Strict top-down BEV looking straight DOWN
        tYaw = -Math.PI / 2;
        tPitch = 1.48; // ~85° top-down
        tDist = isDesktop ? 52 : 62;
        tFx = 0;
        tFy = 0;
        tFz = 0;
        tOffX = isDesktop ? 0.12 : 0;
        tOffY = isDesktop ? -0.06 : 0;
        tExplode = 0;
        tBevAlpha = 1;
      } else if (st.activeChapter === 4) {
        if (st.surgicalUndone) {
          // Pull back above ground so both grounded MANUAL cars show unmistakably
          tYaw = -0.58 + Math.sin(t * 0.14) * 0.1;
          tPitch = 0.62;
          tDist = isDesktop ? 44 : 52;
          tFx = -2;
          tFy = 0;
          tFz = 0.6;
          tOffX = isDesktop ? 0.14 : 0;
          tOffY = -0.02;
        } else {
          // Ch 05: Fit Ground & Auto QC — UNDER-GROUND grazing angle (-8°/-10°) looking slightly UP!
          const qcInfo = QC_METADATA[st.activeQcIssue];
          const targetActor = actors.find((a) => a.id === qcInfo.actorId) || actors[0];
          const pose = getActorPose(targetActor, frameFloat);
          // For kerb roll, align camera slightly behind the car so the sideways roll tilt is super obvious!
          tYaw =
            st.activeQcIssue === 'kerb'
              ? Math.PI / 2 - 0.16 + Math.sin(t * 0.25) * 0.08
              : -0.68 + Math.sin(t * 0.2) * 0.14;
          tPitch = -0.14; // ~-8° under ground looking up at chassis & GroundField plane
          tDist =
            st.activeQcIssue === 'kerb'
              ? 14.5
              : targetActor.kind === 'truck'
              ? 21
              : targetActor.kind === 'pedestrian'
              ? 13.5
              : 17.5;
          tFx = pose.x;
          tFy = pose.y;
          tFz = targetActor.kind === 'truck' ? 0.95 : 0.65;
          tOffX = isDesktop ? 0.15 : 0;
          tOffY = 0.04;
        }
        tExplode = 0;
      } else if (st.activeChapter === 5) {
        // Ch 06: Benchmarks & Deploy — Ultra-quiet top-down blueprint watermark
        tYaw = -0.45 + ((t * 0.025) % (Math.PI * 2));
        tPitch = 1.15;
        tDist = 66;
        tFx = 0;
        tFy = 0;
        tFz = 0;
        tOffX = 0;
        tOffY = 0;
        tExplode = 0;
        tOpacity = 0.1;
      }

      const damp = st.activeChapter === 2 || st.activeChapter === 5 ? 0.92 : 1;
      orbitRef.current.targetYawOffset *= damp;
      orbitRef.current.targetPitchOffset *= damp;
      orbitRef.current.yawOffset = lerp(orbitRef.current.yawOffset, orbitRef.current.targetYawOffset, Math.min(1, dt * 8));
      orbitRef.current.pitchOffset = lerp(orbitRef.current.pitchOffset, orbitRef.current.targetPitchOffset, Math.min(1, dt * 8));

      const k = Math.min(1, dt * 4.8);
      cam.yaw = lerp(cam.yaw, tYaw + orbitRef.current.yawOffset, k);
      cam.pitch = Math.max(-0.42, Math.min(1.52, lerp(cam.pitch, tPitch + orbitRef.current.pitchOffset, k)));
      cam.dist = lerp(cam.dist, tDist, k);
      cam.focusX = lerp(cam.focusX, tFx, k);
      cam.focusY = lerp(cam.focusY, tFy, k);
      cam.focusZ = lerp(cam.focusZ, tFz, k);
      cam.screenOffsetX = lerp(cam.screenOffsetX, tOffX, k);
      cam.screenOffsetY = lerp(cam.screenOffsetY, tOffY, k);
      cam.explode = lerp(cam.explode, tExplode, Math.min(1, dt * 6.5));
      cam.opacity = lerp(cam.opacity, tOpacity, Math.min(1, dt * 5));
      cam.undoLift = lerp(cam.undoLift, st.surgicalUndone ? 1 : 0, Math.min(1, dt * 6));
      cam.globalAlpha = lerp(cam.globalAlpha, tGlobalAlpha, Math.min(1, dt * 5.5));
      const targetStack = (st.globalStackFrames - 1) / 39;
      cam.stackDepth = lerp(cam.stackDepth, targetStack, Math.min(1, dt * 7));
      cam.bevAlpha = lerp(cam.bevAlpha, tBevAlpha, Math.min(1, dt * 5.5));
      cam.mergeAnim = lerp(cam.mergeAnim, st.checkIdMerged ? 1 : 0, Math.min(1, dt * 6));

      (Object.keys(fixAnim) as QcIssueId[]).forEach((id) => {
        fixAnim[id] = lerp(fixAnim[id], st.fixedIssues[id] ? 1 : 0, Math.min(1, dt * 7.5));
      });

      // Clear background
      ctx.fillStyle = pal.bg;
      ctx.fillRect(0, 0, vw, vh);

      const bgGrad = ctx.createRadialGradient(
        vw * (0.5 + cam.screenOffsetX),
        vh * 0.5,
        20,
        vw * (0.5 + cam.screenOffsetX),
        vh * 0.5,
        Math.max(vw, vh) * 0.72
      );
      bgGrad.addColorStop(0, pal.bgTint);
      bgGrad.addColorStop(1, 'transparent');
      ctx.fillStyle = bgGrad;
      ctx.fillRect(0, 0, vw, vh);

      ctx.save();
      ctx.globalAlpha = cam.opacity;

      const zGround = -cam.explode * 3.8;
      const zPoints = 0;
      const zBoxes = cam.explode * 4.2;

      // 1. Subtle 3D Drafting Ground Grid (GroundField elevation raster)
      const gridSpan = cam.globalAlpha > 0.2 ? 48 : 36;
      const gridStep = 6;
      ctx.strokeStyle = pal.grid;
      ctx.lineWidth = 1;
      ctx.beginPath();
      for (let g = -gridSpan; g <= gridSpan; g += gridStep) {
        const a = project(g, -gridSpan, zGround, vw, vh);
        const b = project(g, gridSpan, zGround, vw, vh);
        if (a && b) {
          ctx.moveTo(a.sx, a.sy);
          ctx.lineTo(b.sx, b.sy);
        }
        const c = project(-gridSpan, g, zGround, vw, vh);
        const d = project(gridSpan, g, zGround, vw, vh);
        if (c && d) {
          ctx.moveTo(c.sx, c.sy);
          ctx.lineTo(d.sx, d.sy);
        }
      }
      ctx.stroke();

      // Kerb step visual plane around car-14 during Ch 05 kerb roll inspection!
      if (st.activeChapter === 4 && st.activeQcIssue === 'kerb' && !st.surgicalUndone) {
        // Road slab (left/north of y = -8.7) at z = 0 vs Pavement slab (right/south of y = -8.7) at z = +0.28 (15cm+ stepped visual!)
        const roadCorners = [
          project(15.2, -6.2, 0, vw, vh),
          project(23.2, -6.2, 0, vw, vh),
          project(23.2, -8.8, 0, vw, vh),
          project(15.2, -8.8, 0, vw, vh),
        ];
        const paveCorners = [
          project(15.2, -8.8, 0.34, vw, vh),
          project(23.2, -8.8, 0.34, vw, vh),
          project(23.2, -11.4, 0.34, vw, vh),
          project(15.2, -11.4, 0.34, vw, vh),
        ];
        if (roadCorners.every(Boolean) && paveCorners.every(Boolean)) {
          ctx.save();
          // Road level (sage)
          ctx.beginPath();
          roadCorners.forEach((p, i) => (i === 0 ? ctx.moveTo(p!.sx, p!.sy) : ctx.lineTo(p!.sx, p!.sy)));
          ctx.closePath();
          ctx.fillStyle = `rgba(${pal.sageRgb.join(',')}, 0.12)`;
          ctx.strokeStyle = pal.sage;
          ctx.lineWidth = 1.2;
          ctx.fill();
          ctx.stroke();

          // Pavement level (+15 cm kerb step guarded by TRAVEL)
          ctx.beginPath();
          paveCorners.forEach((p, i) => (i === 0 ? ctx.moveTo(p!.sx, p!.sy) : ctx.lineTo(p!.sx, p!.sy)));
          ctx.closePath();
          ctx.fillStyle = `rgba(${pal.ochreRgb.join(',')}, 0.16)`;
          ctx.strokeStyle = pal.ochre;
          ctx.lineWidth = 1.4;
          ctx.fill();
          ctx.stroke();

          // Vertical kerb edge riser highlight
          const kA = project(15.2, -8.8, 0, vw, vh)!;
          const kB = project(15.2, -8.8, 0.34, vw, vh)!;
          ctx.strokeStyle = pal.signal;
          ctx.lineWidth = 2.2;
          ctx.beginPath();
          ctx.moveTo(kA.sx, kA.sy);
          ctx.lineTo(kB.sx, kB.sy);
          ctx.stroke();
          ctx.fillStyle = pal.ochre;
          ctx.font = '600 10px "JetBrains Mono", monospace';
          ctx.fillText('TRAVEL KERB +15cm', kB.sx - 122, kB.sy - 4);
          ctx.restore();
        }
      }

      // Exploded Z-layer labels (updated to accurate GroundField papers!)
      if (cam.explode > 0.2) {
        ctx.save();
        ctx.globalAlpha = cam.opacity * cam.explode * 0.94;
        const layerSpecs = [
          { z: zGround, label: '01 · PATCHWORK++ / GROUNDGRID / TRAVEL', color: pal.sage },
          { z: zPoints, label: '02 · LIDAR_TOP POINT CLOUD', color: pal.ink },
          { z: zBoxes, label: '03 · 0.20m BEV VOXEL CUBOIDS', color: pal.signal },
        ];
        ctx.font = '500 9.5px "JetBrains Mono", monospace';
        layerSpecs.forEach((ls) => {
          const p = project(-18, -14, ls.z, vw, vh);
          if (!p) return;
          const tw = ctx.measureText(ls.label).width;
          const boxW = tw + 14;
          const boxX = Math.max(24, p.sx - 28 - boxW);
          ctx.strokeStyle = ls.color;
          ctx.lineWidth = 1;
          ctx.setLineDash([2, 3]);
          ctx.beginPath();
          ctx.moveTo(p.sx, p.sy);
          ctx.lineTo(boxX + boxW, p.sy);
          ctx.stroke();
          ctx.setLineDash([]);

          ctx.fillStyle = pal.chipBg;
          ctx.strokeStyle = pal.chipBorder;
          ctx.beginPath();
          ctx.roundRect(boxX, p.sy - 10, boxW, 19, 4);
          ctx.fill();
          ctx.stroke();

          ctx.fillStyle = ls.color;
          ctx.fillText(ls.label, boxX + 7, p.sy + 3);
        });
        ctx.restore();
      }

      // 2. Concentric Patchwork++ CZM / Range Rings (30m / 50m / 80m)
      [12, 24, 38].forEach((radius, idx) => {
        ctx.beginPath();
        let started = false;
        for (let i = 0; i <= 84; i++) {
          const ang = (i / 84) * Math.PI * 2;
          const p = project(Math.cos(ang) * radius, Math.sin(ang) * radius, zGround + 0.02, vw, vh);
          if (!p) continue;
          if (!started) {
            ctx.moveTo(p.sx, p.sy);
            started = true;
          } else {
            ctx.lineTo(p.sx, p.sy);
          }
        }
        ctx.strokeStyle = pal.ring;
        ctx.lineWidth = idx === 1 ? 1.1 : 0.85;
        ctx.setLineDash(idx === 2 ? [4, 5] : []);
        ctx.stroke();
        ctx.setLineDash([]);

        const lp = project(radius + 0.6, 0.5, zGround + 0.05, vw, vh);
        if (lp) {
          ctx.fillStyle = pal.ringText;
          ctx.font = '500 9.5px "JetBrains Mono", monospace';
          ctx.fillText(idx === 0 ? '30m' : idx === 1 ? '50m' : '80m', lp.sx, lp.sy);
        }
      });

      // 3. Chapter 02 — GLOBAL MAP: Voxel-Stacked Corridor + Ego Path + Track Trajectories + CheckID Occlusion Merge!
      if (cam.globalAlpha > 0.03) {
        ctx.save();
        ctx.globalAlpha = cam.opacity * cam.globalAlpha;

        // Extra dense voxel-stacked multi-frame global map point cloud (1f sparse → 40f solid architecture & parked cars!)
        if (cam.stackDepth > 0.02) {
          for (let i = 0; i < globalExtraPts.length; i++) {
            const gp = globalExtraPts[i];
            if (gp.tier > cam.stackDepth) continue;
            const p = project(gp.x, gp.y, gp.z, vw, vh);
            if (!p || p.sx < -4 || p.sx > vw + 4 || p.sy < -4 || p.sy > vh + 4) continue;
            if (gp.kind === 'parked') {
              ctx.fillStyle = `rgba(${pal.cobaltRgb.join(',')}, ${0.88 * cam.stackDepth})`;
              ctx.fillRect(p.sx, p.sy, 2.6, 2.6);
            } else if (gp.kind === 'wall') {
              ctx.fillStyle = `rgba(${pal.cobaltRgb.join(',')}, ${0.42 * cam.stackDepth})`;
              ctx.fillRect(p.sx, p.sy, 2.2, 2.2);
            } else if (gp.kind === 'curb' || gp.kind === 'lane') {
              ctx.fillStyle = `rgba(${pal.laneDot.join(',')}, ${0.68 * cam.stackDepth})`;
              ctx.fillRect(p.sx, p.sy, 2.0, 2.0);
            } else {
              ctx.fillStyle = `rgba(${pal.groundDot.join(',')}, ${0.44 * cam.stackDepth})`;
              ctx.fillRect(p.sx, p.sy, 1.9, 1.9);
            }
          }

          // Crisp wireframe outlines on the accumulated roadside parked cars once stacked!
          if (cam.stackDepth > 0.35) {
            ctx.save();
            ctx.globalAlpha = cam.opacity * cam.globalAlpha * Math.min(1, (cam.stackDepth - 0.35) * 1.8);
            const parkedBoxes: [number, number, number, number, number, number, string][] = [
              [25.5, 6.2, 4.4, 1.9, 1.5, 0, '#31'],
              [32.0, 6.2, 4.5, 1.95, 1.55, 0, '#32'],
              [-28.5, 6.0, 4.4, 1.9, 1.5, Math.PI, '#28'],
              [-26.0, -6.2, 5.1, 2.05, 1.9, 0, '#29'],
              [6.4, 21.5, 4.4, 1.9, 1.5, Math.PI / 2, '#35'],
              [6.4, 28.0, 4.5, 1.95, 1.55, Math.PI / 2, '#36'],
            ];
            parkedBoxes.forEach(([cx, cy, l, w, h, yaw]) => {
              drawWireframeCuboid(
                cx,
                cy,
                h / 2 + 0.1,
                l,
                w,
                h,
                yaw,
                pal.cobalt,
                `rgba(${pal.cobaltRgb.join(',')}, 0.14)`,
                1.2,
                false,
                vw,
                vh
              );
            });
            ctx.restore();
          }
        }

        // Ego Trajectory Spine across the entire 40-frame job (global frame)
        if (st.globalShowTraj) {
          ctx.beginPath();
          let started = false;
          for (let s = -34; s <= 34; s += 2) {
            const ey = Math.sin(s * 0.055) * 1.4;
            const ep = project(s, ey, 0.14, vw, vh);
            if (!ep) continue;
            if (!started) {
              ctx.moveTo(ep.sx, ep.sy);
              started = true;
            } else {
              ctx.lineTo(ep.sx, ep.sy);
            }
          }
          ctx.strokeStyle = pal.ink;
          ctx.lineWidth = 2.2;
          ctx.stroke();

          // Keyframe tick dots along ego path
          for (let s = -30; s <= 30; s += 10) {
            const ep = project(s, Math.sin(s * 0.055) * 1.4, 0.14, vw, vh);
            if (!ep) continue;
            ctx.beginPath();
            ctx.arc(ep.sx, ep.sy, 2.8, 0, Math.PI * 2);
            ctx.fillStyle = pal.bg;
            ctx.fill();
            ctx.strokeStyle = pal.ink;
            ctx.lineWidth = 1.4;
            ctx.stroke();
          }

          const egoTag = project(14, 1.9, 0.4, vw, vh);
          if (egoTag) {
            ctx.fillStyle = pal.ink;
            ctx.font = '600 9.5px "JetBrains Mono", monospace';
            ctx.fillText('EGO PATH · f00→f39', egoTag.sx, egoTag.sy - 6);
          }

          // Cross-street & opposite lane full-scene continuous track splines
          const laneSplines: { pts: [number, number][]; color: string; tag: string }[] = [
            {
              pts: [
                [-34, 3.6],
                [-10, 3.6],
                [12, 3.6],
                [34, 3.6],
              ],
              color: pal.cobalt,
              tag: 'trk #01',
            },
            {
              pts: [
                [-3.9, 34],
                [-3.9, 10],
                [-3.9, -12],
                [-3.9, -34],
              ],
              color: pal.cobalt,
              tag: 'trk #09',
            },
            {
              pts: [
                [4.1, -32],
                [4.8, -10],
                [3.4, 12],
                [4.1, 32],
              ],
              color: pal.ochre,
              tag: 'trk #19',
            },
          ];
          laneSplines.forEach((sp) => {
            ctx.beginPath();
            sp.pts.forEach(([sx, sy], i) => {
              const p = project(sx, sy, 0.16, vw, vh);
              if (p) i === 0 ? ctx.moveTo(p.sx, p.sy) : ctx.lineTo(p.sx, p.sy);
            });
            ctx.strokeStyle = sp.color;
            ctx.globalAlpha = cam.opacity * cam.globalAlpha * 0.45;
            ctx.lineWidth = 1.8;
            ctx.stroke();
          });
          ctx.globalAlpha = cam.opacity * cam.globalAlpha;
        }

        // CheckID Demo: Broken Track #42A → Occluded behind #04 (6 frames) → #42B!
        if (st.globalShowCheckId) {
          const merged = cam.mergeAnim;
          const colorA = merged > 0.5 ? pal.sage : pal.cobalt;
          const colorB = merged > 0.5 ? pal.sage : pal.signal;

          // Segment A: x = -22 → -4, y = -11.6
          const aStart = project(-22, -11.6, 0.45, vw, vh);
          const aEnd = project(-4, -11.6, 0.45, vw, vh);
          // Occlusion gap: x = -4 → +12, y = -11.6 (occluded by parked truck blocker!)
          const bStart = project(12, -11.6, 0.45, vw, vh);
          const bEnd = project(29, -11.6, 0.45, vw, vh);
          const blockerPos: [number, number] = [3.5, -5.6];

          // Occluder box (#04 silhouette) + raycast line from LiDAR (0,0) through blocker to gap center
          if (merged < 0.92) {
            const egoP = project(0, 0, 0.6, vw, vh);
            const gapMid = project(4.2, -11.6, 0.5, vw, vh);
            if (egoP && gapMid) {
              ctx.save();
              ctx.globalAlpha = cam.opacity * cam.globalAlpha * (1 - merged) * 0.72;
              ctx.strokeStyle = pal.signal;
              ctx.lineWidth = 1.2;
              ctx.setLineDash([2, 3]);
              ctx.beginPath();
              ctx.moveTo(egoP.sx, egoP.sy);
              ctx.lineTo(gapMid.sx, gapMid.sy);
              ctx.stroke();
              ctx.setLineDash([]);
              ctx.restore();
            }
          }

          drawWireframeCuboid(
            blockerPos[0],
            blockerPos[1],
            1.35,
            6.8,
            2.5,
            2.7,
            0,
            pal.inkMuted,
            'rgba(120,116,108,0.16)',
            1.2,
            false,
            vw,
            vh
          );

          // Trajectory A
          if (aStart && aEnd) {
            ctx.strokeStyle = colorA;
            ctx.lineWidth = 3;
            ctx.beginPath();
            ctx.moveTo(aStart.sx, aStart.sy);
            ctx.lineTo(aEnd.sx, aEnd.sy);
            ctx.stroke();
          }
          // Ghost last box of A & first box of B
          drawWireframeCuboid(-4, -11.6, 0.78, 4.3, 1.9, 1.5, 0, colorA, 'transparent', 1.7, false, vw, vh);
          drawWireframeCuboid(12, -11.6, 0.78, 4.3, 1.9, 1.5, 0, colorB, 'transparent', 1.7, false, vw, vh);

          // Trajectory B
          if (bStart && bEnd) {
            ctx.strokeStyle = colorB;
            ctx.lineWidth = 3;
            ctx.beginPath();
            ctx.moveTo(bStart.sx, bStart.sy);
            ctx.lineTo(bEnd.sx, bEnd.sy);
            ctx.stroke();
          }

          // Connecting CheckID gap link (interpolated occluded boxes when merged!)
          if (aEnd && bStart) {
            ctx.strokeStyle = merged > 0.5 ? pal.sage : pal.signal;
            ctx.lineWidth = merged > 0.5 ? 2.8 : 2;
            ctx.setLineDash(merged > 0.5 ? [6, 3] : [4, 4]);
            ctx.beginPath();
            ctx.moveTo(aEnd.sx, aEnd.sy);
            ctx.lineTo(bStart.sx, bStart.sy);
            ctx.stroke();
            ctx.setLineDash([]);
          }

          // When merged, render 2 interpolated `occluded` ghost cuboids smoothly bridging the 6-frame gap!
          if (merged > 0.1) {
            ctx.save();
            ctx.globalAlpha = cam.opacity * cam.globalAlpha * merged * 0.85;
            [1.3, 6.7].forEach((gx) => {
              drawWireframeCuboid(gx, -11.6, 0.78, 4.3, 1.9, 1.5, 0, pal.sage, 'rgba(43,106,88,0.12)', 1.2, true, vw, vh);
            });
            ctx.restore();
          }

          // Crisp floating tags for #42A, gap status, #42B
          const drawTag = (wx: number, wy: number, wz: number, text: string, col: string) => {
            const p = project(wx, wy, wz, vw, vh);
            if (!p) return;
            ctx.font = '600 10.5px "JetBrains Mono", monospace';
            const tw = ctx.measureText(text).width;
            ctx.fillStyle = pal.chipBg;
            ctx.strokeStyle = col;
            ctx.lineWidth = 1.25;
            ctx.beginPath();
            ctx.roundRect(p.sx - tw / 2 - 7, p.sy - 11, tw + 14, 21, 5);
            ctx.fill();
            ctx.stroke();
            ctx.fillStyle = col;
            ctx.fillText(text, p.sx - tw / 2, p.sy + 3.5);
          };

          drawTag(-13, -11.6, 1.8, merged > 0.5 ? 'ID #42 · f04–f36' : 'ID #42A (f04–f15)', colorA);
          drawTag(
            4,
            -11.6,
            2.6,
            merged > 0.5 ? 'MERGED · occluded=true (6f) ✓' : 'HIDDEN BEHIND #04 · Δ0.34m · 0.91',
            merged > 0.5 ? pal.sage : pal.signal
          );
          if (merged <= 0.5) {
            drawTag(20.5, -11.6, 1.8, 'ID #42B (f22–f36)', colorB);
          }
        }

        ctx.restore();
      }

      // 4. Chapter 04 — 360° 6-Camera FOV Wedges in Bird's-Eye-View
      if (cam.bevAlpha > 0.02) {
        const selectedActor = actors.find((a) => a.id === st.selectedActorId) || actors[0];
        const selPose = getActorPose(selectedActor, frameFloat);
        const { best, second } = getBestCamerasForPoint(selPose.x, selPose.y);
        const egoCenter = project(0, 0, 0.2, vw, vh);

        if (egoCenter) {
          ctx.save();
          NUSCENES_CAMERAS.forEach((cdef) => {
            const isBest = cdef.id === best.id;
            const isSecond = cdef.id === second.id;
            const wedgeR = isBest ? 33 : isSecond ? 28 : 22;

            ctx.beginPath();
            ctx.moveTo(egoCenter.sx, egoCenter.sy);
            const steps = 20;
            for (let i = 0; i <= steps; i++) {
              const a = cdef.angle - cdef.halfFov * 0.92 + (i / steps) * (cdef.halfFov * 1.84);
              const p = project(Math.cos(a) * wedgeR, Math.sin(a) * wedgeR, 0.1, vw, vh);
              if (p) ctx.lineTo(p.sx, p.sy);
            }
            ctx.closePath();

            if (isBest) {
              ctx.fillStyle = `rgba(${pal.signalRgb.join(',')}, ${0.15 * cam.bevAlpha})`;
              ctx.strokeStyle = `rgba(${pal.signalRgb.join(',')}, ${0.72 * cam.bevAlpha})`;
              ctx.lineWidth = 1.6;
            } else if (isSecond) {
              ctx.fillStyle = `rgba(${pal.cobaltRgb.join(',')}, ${0.09 * cam.bevAlpha})`;
              ctx.strokeStyle = `rgba(${pal.cobaltRgb.join(',')}, ${0.42 * cam.bevAlpha})`;
              ctx.lineWidth = 1;
            } else {
              ctx.fillStyle = `rgba(128,124,116, ${0.025 * cam.bevAlpha})`;
              ctx.strokeStyle = `rgba(128,124,116, ${0.16 * cam.bevAlpha})`;
              ctx.lineWidth = 0.75;
            }
            ctx.fill();
            ctx.stroke();

            const labelP = project(
              Math.cos(cdef.angle) * (wedgeR + 2.8),
              Math.sin(cdef.angle) * (wedgeR + 2.8),
              0.2,
              vw,
              vh
            );
            if (labelP) {
              const tag = isBest ? `★ ${cdef.short}` : isSecond ? `#2 ${cdef.short}` : cdef.short;
              ctx.font = `${isBest ? '600' : '500'} 9.5px "JetBrains Mono", monospace`;
              const tw = ctx.measureText(tag).width;
              ctx.fillStyle = isBest ? pal.signal : isSecond ? pal.cobalt : pal.inkMuted;
              ctx.globalAlpha = cam.opacity * cam.bevAlpha;
              ctx.fillText(tag, labelP.sx - tw / 2, labelP.sy + 3);
            }
          });
          ctx.restore();
        }
      }

      // Ambient radar sweep + manual vermilion laser dome
      const ambientSweep = (t * 9.5) % 44;
      const drawSweepRing = (rad: number, alpha: number, width: number, rgb: [number, number, number]) => {
        if (rad <= 0.5 || rad >= 48) return;
        ctx.beginPath();
        let started = false;
        for (let i = 0; i <= 72; i++) {
          const ang = (i / 72) * Math.PI * 2;
          const p = project(Math.cos(ang) * rad, Math.sin(ang) * rad, zPoints + 0.08, vw, vh);
          if (!p) continue;
          if (!started) {
            ctx.moveTo(p.sx, p.sy);
            started = true;
          } else {
            ctx.lineTo(p.sx, p.sy);
          }
        }
        ctx.strokeStyle = `rgba(${rgb.join(',')}, ${alpha})`;
        ctx.lineWidth = width;
        ctx.stroke();
      };

      if (cam.globalAlpha < 0.7) {
        drawSweepRing(ambientSweep, Math.max(0, 0.24 * (1 - ambientSweep / 44)), 1.1, pal.signalRgb);
      }
      if (sweepRadius < 48) {
        drawSweepRing(sweepRadius, Math.max(0, 0.85 * (1 - sweepRadius / 48)), 2.5, pal.signalRgb);
      }

      // 5. Static Intersection Point Cloud
      const mx = orbitRef.current.mouseX;
      const my = orbitRef.current.mouseY;
      const checkMouse = orbitRef.current.mouseInside && (st.activeChapter === 0 || st.activeChapter === 1 || st.activeChapter === 3);

      const isSparseGlobalSingleFrame = cam.globalAlpha > 0.35 && cam.stackDepth < 0.5;
      const staticStep = isSparseGlobalSingleFrame ? Math.round(lerp(3, 1, cam.stackDepth * 2)) : 1;

      for (let i = 0; i < staticPts.length; i += staticStep) {
        const pt = staticPts[i];
        // When inspecting 1 sparse frame in Global Map, also clip far buildings so 40f stack feels HUGE!
        if (cam.globalAlpha > 0.45 && cam.stackDepth < 0.25 && pt.dist > 25 && i % 2 === 0) continue;
        const pz = pt.kind === 'ground' || pt.kind === 'lane' ? pt.z + zGround : pt.z + zPoints;
        const p = project(pt.x, pt.y, pz, vw, vh);
        if (!p || p.sx < -4 || p.sx > vw + 4 || p.sy < -4 || p.sy > vh + 4) continue;

        const onLaser = Math.abs(pt.dist - sweepRadius) < 1.6;
        const onAmbient = cam.globalAlpha < 0.7 && Math.abs(pt.dist - ambientSweep) < 0.85;

        let rgb = pal.groundDot;
        let alpha = 0.42;
        let sz = 1.45;

        if (pt.kind === 'lane') {
          rgb = pal.laneDot;
          alpha = 0.72;
          sz = 1.7;
        } else if (pt.kind === 'building') {
          rgb = pal.envDot;
          alpha = 0.26;
          sz = 1.35;
        } else if (pt.kind === 'tree') {
          rgb = pal.treeDot;
          alpha = 0.5;
          sz = 1.8;
        } else if (pt.kind === 'pole') {
          rgb = pal.laneDot;
          alpha = 0.62;
          sz = 1.65;
        } else if (pt.kind === 'curb') {
          rgb = pal.envDot;
          alpha = 0.36;
          sz = 1.35;
        }

        if (checkMouse) {
          const dm = Math.hypot(p.sx - mx, p.sy - my);
          if (dm < 88) {
            const boost = 1 - dm / 88;
            rgb = pal.signalRgb;
            alpha = Math.min(0.95, alpha + boost * 0.55);
            sz += boost * 1.1;
          }
        }

        if (onLaser || (onAmbient && pt.kind !== 'building')) {
          rgb = pal.signalRgb;
          alpha = onLaser ? 0.95 : Math.min(0.75, alpha + 0.24);
          sz = onLaser ? 2.4 : sz + 0.3;
        }

        ctx.fillStyle = `rgba(${rgb[0]}, ${rgb[1]}, ${rgb[2]}, ${alpha})`;
        ctx.fillRect(p.sx, p.sy, sz, sz);
      }

      // 6. Ego Vehicle at Origin
      drawWireframeCuboid(
        0,
        0,
        0.65 + zPoints,
        3.8,
        1.75,
        1.25,
        0,
        pal.ink,
        `rgba(${pal.signalRgb.join(',')}, 0.22)`,
        1.4,
        false,
        vw,
        vh
      );
      const egoTop = project(0, 0, 1.55 + zPoints, vw, vh);
      if (egoTop) {
        ctx.beginPath();
        ctx.arc(egoTop.sx, egoTop.sy, 3.8, 0, Math.PI * 2);
        ctx.fillStyle = pal.signal;
        ctx.fill();
      }

      // 7. Dynamic Road Actors (seamless O(1) periodic loop!)
      hitboxesPool.length = 0;
      pendingLabels.length = 0;

      actors.forEach((actor) => {
        const pose = getActorPose(actor, frameFloat);
        const isQcTarget = st.activeChapter === 4 && !st.surgicalUndone && actor.qcIssue === st.activeQcIssue;
        const vis = isQcTarget ? 1 : pose.visibility;
        if (vis <= 0.02) return;

        // Keep ALL objects super vivid & clearly legible on Global Map (zero dull dimming!)
        const globalDim = 1;
        const inGlobalStacked = cam.globalAlpha > 0.4 && cam.stackDepth > 0.25;
        const inGlobalSparse = cam.globalAlpha > 0.4 && cam.stackDepth <= 0.25;

        const actorDist = Math.hypot(pose.x, pose.y);
        const col = actorColor(actor, pal);
        const isSelected = actor.id === st.selectedActorId;
        const centerProj = project(pose.x, pose.y, pose.z + zPoints, vw, vh);

        if (centerProj && vis > 0.35) {
          hitboxesPool.push({
            id: actor.id,
            sx: centerProj.sx,
            sy: centerProj.sy,
            r: Math.max(22, actor.l * centerProj.scale * 0.55),
          });
        }

        const labeledBySweep = sweepRadius >= 48 || actorDist <= sweepRadius;
        const shouldDrawBox =
          st.activeChapter >= 1 ? true : st.autoLabelOn && labeledBySweep;

        // Wrap-safe motion trajectory ribbon
        if (
          shouldDrawBox &&
          actor.pathType !== 'parked' &&
          !(actor.source === 'auto' && cam.undoLift > 0.85)
        ) {
          ctx.beginPath();
          let hasPrev = false;
          let prevWx = 0;
          let prevWy = 0;
          for (let df = -6; df <= 3; df += 1) {
            const sp = getActorPose(actor, frameFloat + df * 0.65);
            if (sp.visibility < 0.08) {
              hasPrev = false;
              continue;
            }
            const tp = project(sp.x, sp.y, 0.08 + zGround, vw, vh);
            if (!tp) {
              hasPrev = false;
              continue;
            }
            if (!hasPrev || Math.hypot(sp.x - prevWx, sp.y - prevWy) > 10) {
              ctx.moveTo(tp.sx, tp.sy);
            } else {
              ctx.lineTo(tp.sx, tp.sy);
            }
            prevWx = sp.x;
            prevWy = sp.y;
            hasPrev = true;
          }
          ctx.strokeStyle = `rgba(${col.rgb.join(',')}, ${
            0.38 * vis * globalDim * (1 - (actor.source === 'auto' ? cam.undoLift : 0))
          })`;
          ctx.lineWidth = 1.6;
          ctx.setLineDash([4, 4]);
          ctx.stroke();
          ctx.setLineDash([]);
        }

        // Compute kerb roll tilt for car-14 points & box
        const kerbTargetRoll = actor.id === 'car-14' ? -0.17 : 0; // visually clear 3.9° exaggerated slightly to read cleanly in 3D
        const boxRoll =
          actor.id === 'car-14' && st.activeChapter === 4 && st.activeQcIssue === 'kerb'
            ? kerbTargetRoll * fixAnim.kerb
            : actor.id === 'car-14'
            ? kerbTargetRoll
            : 0;

        // In Global Map stacked mode: draw multi-frame ghosted motion snapshots so moving objects stand out clearly!
        if (inGlobalStacked && actor.pathType !== 'parked' && actor.kind !== 'pedestrian') {
          const ghosts = cam.stackDepth > 0.65 ? [-4, -2, -1] : [-2];
          ghosts.forEach((gf, gi) => {
            const gp = getActorPose(actor, frameFloat + gf * 1.15);
            if (gp.visibility < 0.12 || Math.hypot(gp.x - pose.x, gp.y - pose.y) > 14) return;
            ctx.save();
            ctx.globalAlpha = cam.opacity * cam.globalAlpha * cam.stackDepth * (0.14 + gi * 0.08);
            drawWireframeCuboid(
              gp.x,
              gp.y,
              gp.z,
              actor.l,
              actor.w,
              actor.h,
              gp.yaw,
              col.hex,
              `rgba(${col.rgb.join(',')}, 0.14)`,
              1.0,
              false,
              vw,
              vh
            );
            ctx.restore();
          });
        }

        // Draw actor's 3D point cluster (sparse partial scan in 1-Frame Global mode vs dense solid voxel silhouette in 40-Frame stack!)
        const cosY = Math.cos(pose.yaw);
        const sinY = Math.sin(pose.yaw);
        const crPt = Math.cos(kerbTargetRoll);
        const srPt = Math.sin(kerbTargetRoll);
        const ptStep = inGlobalSparse ? 3 : 1;
        const ptSize = inGlobalStacked ? 2.65 : inGlobalSparse ? 1.55 : 2.15;
        for (let i = 0; i < actor.points.length; i += ptStep) {
          const lp = actor.points[i];
          const rly = lp.ly * crPt - lp.lz * srPt;
          const rlz = lp.ly * srPt + lp.lz * crPt;
          const wx = pose.x + lp.lx * cosY - rly * sinY;
          const wy = pose.y + lp.lx * sinY + rly * cosY;
          const wz = pose.z + rlz + zPoints + (actor.id === 'car-14' ? 0.14 : 0);
          const pp = project(wx, wy, wz, vw, vh);
          if (!pp) continue;

          if (lp.isPose && shouldDrawBox && st.activeChapter === 4) {
            ctx.beginPath();
            ctx.arc(pp.sx, pp.sy, 3.4, 0, Math.PI * 2);
            ctx.fillStyle = pal.signal;
            ctx.fill();
            continue;
          }

          if (!shouldDrawBox) {
            ctx.fillStyle = `rgba(${pal.laneDot.join(',')}, ${0.78 * vis * globalDim})`;
          } else {
            ctx.fillStyle = `rgba(${col.rgb.join(',')}, ${(inGlobalSparse ? 0.58 : 0.94) * vis * globalDim})`;
          }
          ctx.fillRect(pp.sx, pp.sy, ptSize, ptSize);
        }

        if (!shouldDrawBox) return;

        const boxUndo = actor.source === 'auto' ? cam.undoLift : 0;
        if (boxUndo > 0.98) return;

        let dzFault = actor.id === 'car-14' ? 0.14 : 0;
        let dyawFault = 0;
        let isFocusedFault = false;
        let strokeCol = isSelected && (st.activeChapter === 0 || st.activeChapter === 3) ? pal.signal : col.hex;

        if (st.activeChapter === 4 && actor.qcIssue === st.activeQcIssue) {
          const fixed = fixAnim[actor.qcIssue];
          isFocusedFault = true;
          if (actor.qcIssue === 'floating') dzFault = 0.78 * (1 - fixed);
          if (actor.qcIssue === 'kerb') dzFault = 0.14 * fixed;
          if (actor.qcIssue === 'flip180') dyawFault = Math.PI * (1 - fixed);
          strokeCol = fixed > 0.8 ? pal.sage : actor.qcIssue === 'kerb' ? pal.ochre : pal.signal;
        }

        const finalZ = pose.z + zBoxes + dzFault + boxUndo * 5.2;
        const finalYaw = pose.yaw + dyawFault;

        ctx.save();
        ctx.globalAlpha = cam.opacity * vis * globalDim * (1 - boxUndo);

        if (cam.explode > 0.15) {
          const b0 = project(pose.x, pose.y, pose.z - actor.h / 2 + zGround, vw, vh);
          const b1 = project(pose.x, pose.y, finalZ - actor.h / 2, vw, vh);
          if (b0 && b1) {
            ctx.strokeStyle = `rgba(${col.rgb.join(',')}, ${0.35 * cam.explode})`;
            ctx.setLineDash([2, 3]);
            ctx.beginPath();
            ctx.moveTo(b0.sx, b0.sy);
            ctx.lineTo(b1.sx, b1.sy);
            ctx.stroke();
            ctx.setLineDash([]);
          }
        }

        drawWireframeCuboid(
          pose.x,
          pose.y,
          finalZ,
          actor.l,
          actor.w,
          actor.h,
          finalYaw,
          strokeCol,
          `rgba(${(isFocusedFault && fixAnim[actor.qcIssue!] < 0.8) || isSelected ? pal.signalRgb.join(',') : col.rgb.join(',')}, ${isSelected || isFocusedFault ? 0.2 : 0.1})`,
          isSelected || isFocusedFault ? 2.1 : 1.3,
          false,
          vw,
          vh,
          boxRoll
        );

        // Heading vector arrow
        const hStart = project(pose.x, pose.y, finalZ, vw, vh);
        const hEnd = project(
          pose.x + Math.cos(finalYaw) * (actor.l * 0.68 + 0.9),
          pose.y + Math.sin(finalYaw) * (actor.l * 0.68 + 0.9),
          finalZ,
          vw,
          vh
        );
        if (hStart && hEnd) {
          ctx.strokeStyle = strokeCol;
          ctx.lineWidth = isFocusedFault ? 2.4 : 1.4;
          ctx.beginPath();
          ctx.moveTo(hStart.sx, hStart.sy);
          ctx.lineTo(hEnd.sx, hEnd.sy);
          ctx.stroke();
          ctx.beginPath();
          ctx.arc(hEnd.sx, hEnd.sy, isFocusedFault ? 3.5 : 2.2, 0, Math.PI * 2);
          ctx.fillStyle = strokeCol;
          ctx.fill();
        }

        // Ch 05 Geometric Fault Callouts
        if (isFocusedFault && actor.qcIssue === 'floating' && fixAnim.floating < 0.9) {
          const fAlpha = 1 - fixAnim.floating;
          drawWireframeCuboid(
            pose.x,
            pose.y,
            0.03,
            actor.l,
            actor.w,
            0.02,
            pose.yaw,
            pal.sage,
            pal.planeFill,
            1.2,
            true,
            vw,
            vh
          );
          const gPt = project(pose.x + actor.l * 0.5, pose.y - actor.w * 0.5, 0, vw, vh);
          const fPt = project(pose.x + actor.l * 0.5, pose.y - actor.w * 0.5, dzFault, vw, vh);
          if (gPt && fPt) {
            ctx.save();
            ctx.globalAlpha = fAlpha;
            ctx.strokeStyle = pal.signal;
            ctx.lineWidth = 2;
            ctx.beginPath();
            ctx.moveTo(gPt.sx, gPt.sy);
            ctx.lineTo(fPt.sx, fPt.sy);
            ctx.stroke();
            ctx.fillStyle = pal.signal;
            ctx.font = '600 11px "JetBrains Mono", monospace';
            ctx.fillText('ΔZ +0.42m', fPt.sx + 8, (gPt.sy + fPt.sy) / 2 + 4);
            ctx.restore();
          }
        }

        if (isFocusedFault && actor.qcIssue === 'duplicate' && fixAnim.duplicate < 0.95) {
          const dAlpha = 1 - fixAnim.duplicate;
          ctx.save();
          ctx.globalAlpha = dAlpha * 0.9;
          drawWireframeCuboid(
            pose.x + 0.55 * dAlpha,
            pose.y - 0.65 * dAlpha,
            finalZ + 0.05,
            actor.l * 1.03,
            actor.w * 1.04,
            actor.h,
            finalYaw + 0.08 * dAlpha,
            pal.signal,
            `rgba(${pal.signalRgb.join(',')}, 0.14)`,
            1.6,
            true,
            vw,
            vh
          );
          ctx.restore();
        }

        if (isFocusedFault && actor.qcIssue === 'flip180' && fixAnim.flip180 < 0.92) {
          const rAlpha = 1 - fixAnim.flip180;
          ctx.save();
          ctx.globalAlpha = rAlpha;
          ctx.strokeStyle = pal.signal;
          ctx.lineWidth = 1.6;
          ctx.setLineDash([3, 3]);
          ctx.beginPath();
          let started = false;
          const arcR = 1.55;
          for (let i = 0; i <= 24; i++) {
            const a = pose.yaw + (i / 24) * Math.PI * rAlpha;
            const ap = project(pose.x + Math.cos(a) * arcR, pose.y + Math.sin(a) * arcR, 0.2, vw, vh);
            if (!ap) continue;
            if (!started) {
              ctx.moveTo(ap.sx, ap.sy);
              started = true;
            } else {
              ctx.lineTo(ap.sx, ap.sy);
            }
          }
          ctx.stroke();
          ctx.setLineDash([]);
          const arcLbl = project(pose.x + 1.8, pose.y, 0.25, vw, vh);
          if (arcLbl) {
            ctx.fillStyle = pal.signal;
            ctx.font = '600 10.5px "JetBrains Mono", monospace';
            ctx.fillText('Δθ 178° · POSE', arcLbl.sx + 4, arcLbl.sy + 3);
          }
          ctx.restore();
        }

        // Collision-free screen-space labels (also show crisp object IDs on Global Map!)
        const showLabel =
          st.activeChapter === 2 || st.activeChapter === 5
            ? false
            : st.activeChapter === 1
            ? actor.id === 'truck-04' || actor.id === 'car-01' || actor.id === 'van-09' || actor.id === 'car-07'
            : st.activeChapter === 4
            ? st.surgicalUndone
              ? actor.source === 'manual'
              : isFocusedFault || actor.source === 'manual'
            : isSelected ||
              actor.id === 'truck-04' ||
              actor.id === 'car-01' ||
              actor.id === 'ped-12' ||
              actor.source === 'manual';

        const topPt = project(pose.x, pose.y, finalZ + actor.h * 0.55, vw, vh);
        if (
          showLabel &&
          topPt &&
          topPt.sx > (st.activeChapter === 1 || st.activeChapter === 3 || st.activeChapter === 4 ? 360 : 80) &&
          topPt.sx < vw - 140 &&
          topPt.sy > 92 &&
          topPt.sy < vh - 90
        ) {
          const isFixedNow = isFocusedFault && fixAnim[actor.qcIssue!] > 0.8;
          const labelText = isFixedNow
            ? actor.qcIssue === 'kerb'
              ? `${actor.trackLabel} · ROLL 3.9° ✓`
              : `${actor.trackLabel} · OK ✓`
            : st.activeChapter === 1
            ? actor.trackLabel
            : actor.source === 'manual'
            ? `${actor.trackLabel} · MANUAL`
            : `${actor.trackLabel} · ${actor.conf.toFixed(2)}`;

          ctx.font = '600 10.5px "JetBrains Mono", monospace';
          const tw = ctx.measureText(labelText).width;
          pendingLabels.push({
            ax: topPt.sx,
            ay: topPt.sy,
            lx: topPt.sx + 10,
            ly: topPt.sy - 16,
            w: tw + 14,
            text: labelText,
            stroke: isFixedNow ? pal.sage : strokeCol,
            textColor: isFixedNow ? pal.sage : actor.source === 'manual' ? pal.sage : pal.chipText,
            highlight: isSelected || isFocusedFault || (st.surgicalUndone && actor.source === 'manual') || st.activeChapter === 1,
            alpha: cam.opacity * vis * (1 - boxUndo),
          });
        }

        ctx.restore();
      });

      // Vertical collision separation
      pendingLabels.sort((a, b) => a.ly - b.ly);
      for (let i = 1; i < pendingLabels.length; i++) {
        const cur = pendingLabels[i];
        for (let j = 0; j < i; j++) {
          const prev = pendingLabels[j];
          const overlapX = cur.lx < prev.lx + prev.w + 10 && cur.lx + cur.w + 10 > prev.lx;
          const overlapY = Math.abs(cur.ly - prev.ly) < 23;
          if (overlapX && overlapY) cur.ly = prev.ly + 23;
        }
      }

      ctx.font = '600 10.5px "JetBrains Mono", monospace';
      pendingLabels.forEach((lbl) => {
        ctx.save();
        ctx.globalAlpha = lbl.alpha;
        ctx.strokeStyle = lbl.stroke;
        ctx.lineWidth = 1.15;
        ctx.beginPath();
        ctx.moveTo(lbl.ax, lbl.ay);
        ctx.lineTo(lbl.lx, lbl.ly);
        ctx.lineTo(lbl.lx + 6, lbl.ly);
        ctx.stroke();

        ctx.fillStyle = pal.chipBg;
        ctx.strokeStyle = lbl.highlight ? lbl.stroke : pal.chipBorder;
        ctx.lineWidth = 1.15;
        ctx.beginPath();
        ctx.roundRect(lbl.lx + 6, lbl.ly - 11, lbl.w, 21, 5);
        ctx.fill();
        ctx.stroke();

        ctx.fillStyle = lbl.textColor;
        ctx.fillText(lbl.text, lbl.lx + 13, lbl.ly + 3.5);
        ctx.restore();
      });

      hitboxesRef.current = hitboxesPool;

      // 8. Chapter 04 BEV: Floating 2D Optical Viewfinder Plate + Orient Anything p_front bar!
      if (cam.bevAlpha > 0.35 && isDesktop) {
        const sel = actors.find((a) => a.id === st.selectedActorId) || actors[0];
        const pose = getActorPose(sel, frameFloat);
        const { best } = getBestCamerasForPoint(pose.x, pose.y);
        const selScreen = project(pose.x, pose.y, pose.z, vw, vh);

        const plateW = 242;
        const plateH = 160;
        const px = vw - plateW - 44;
        const py = vh - plateH - 26;

        ctx.save();
        ctx.globalAlpha = cam.opacity * Math.min(1, (cam.bevAlpha - 0.35) * 1.6);

        if (selScreen) {
          ctx.strokeStyle = pal.signal;
          ctx.lineWidth = 1;
          ctx.setLineDash([3, 3]);
          ctx.beginPath();
          ctx.moveTo(selScreen.sx, selScreen.sy);
          ctx.lineTo(px, py + plateH * 0.45);
          ctx.stroke();
          ctx.setLineDash([]);
          ctx.beginPath();
          ctx.arc(selScreen.sx, selScreen.sy, 4, 0, Math.PI * 2);
          ctx.fillStyle = pal.signal;
          ctx.fill();
        }

        ctx.fillStyle = pal.chipBg;
        ctx.strokeStyle = pal.signal;
        ctx.lineWidth = 1.2;
        ctx.beginPath();
        ctx.roundRect(px, py, plateW, plateH, 8);
        ctx.fill();
        ctx.stroke();

        ctx.fillStyle = pal.signal;
        ctx.font = '600 9.5px "JetBrains Mono", monospace';
        ctx.fillText(`★ BEST VIEW · ${best.id}`, px + 12, py + 19);
        ctx.fillStyle = pal.inkMuted;
        ctx.font = '500 9px "JetBrains Mono", monospace';
        ctx.fillText(`${Math.hypot(pose.x, pose.y).toFixed(1)}m`, px + plateW - 42, py + 19);

        const fx = px + 12;
        const fy = py + 28;
        const fw = plateW - 24;
        const fh = 84;
        ctx.strokeStyle = pal.ring;
        ctx.lineWidth = 1;
        ctx.strokeRect(fx, fy, fw, fh);

        ctx.beginPath();
        ctx.moveTo(fx, fy + fh * 0.54);
        ctx.lineTo(fx + fw, fy + fh * 0.54);
        ctx.stroke();

        const bw = sel.kind === 'truck' ? 98 : sel.kind === 'pedestrian' ? 28 : 68;
        const bh = sel.kind === 'truck' ? 50 : sel.kind === 'pedestrian' ? 52 : 34;
        const bx = fx + fw / 2 - bw / 2 - 4 + Math.sin(t * 0.9) * 3;
        const by = fy + fh * 0.56 - bh * 0.65;
        const depthDx = sel.kind === 'pedestrian' ? 8 : 16;
        const depthDy = sel.kind === 'pedestrian' ? -5 : -9;

        ctx.fillStyle = `rgba(${pal.signalRgb.join(',')}, 0.14)`;
        ctx.strokeStyle = pal.signal;
        ctx.lineWidth = 1.6;
        ctx.fillRect(bx, by, bw, bh);
        ctx.strokeRect(bx, by, bw, bh);

        ctx.setLineDash([3, 2]);
        ctx.strokeRect(bx + depthDx, by + depthDy, bw * 0.92, bh * 0.92);
        ctx.setLineDash([]);
        ctx.beginPath();
        ctx.moveTo(bx, by);
        ctx.lineTo(bx + depthDx, by + depthDy);
        ctx.moveTo(bx + bw, by);
        ctx.lineTo(bx + depthDx + bw * 0.92, by + depthDy);
        ctx.moveTo(bx + bw, by + bh);
        ctx.lineTo(bx + depthDx + bw * 0.92, by + depthDy + bh * 0.92);
        ctx.stroke();

        // Orient Anything (ICML 2025) azimuth vote readout
        ctx.fillStyle = pal.inkMuted;
        ctx.font = '500 8.5px "JetBrains Mono", monospace';
        ctx.fillText('ORIENT ANYTHING · p_front', px + 12, py + 128);
        ctx.fillStyle = pal.ink;
        ctx.font = '600 9px "JetBrains Mono", monospace';
        ctx.fillText(`${Math.round(sel.orientPFront * 100)}%`, px + plateW - 36, py + 128);

        ctx.fillStyle = pal.ring;
        ctx.fillRect(px + 12, py + 135, fw, 3);
        ctx.fillStyle = sel.orientPFront >= 0.6 ? pal.sage : pal.ochre;
        ctx.fillRect(px + 12, py + 135, fw * sel.orientPFront, 3);

        ctx.fillStyle = pal.inkMuted;
        ctx.font = '500 8.5px "JetBrains Mono", monospace';
        ctx.fillText(
          `3D→2D proj · ${sel.trackLabel}`,
          px + 12,
          py + plateH - 8
        );
        ctx.restore();
      }

      ctx.restore();
      rafId = requestAnimationFrame(render);
    };

    const onVisibility = () => {
      isTabHidden = document.hidden;
      if (!isTabHidden && rafId === 0) {
        lastNow = performance.now();
        rafId = requestAnimationFrame(render);
      }
    };
    document.addEventListener('visibilitychange', onVisibility);

    rafId = requestAnimationFrame(render);
    return () => {
      cancelAnimationFrame(rafId);
      window.removeEventListener('resize', resize);
      document.removeEventListener('visibilitychange', onVisibility);
    };
  }, [actors, globalExtraPts, staticPts, stateRef, onFrameTick]);

  // Global drag-to-orbit + direct click-to-select 3D actors
  useEffect(() => {
    const onPointerDown = (e: PointerEvent) => {
      const target = e.target as HTMLElement | null;
      if (target && target.closest('[data-interactive="true"]')) return;
      orbitRef.current.dragging = true;
      orbitRef.current.moved = false;
      orbitRef.current.lastX = e.clientX;
      orbitRef.current.lastY = e.clientY;
    };

    const onPointerMove = (e: PointerEvent) => {
      orbitRef.current.mouseX = e.clientX;
      orbitRef.current.mouseY = e.clientY;
      orbitRef.current.mouseInside = true;

      if (onCursorWorldUpdate) {
        const vw = window.innerWidth;
        const vh = window.innerHeight;
        const wx = (e.clientX / vw - 0.5) * 48;
        const wy = -(e.clientY / vh - 0.5) * 32;
        const dist = Math.hypot(wx, wy);
        const ch = stateRef.current.activeChapter;
        onCursorWorldUpdate({
          x: wx,
          y: wy,
          z: Math.max(0, 1.4 - dist * 0.03),
          dist,
          visible: ch === 0 || ch === 1 || ch === 3 || ch === 4,
        });
      }

      if (!orbitRef.current.dragging) return;
      const dx = e.clientX - orbitRef.current.lastX;
      const dy = e.clientY - orbitRef.current.lastY;
      if (Math.hypot(dx, dy) > 3) orbitRef.current.moved = true;
      orbitRef.current.lastX = e.clientX;
      orbitRef.current.lastY = e.clientY;

      orbitRef.current.targetYawOffset += dx * 0.0055;
      orbitRef.current.targetPitchOffset = Math.max(
        -0.55,
        Math.min(0.85, orbitRef.current.targetPitchOffset + dy * 0.0045)
      );
    };

    const onPointerUp = (e: PointerEvent) => {
      if (orbitRef.current.dragging && !orbitRef.current.moved) {
        const hit = hitboxesRef.current.find(
          (hb) => Math.hypot(hb.sx - e.clientX, hb.sy - e.clientY) <= hb.r
        );
        if (hit) onSelectActor(hit.id);
      }
      orbitRef.current.dragging = false;
    };

    const onPointerLeave = () => {
      orbitRef.current.mouseInside = false;
      orbitRef.current.dragging = false;
    };

    window.addEventListener('pointerdown', onPointerDown);
    window.addEventListener('pointermove', onPointerMove, { passive: true });
    window.addEventListener('pointerup', onPointerUp);
    document.addEventListener('pointerleave', onPointerLeave);
    return () => {
      window.removeEventListener('pointerdown', onPointerDown);
      window.removeEventListener('pointermove', onPointerMove);
      window.removeEventListener('pointerup', onPointerUp);
      document.removeEventListener('pointerleave', onPointerLeave);
    };
  }, [onSelectActor, onCursorWorldUpdate, stateRef]);

  return (
    <div className="fixed inset-0 z-0 overflow-hidden select-none">
      <canvas ref={canvasRef} className="block h-full w-full" />
      <div className="paper-grain pointer-events-none fixed inset-0 opacity-[0.045] mix-blend-multiply dark:mix-blend-overlay" />
    </div>
  );
};
