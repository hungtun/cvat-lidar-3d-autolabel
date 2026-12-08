import React, { useEffect, useRef } from 'react';
import { CANVAS_PALETTES, ThemeMode } from '../lib/utils';

export interface MultiFrameTileSpec {
  frame: number;
  dx: number;
  dy: number;
  dz: number;
  dyaw: number; // deg error
  scaleL: number;
  pinned?: boolean;
  sizeWarn?: boolean;
  pts: number;
}

interface MultiFrameTileCanvasProps {
  spec: MultiFrameTileSpec;
  theme: ThemeMode;
  view: 'top' | 'side' | 'front';
  snapped: boolean;
  yawOffsetDeg: number;
  sizeSynced: boolean;
}

function prng(seed: number) {
  let a = seed;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Pure Canvas 2D orthographic mini-view (Top / Side / Front) matching
 * cvat-ui-integration/src/vf-tools/multi-frame/render2d.ts (zero extra WebGL contexts!).
 */
export const MultiFrameTileCanvas: React.FC<MultiFrameTileCanvasProps> = ({
  spec,
  theme,
  view,
  snapped,
  yawOffsetDeg,
  sizeSynced,
}) => {
  const ref = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const canvas = ref.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = canvas.clientWidth || 120;
    const h = canvas.clientHeight || 66;
    canvas.width = Math.floor(w * dpr);
    canvas.height = Math.floor(h * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    const pal = CANVAS_PALETTES[theme];
    const rand = prng(spec.frame * 7919 + (view === 'top' ? 1 : view === 'side' ? 2 : 3));

    ctx.clearRect(0, 0, w, h);

    // Subtle ortho crosshair axes
    ctx.strokeStyle = pal.grid;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(w / 2, 0);
    ctx.lineTo(w / 2, h);
    ctx.moveTo(0, h / 2);
    ctx.lineTo(w, h / 2);
    ctx.stroke();

    // True vehicle point cloud silhouette (centered in canonical coordinates)
    const boxW = view === 'front' ? w * 0.34 : w * 0.60;
    const boxH = view === 'top' ? h * 0.44 : h * 0.50;
    const cx = w / 2;
    const cy = view === 'top' ? h / 2 : h * 0.54;

    // Ground plane line in Side & Front views
    if (view !== 'top') {
      const groundY = cy + boxH / 2;
      ctx.strokeStyle = `rgba(${pal.sageRgb.join(',')}, 0.55)`;
      ctx.setLineDash([2, 2]);
      ctx.beginPath();
      ctx.moveTo(4, groundY);
      ctx.lineTo(w - 4, groundY);
      ctx.stroke();
      ctx.setLineDash([]);
    }

    // Draw L-shape / roof LiDAR return points
    const nPts = Math.min(44, Math.max(14, Math.round(spec.pts / 3)));
    for (let i = 0; i < nPts; i++) {
      let px = cx + (rand() - 0.5) * boxW;
      let py = cy + (rand() - 0.5) * boxH;
      const edge = rand();
      if (view === 'top') {
        if (edge < 0.48) py = cy - boxH / 2 + (rand() - 0.5) * 3;
        else if (edge < 0.85) px = cx - boxW / 2 + (rand() - 0.5) * 3;
      } else {
        if (edge < 0.45) py = cy - boxH / 2 + (rand() - 0.5) * 3;
        else if (edge < 0.8) px = cx - boxW / 2 + (rand() - 0.5) * 3;
      }
      ctx.fillStyle = `rgba(${pal.laneDot.join(',')}, 0.78)`;
      ctx.fillRect(px, py, 1.8, 1.8);
    }

    // Cuboid state: pinned frames stay locked; snapped runs Kalman+RTS alignment + Fit ground
    const lock = spec.pinned;
    const errFactor = snapped || lock ? 0 : 1;
    const ox = view === 'front' ? spec.dy * errFactor : spec.dx * errFactor;
    const oy = view === 'top' ? spec.dy * errFactor : -spec.dz * errFactor;
    const rotRad =
      view === 'top'
        ? (((spec.dyaw * errFactor) + (lock ? 0 : yawOffsetDeg)) * Math.PI) / 180
        : 0;
    const drawW =
      view === 'front'
        ? boxW
        : boxW * (sizeSynced || snapped || lock ? 1 : spec.scaleL);
    const drawH = boxH;

    const stroke = lock
      ? pal.sage
      : !snapped && !sizeSynced && spec.sizeWarn
      ? pal.signal
      : snapped
      ? pal.sage
      : pal.cobalt;

    ctx.save();
    ctx.translate(cx + ox, cy + oy);
    ctx.rotate(rotRad);
    ctx.strokeStyle = stroke;
    ctx.lineWidth = lock || snapped ? 1.5 : 1.35;
    ctx.fillStyle =
      stroke === pal.signal
        ? `rgba(${pal.signalRgb.join(',')}, 0.14)`
        : stroke === pal.sage
        ? `rgba(${pal.sageRgb.join(',')}, 0.12)`
        : `rgba(${pal.cobaltRgb.join(',')}, 0.11)`;
    ctx.fillRect(-drawW / 2, -drawH / 2, drawW, drawH);
    ctx.strokeRect(-drawW / 2, -drawH / 2, drawW, drawH);

    // Heading arrow in Top / Side view
    if (view !== 'front') {
      ctx.beginPath();
      ctx.moveTo(0, 0);
      ctx.lineTo(drawW / 2 + 5, 0);
      ctx.stroke();
    }
    ctx.restore();
  }, [spec, theme, view, snapped, yawOffsetDeg, sizeSynced]);

  return <canvas ref={ref} className="block h-[54px] w-full" />;
};
