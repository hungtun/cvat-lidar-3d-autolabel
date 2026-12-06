// Copyright (C) 2026 cvat-lidar-3d-autolabel contributors
//
// SPDX-License-Identifier: MIT

// Canvas 2D renderer for Multi-frame Top / Side / Front tiles, matching CVAT's default 3D orthographic
// views (cvat-canvas3d): black background, Top/Side/Front headers, semi-transparent cuboid fill + white
// edges, RGB orientation arrows, 4 red corner resize circles (#ff2d2d), 1 green rotation circle (#33b864)
// in every view, and exact Side/Front depth-frustum slicing (|ly| <= w/2 + 0.1, |lx| <= l/2 + 0.1).

import { Cuboid } from '../cuboid';
import { SizeSeverity } from '../limits';
import {
    computeTileLayout,
    controlPointRadiusPx,
    DEFAULT_VIEW_PAN,
    DEFAULT_VIEW_ZOOM,
    EditHandle,
    FRUSTUM_DEPTH_MARGIN_M,
    handlesEqual,
    OrthoView,
    projectBoxInView,
    SingleViewLayout,
    TileLayout,
    ViewBoxes,
    ViewPanState,
    ViewZoomState,
    worldDeltaToLocal,
} from './edit-math';

export interface Cvat3DViewAppearance {
    selectedOpacity?: number;
    controlPointsSize?: number;
    focusedObjectPadding?: number;
    pointSize?: number;
    pointBrightness?: number;
    pointColorMode?: 'original' | 'height' | 'distance' | 'intensity';
    showOrientationArrows?: boolean;
}

export interface RenderTileOptions {
    canvas: HTMLCanvasElement;
    points: Float32Array | null;
    box: Cuboid;
    viewBoxes?: ViewBoxes;
    zoom?: ViewZoomState;
    pan?: ViewPanState;
    boxColor: string;
    occluded?: boolean;
    locked?: boolean;
    severity: SizeSeverity;
    showHandles?: boolean;
    emphasisHandles?: boolean;
    activeHandle?: EditHandle | null;
    dragPointer?: [number, number] | null;
    appearance?: Cvat3DViewAppearance;
}

export interface RenderTileStats {
    insideCount: number;
    croppedCount: number;
    layout: TileLayout;
}

function hexToRgba(color: string, alpha: number): string {
    const clean = (color || '').trim();
    const m6 = /^#([0-9a-f]{6})$/i.exec(clean);
    if (m6) {
        const n = parseInt(m6[1], 16);
        return `rgba(${(n >> 16) & 255}, ${(n >> 8) & 255}, ${n & 255}, ${alpha})`;
    }
    const m3 = /^#([0-9a-f]{3})$/i.exec(clean);
    if (m3) {
        const r = parseInt(m3[1][0] + m3[1][0], 16);
        const g = parseInt(m3[1][1] + m3[1][1], 16);
        const b = parseInt(m3[1][2] + m3[1][2], 16);
        return `rgba(${r}, ${g}, ${b}, ${alpha})`;
    }
    const rgb = /^rgba?\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)/i.exec(clean);
    if (rgb) {
        return `rgba(${rgb[1]}, ${rgb[2]}, ${rgb[3]}, ${alpha})`;
    }
    return `rgba(56, 189, 248, ${alpha})`;
}

// Compact turbo colormap matching cvat-canvas3d/src/typescript/utils.ts
function turboRgbCss(tRaw: number, brightness: number): string {
    const t = Math.max(0, Math.min(1, tRaw));
    const r = Math.max(0, Math.min(1, 0.13572138 + t * (4.6153926 + t * (-42.66032258 + t * (132.13108234 + t * (-152.94239396 + t * 59.28637943))))));
    const g = Math.max(0, Math.min(1, 0.09140261 + t * (2.19418839 + t * (4.84296658 + t * (-14.18503333 + t * (4.27729857 + t * 2.82956604))))));
    const b = Math.max(0, Math.min(1, 0.1066733 + t * (12.64194608 + t * (-60.58204836 + t * (110.36276771 + t * (-89.90310912 + t * 27.34824973))))));
    const br = Math.max(0.2, Math.min(1.5, brightness));
    return `rgb(${Math.round(Math.min(255, r * 255 * br))}, ${Math.round(Math.min(255, g * 255 * br))}, ${Math.round(Math.min(255, b * 255 * br))})`;
}

function drawSubviewChrome(
    ctx: CanvasRenderingContext2D,
    vl: SingleViewLayout,
    zoomVal: number,
    panUV: [number, number],
): void {
    const { outerRect, headerRect, viewRect, label } = vl;

    // Pure black background matching CVAT's orthographic WebGL scenes.
    ctx.fillStyle = '#000000';
    ctx.fillRect(viewRect.x, viewRect.y, viewRect.w, viewRect.h);

    if (headerRect.h > 0) {
        ctx.fillStyle = '#181c24';
        ctx.fillRect(headerRect.x, headerRect.y, headerRect.w, headerRect.h);
        ctx.strokeStyle = 'rgba(255, 255, 255, 0.09)';
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(headerRect.x, headerRect.y + headerRect.h - 0.5);
        ctx.lineTo(headerRect.x + headerRect.w, headerRect.y + headerRect.h - 0.5);
        ctx.stroke();

        const fontSize = headerRect.h >= 14 ? 10 : 9;
        ctx.fillStyle = 'rgba(238, 240, 245, 0.88)';
        ctx.font = `600 ${fontSize}px -apple-system, BlinkMacSystemFont, sans-serif`;
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText(label, headerRect.x + headerRect.w / 2, headerRect.y + headerRect.h / 2 + 0.5);

        if (Math.abs(zoomVal - 1) > 0.04 || Math.hypot(panUV[0], panUV[1]) > 0.05) {
            ctx.fillStyle = 'rgba(56, 232, 255, 0.86)';
            ctx.font = `500 ${Math.max(8, fontSize - 1)}px -apple-system, BlinkMacSystemFont, sans-serif`;
            ctx.textAlign = 'right';
            ctx.fillText(`${zoomVal.toFixed(1)}×`, headerRect.x + headerRect.w - 4, headerRect.y + headerRect.h / 2 + 0.5);
        }
        ctx.textAlign = 'left';
    } else {
        ctx.fillStyle = 'rgba(238, 240, 245, 0.65)';
        ctx.font = '600 9px -apple-system, BlinkMacSystemFont, sans-serif';
        ctx.textAlign = 'left';
        ctx.textBaseline = 'top';
        ctx.fillText(label, viewRect.x + 4, viewRect.y + 2);
    }

    ctx.strokeStyle = 'rgba(255, 255, 255, 0.14)';
    ctx.lineWidth = 1;
    ctx.strokeRect(outerRect.x + 0.5, outerRect.y + 0.5, Math.max(0, outerRect.w - 1), Math.max(0, outerRect.h - 1));
}

function drawControlCircle(
    ctx: CanvasRenderingContext2D,
    x: number,
    y: number,
    fill: string,
    radius: number,
    active: boolean,
    emphasis: boolean,
): void {
    const r = active ? radius + 1.6 : (emphasis ? radius : Math.max(2.4, radius * 0.84));
    ctx.save();
    ctx.globalAlpha = active ? 1 : (emphasis ? 0.96 : 0.78);
    ctx.beginPath();
    ctx.arc(x, y, r, 0, Math.PI * 2);
    ctx.fillStyle = fill;
    ctx.fill();
    ctx.lineWidth = active ? 1.6 : 1;
    ctx.strokeStyle = active ? '#ffffff' : 'rgba(0, 0, 0, 0.85)';
    ctx.stroke();
    ctx.restore();
}

function drawArrow(
    ctx: CanvasRenderingContext2D,
    x0: number,
    y0: number,
    dx: number,
    dy: number,
    color: string,
): void {
    const len = Math.hypot(dx, dy);
    if (len < 4) return;
    const ux = dx / len;
    const uy = dy / len;
    const x1 = x0 + dx;
    const y1 = y0 + dy;
    const head = Math.min(6, Math.max(3.5, len * 0.34));

    ctx.save();
    ctx.strokeStyle = color;
    ctx.fillStyle = color;
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    ctx.moveTo(x0, y0);
    ctx.lineTo(x1, y1);
    ctx.stroke();

    ctx.beginPath();
    ctx.moveTo(x1, y1);
    ctx.lineTo(x1 - ux * head - uy * (head * 0.58), y1 - uy * head + ux * (head * 0.58));
    ctx.lineTo(x1 - ux * head + uy * (head * 0.58), y1 - uy * head - ux * (head * 0.58));
    ctx.closePath();
    ctx.fill();
    ctx.restore();
}

function drawHighlightedEdge(
    ctx: CanvasRenderingContext2D,
    x1: number,
    y1: number,
    x2: number,
    y2: number,
): void {
    ctx.save();
    ctx.strokeStyle = '#fadb14';
    ctx.lineWidth = 2.6;
    ctx.beginPath();
    ctx.moveTo(x1, y1);
    ctx.lineTo(x2, y2);
    ctx.stroke();
    ctx.restore();
}

export function renderThreeViewTile(options: RenderTileOptions): RenderTileStats {
    const {
        canvas,
        points,
        box,
        viewBoxes,
        zoom = DEFAULT_VIEW_ZOOM,
        pan = DEFAULT_VIEW_PAN,
        boxColor,
        occluded = false,
        locked = false,
        severity,
        showHandles = true,
        emphasisHandles = false,
        activeHandle = null,
        dragPointer = null,
        appearance,
    } = options;

    const width = Math.max(1, canvas.clientWidth);
    const height = Math.max(1, canvas.clientHeight);
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const targetW = Math.round(width * dpr);
    const targetH = Math.round(height * dpr);
    if (canvas.width !== targetW || canvas.height !== targetH) {
        canvas.width = targetW;
        canvas.height = targetH;
    }

    const vBoxes: ViewBoxes = viewBoxes ?? { top: box, side: box, front: box };
    const focusedPadding = appearance?.focusedObjectPadding ?? 50;
    const layout = computeTileLayout(width, height, vBoxes, {
        zoom,
        pan,
        focusedObjectPadding: focusedPadding,
    });

    const ctx = canvas.getContext('2d');
    if (!ctx) return { insideCount: 0, croppedCount: 0, layout };

    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, width, height);

    drawSubviewChrome(ctx, layout.top, zoom.top, pan.top);
    drawSubviewChrome(ctx, layout.side, zoom.side, pan.side);
    drawSubviewChrome(ctx, layout.front, zoom.front, pan.front);

    const boxHl = Math.max(0.1, box.l / 2);
    const boxHw = Math.max(0.1, box.w / 2);
    const boxHh = Math.max(0.1, box.h / 2);

    // Offset from each subview's camera box center to `box` center in `box` local frame.
    // Note: all 3 vBoxes always share (roll, pitch, yaw) with `box`.
    const shiftByView: Record<OrthoView, [number, number, number]> = {
        top: worldDeltaToLocal(box, box.x - vBoxes.top.x, box.y - vBoxes.top.y, box.z - vBoxes.top.z),
        side: worldDeltaToLocal(box, box.x - vBoxes.side.x, box.y - vBoxes.side.y, box.z - vBoxes.side.z),
        front: worldDeltaToLocal(box, box.x - vBoxes.front.x, box.y - vBoxes.front.y, box.z - vBoxes.front.z),
    };

    let insideCount = 0;
    let croppedCount = 0;

    if (points && points.length >= 3) {
        const flat = Math.abs(box.roll) < 1e-6 && Math.abs(box.pitch) < 1e-6;
        const cr = flat ? 1 : Math.cos(box.roll);
        const sr = flat ? 0 : Math.sin(box.roll);
        const cp = flat ? 1 : Math.cos(box.pitch);
        const sp = flat ? 0 : Math.sin(box.pitch);
        const cy = Math.cos(box.yaw);
        const sy = Math.sin(box.yaw);

        const vtTop = layout.top;
        const vtSide = layout.side;
        const vtFront = layout.front;

        const maxShift = Math.max(
            Math.hypot(shiftByView.top[0], shiftByView.top[1], shiftByView.top[2]),
            Math.hypot(shiftByView.side[0], shiftByView.side[1], shiftByView.side[2]),
            Math.hypot(shiftByView.front[0], shiftByView.front[1], shiftByView.front[2]),
        );
        const maxHorizontalSpan = Math.max(vtTop.spanU, vtTop.spanV, vtSide.spanU, vtFront.spanU) + maxShift + 0.5;
        const topDepthLimit = Math.max(2.4, boxHh * 2.2);
        const maxVerticalSpan = Math.max(topDepthLimit, vtSide.spanV, vtFront.spanV) + maxShift + 0.5;
        const boundR = Math.hypot(maxHorizontalSpan, maxVerticalSpan);

        const sideDepthHalf = boxHw + FRUSTUM_DEPTH_MARGIN_M;
        const frontDepthHalf = boxHl + FRUSTUM_DEPTH_MARGIN_M;

        const ptSize = Math.max(1.3, Math.min(3.5, 0.7 + (appearance?.pointSize ?? 3) * 0.48));
        const halfPt = ptSize / 2;
        const brightness = (appearance?.pointBrightness ?? 100) / 100;
        const colorMode = appearance?.pointColorMode ?? 'original';

        const topOutsidePx: number[] = [];
        const topBelowPx: number[] = [];
        const topInsidePx: number[] = [];

        const sideOutsidePx: number[] = [];
        const sideBelowPx: number[] = [];
        const sideInsidePx: number[] = [];

        const frontOutsidePx: number[] = [];
        const frontBelowPx: number[] = [];
        const frontInsidePx: number[] = [];

        const coloredPts: { view: OrthoView; px: number; py: number; val: number }[] = [];
        const useScalarColor = colorMode === 'height' || colorMode === 'distance';

        for (let i = 0; i < points.length; i += 3) {
            const px = points[i];
            const py = points[i + 1];
            const pz = points[i + 2];

            const bdx = px - box.x;
            if (bdx > boundR || bdx < -boundR) continue;
            const bdy = py - box.y;
            if (bdy > boundR || bdy < -boundR) continue;
            const bdz = pz - box.z;
            if (bdz > boundR || bdz < -boundR) continue;

            let blx: number;
            let bly: number;
            let blz: number;
            if (flat) {
                blx = cy * bdx + sy * bdy;
                bly = -sy * bdx + cy * bdy;
                blz = bdz;
            } else {
                const y1 = cr * bdy + sr * bdz;
                const z1 = -sr * bdy + cr * bdz;
                const x2 = cp * bdx - sp * z1;
                blz = sp * bdx + cp * z1;
                blx = cy * x2 + sy * y1;
                bly = -sy * x2 + cy * y1;
            }

            const inside = Math.abs(blx) <= boxHl && Math.abs(bly) <= boxHw && Math.abs(blz) <= boxHh;
            if (inside) insideCount += 1;
            const below = !inside && blz < -boxHh - 0.04;
            const scalarVal = colorMode === 'height' ?
                (blz + boxHh) / Math.max(0.4, box.h) :
                Math.hypot(px, py) / 55;

            let used = false;

            // TOP view: u = +lx, v = +ly (note vtTop.cx/cy already includes pan.top)
            if (Math.abs(blz) <= topDepthLimit) {
                const lxT = blx + shiftByView.top[0];
                const lyT = bly + shiftByView.top[1];
                const sx = vtTop.cx + lxT * vtTop.scale;
                const sy = vtTop.cy - lyT * vtTop.scale;
                if (
                    sx >= vtTop.viewRect.x - 2 && sx <= vtTop.viewRect.x + vtTop.viewRect.w + 2 &&
                    sy >= vtTop.viewRect.y - 2 && sy <= vtTop.viewRect.y + vtTop.viewRect.h + 2
                ) {
                    used = true;
                    if (useScalarColor && !inside) {
                        coloredPts.push({ view: 'top', px: sx, py: sy, val: scalarVal });
                    } else if (inside) {
                        topInsidePx.push(sx, sy);
                    } else if (below) {
                        topBelowPx.push(sx, sy);
                    } else {
                        topOutsidePx.push(sx, sy);
                    }
                }
            }

            // SIDE view: exact CVAT frustum depth clip |bly| <= w/2 + 0.1, u = -lx, v = +lz
            if (Math.abs(bly) <= sideDepthHalf) {
                const lxS = blx + shiftByView.side[0];
                const lzS = blz + shiftByView.side[2];
                const sx = vtSide.cx - lxS * vtSide.scale;
                const sy = vtSide.cy - lzS * vtSide.scale;
                if (
                    sx >= vtSide.viewRect.x - 2 && sx <= vtSide.viewRect.x + vtSide.viewRect.w + 2 &&
                    sy >= vtSide.viewRect.y - 2 && sy <= vtSide.viewRect.y + vtSide.viewRect.h + 2
                ) {
                    used = true;
                    if (useScalarColor && !inside) {
                        coloredPts.push({ view: 'side', px: sx, py: sy, val: scalarVal });
                    } else if (inside) {
                        sideInsidePx.push(sx, sy);
                    } else if (below) {
                        sideBelowPx.push(sx, sy);
                    } else {
                        sideOutsidePx.push(sx, sy);
                    }
                }
            }

            // FRONT view: exact CVAT frustum depth clip |blx| <= l/2 + 0.1, u = +ly, v = +lz
            if (Math.abs(blx) <= frontDepthHalf) {
                const lyF = bly + shiftByView.front[1];
                const lzF = blz + shiftByView.front[2];
                const sx = vtFront.cx + lyF * vtFront.scale;
                const sy = vtFront.cy - lzF * vtFront.scale;
                if (
                    sx >= vtFront.viewRect.x - 2 && sx <= vtFront.viewRect.x + vtFront.viewRect.w + 2 &&
                    sy >= vtFront.viewRect.y - 2 && sy <= vtFront.viewRect.y + vtFront.viewRect.h + 2
                ) {
                    used = true;
                    if (useScalarColor && !inside) {
                        coloredPts.push({ view: 'front', px: sx, py: sy, val: scalarVal });
                    } else if (inside) {
                        frontInsidePx.push(sx, sy);
                    } else if (below) {
                        frontBelowPx.push(sx, sy);
                    } else {
                        frontOutsidePx.push(sx, sy);
                    }
                }
            }

            if (used) croppedCount += 1;
        }

        const outLum = Math.round(Math.max(90, Math.min(255, 224 * brightness)));
        const belowColor = `rgba(148, 163, 184, ${Math.max(0.32, Math.min(0.75, 0.52 * brightness))})`;
        const outsideColor = `rgba(${outLum}, ${Math.min(255, outLum + 8)}, 255, 0.78)`;
        const insideColor = '#67f3ff';

        const paintPairs = (pairs: number[], color: string, s: number): void => {
            if (!pairs.length) return;
            const hp = s / 2;
            ctx.fillStyle = color;
            for (let k = 0; k < pairs.length; k += 2) {
                ctx.fillRect(pairs[k] - hp, pairs[k + 1] - hp, s, s);
            }
        };

        const renderSubviewPoints = (
            vl: SingleViewLayout,
            belowPairs: number[],
            outsidePairs: number[],
            insidePairs: number[],
        ): void => {
            ctx.save();
            ctx.beginPath();
            ctx.rect(vl.viewRect.x, vl.viewRect.y, vl.viewRect.w, vl.viewRect.h);
            ctx.clip();

            paintPairs(belowPairs, belowColor, Math.max(1.2, ptSize * 0.85));
            if (useScalarColor) {
                for (let idx = 0; idx < coloredPts.length; idx++) {
                    const cpItem = coloredPts[idx];
                    if (cpItem.view !== vl.view) continue;
                    ctx.fillStyle = turboRgbCss(cpItem.val, brightness);
                    ctx.fillRect(cpItem.px - halfPt, cpItem.py - halfPt, ptSize, ptSize);
                }
            } else {
                paintPairs(outsidePairs, outsideColor, ptSize);
            }
            paintPairs(insidePairs, insideColor, ptSize + 0.35);

            ctx.restore();
        };

        renderSubviewPoints(vtTop, topBelowPx, topOutsidePx, topInsidePx);
        renderSubviewPoints(vtSide, sideBelowPx, sideOutsidePx, sideInsidePx);
        renderSubviewPoints(vtFront, frontBelowPx, frontOutsidePx, frontInsidePx);
    }

    const fillAlpha = Math.max(0.14, Math.min(0.42, (appearance?.selectedOpacity ?? 30) / 100));
    const fillCss = hexToRgba(boxColor, fillAlpha);
    const cpRadius = controlPointRadiusPx(appearance?.controlPointsSize ?? 5, height);
    const showArrows = appearance?.showOrientationArrows ?? true;

    const drawSubviewCuboid = (view: OrthoView): void => {
        const vl = layout[view];
        const proj = projectBoxInView(box, vBoxes[view], vl);
        const x0 = proj.cx - proj.halfU;
        const y0 = proj.cy - proj.halfV;
        const wPx = proj.halfU * 2;
        const hPx = proj.halfV * 2;

        ctx.save();
        ctx.beginPath();
        ctx.rect(vl.viewRect.x, vl.viewRect.y, vl.viewRect.w, vl.viewRect.h);
        ctx.clip();

        // Subtle ground reference line in Side & Front views.
        if (view === 'side' || view === 'front') {
            ctx.strokeStyle = 'rgba(255, 255, 255, 0.13)';
            ctx.lineWidth = 1;
            ctx.beginPath();
            ctx.moveTo(vl.viewRect.x + 2, y0 + hPx);
            ctx.lineTo(vl.viewRect.x + vl.viewRect.w - 2, y0 + hPx);
            ctx.stroke();
        }

        // Semi-transparent colored cuboid fill matching CVAT CuboidModel.
        ctx.fillStyle = fillCss;
        ctx.fillRect(x0, y0, wPx, hPx);

        // Size-violation outer halo if flagged by Phase 2 timeline limits.
        if (severity === 'error' || severity === 'warning') {
            ctx.save();
            ctx.strokeStyle = severity === 'error' ? 'rgba(255, 77, 79, 0.85)' : 'rgba(250, 140, 22, 0.85)';
            ctx.lineWidth = 3.2;
            ctx.strokeRect(x0, y0, wPx, hPx);
            ctx.restore();
        }

        // Crisp white cuboid edges matching createCuboidEdges() in cvat-canvas3d (dashed if occluded).
        ctx.save();
        ctx.strokeStyle = '#ffffff';
        ctx.lineWidth = 1.65;
        if (occluded) ctx.setLineDash([4, 3]);
        ctx.strokeRect(x0, y0, wPx, hPx);
        ctx.restore();

        // CVAT RGB Orientation Arrows (+X Red, +Y Green, +Z Blue) from CuboidModel.createArrows().
        const arrowLen = Math.min(18, Math.max(7, Math.min(wPx, hPx) * 0.32));
        if (showArrows) {
            if (view === 'top') {
                drawArrow(ctx, x0 + wPx, proj.cy, arrowLen, 0, '#ff3b30');
                drawArrow(ctx, proj.cx, y0, 0, -arrowLen * 0.72, '#34c759');
            } else if (view === 'side') {
                drawArrow(ctx, x0, proj.cy, -arrowLen, 0, '#ff3b30');
                drawArrow(ctx, proj.cx, y0, 0, -arrowLen * 0.72, '#3b82f6');
            } else {
                drawArrow(ctx, x0 + wPx, proj.cy, arrowLen, 0, '#34c759');
                drawArrow(ctx, proj.cx, y0, 0, -arrowLen * 0.72, '#3b82f6');
            }
        } else if (view === 'top') {
            drawArrow(ctx, x0 + wPx, proj.cy, Math.min(10, arrowLen * 0.7), 0, boxColor || '#ffffff');
        } else if (view === 'side') {
            drawArrow(ctx, x0, proj.cy, -Math.min(10, arrowLen * 0.7), 0, boxColor || '#ffffff');
        }

        if (showHandles && !locked) {
            if (activeHandle?.view === view) {
                if (activeHandle.kind === 'edge-v') {
                    const ey = activeHandle.sv > 0 ? y0 : y0 + hPx;
                    drawHighlightedEdge(ctx, x0, ey, x0 + wPx, ey);
                } else if (activeHandle.kind === 'edge-u') {
                    const ex = activeHandle.su > 0 ? x0 + wPx : x0;
                    drawHighlightedEdge(ctx, ex, y0, ex, y0 + hPx);
                }
            }

            const rotActive = handlesEqual(activeHandle, { view, kind: 'rotate' });
            ctx.save();
            ctx.strokeStyle = rotActive ? '#4ade80' : 'rgba(51, 184, 100, 0.72)';
            ctx.lineWidth = 1.2;
            ctx.beginPath();
            ctx.moveTo(proj.cx, y0);
            ctx.lineTo(proj.rotX, proj.rotY);
            ctx.stroke();

            if (rotActive && dragPointer) {
                ctx.setLineDash([3, 3]);
                ctx.strokeStyle = 'rgba(74, 222, 128, 0.9)';
                ctx.beginPath();
                ctx.moveTo(proj.cx, proj.cy);
                ctx.lineTo(dragPointer[0], dragPointer[1]);
                ctx.stroke();
            }
            ctx.restore();

            // 4 Red Corner Resize Helpers (#ff2d2d) in ALL 3 views, matching createResizeHelper() in cuboid.ts.
            const signs: (-1 | 1)[] = [-1, 1];
            for (const su of signs) {
                for (const sv of signs) {
                    const cx = proj.cx + su * proj.halfU;
                    const cy = proj.cy - sv * proj.halfV;
                    const isCornerActive = handlesEqual(activeHandle, { view, kind: 'corner', su, sv });
                    drawControlCircle(ctx, cx, cy, '#ff2d2d', cpRadius, isCornerActive, emphasisHandles);
                }
            }

            // 1 Green Rotation Helper (#33b864) in ALL 3 views, matching createRotationHelper() in cuboid.ts.
            drawControlCircle(ctx, proj.rotX, proj.rotY, '#33b864', cpRadius + 0.4, rotActive, emphasisHandles);
        }

        ctx.restore();
    };

    drawSubviewCuboid('top');
    drawSubviewCuboid('side');
    drawSubviewCuboid('front');

    return { insideCount, croppedCount, layout };
}
