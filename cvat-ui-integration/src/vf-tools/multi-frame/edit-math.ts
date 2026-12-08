// Copyright (C) 2026 cvat-lidar-3d-autolabel contributors
//
// SPDX-License-Identifier: MIT

// Pure 3D orthographic view layout, pointer hit-testing, zoom/pan, and cuboid drag math for
// Multi-frame tiles, aligned 1:1 with CVAT's default cvat-canvas3d Top / Side / Front views:
//   - Top view:   +u (right) = +X_local (l), +v (up) = +Y_local (w), rotateZ (yaw)
//   - Side view:  +u (right) = -X_local (l), +v (up) = +Z_local (h), rotateY (pitch), |ly| <= w/2 + 0.1
//   - Front view: +u (right) = +Y_local (w), +v (up) = +Z_local (h), rotateX (roll),  |lx| <= l/2 + 0.1

import { Cuboid } from '../cuboid';

export type OrthoView = 'top' | 'side' | 'front';

export const ORTHO_VIEWS: readonly OrthoView[] = ['top', 'side', 'front'];

export const MIN_CUBOID_DIM = 0.2;
export const FRUSTUM_DEPTH_MARGIN_M = 0.1; // Matches MARGIN = 0.1 in cvat-canvas3d updateCameraFrustumPlane
export const MIN_VIEW_ZOOM = 0.15;
export const MAX_VIEW_ZOOM = 14.0;

export interface ViewportRect {
    x: number;
    y: number;
    w: number;
    h: number;
}

export type ViewZoomState = Record<OrthoView, number>;
export type ViewPanState = Record<OrthoView, [number, number]>;
export type ViewBoxes = Record<OrthoView, Cuboid>;

export const DEFAULT_VIEW_ZOOM: ViewZoomState = { top: 1, side: 1, front: 1 };
export const DEFAULT_VIEW_PAN: ViewPanState = {
    top: [0, 0],
    side: [0, 0],
    front: [0, 0],
};

export interface SingleViewLayout {
    view: OrthoView;
    label: string;
    outerRect: ViewportRect;
    headerRect: ViewportRect;
    viewRect: ViewportRect;
    cx: number;
    cy: number;
    scale: number;
    spanU: number;
    spanV: number;
}

export interface TileLayout {
    width: number;
    height: number;
    top: SingleViewLayout;
    side: SingleViewLayout;
    front: SingleViewLayout;
}

export interface ProjectedBoxInView {
    cx: number;
    cy: number;
    halfU: number;
    halfV: number;
    rotX: number;
    rotY: number;
}

export type EditHandle =
    | { view: OrthoView; kind: 'rotate' }
    | { view: OrthoView; kind: 'corner'; su: -1 | 1; sv: -1 | 1 }
    | { view: OrthoView; kind: 'edge-u'; su: -1 | 1 }
    | { view: OrthoView; kind: 'edge-v'; sv: -1 | 1 }
    | { view: OrthoView; kind: 'move' };

const EDGE_TOL_PX = 3.5;
const MIN_BOX_SIDE_FOR_EDGE_RESIZE_PX = 26;

export function wrapAngle(rad: number): number {
    return Math.atan2(Math.sin(rad), Math.cos(rad));
}

// CVAT adaptive wheel zoom formula from cvat-canvas3d: (6 / 5) ** (-deltaY / 100).
export function adaptiveWheelZoom(currentZoom: number, deltaY: number): number {
    const clampedDelta = Math.max(-240, Math.min(240, deltaY));
    const factor = (6 / 5) ** (-clampedDelta / 100);
    return Math.max(MIN_VIEW_ZOOM, Math.min(MAX_VIEW_ZOOM, currentZoom * factor));
}

export function controlPointRadiusPx(controlPointsSize = 5, tileHeight = 180): number {
    const base = Math.max(2.6, Math.min(6.0, controlPointsSize * 0.78));
    return tileHeight < 150 ? Math.max(2.5, base * 0.85) : base;
}

// Local (dlx, dly, dlz) -> world (dx, dy, dz) via three.js 'XYZ' Euler: R = Rx(roll) Ry(pitch) Rz(yaw).
export function localToWorldDelta(box: Cuboid, dlx: number, dly: number, dlz: number): [number, number, number] {
    const cy = Math.cos(box.yaw);
    const sy = Math.sin(box.yaw);
    const x1 = cy * dlx - sy * dly;
    const y1 = sy * dlx + cy * dly;
    if (Math.abs(box.roll) < 1e-6 && Math.abs(box.pitch) < 1e-6) {
        return [x1, y1, dlz];
    }
    const cp = Math.cos(box.pitch);
    const sp = Math.sin(box.pitch);
    const cr = Math.cos(box.roll);
    const sr = Math.sin(box.roll);
    const x2 = cp * x1 + sp * dlz;
    const z2 = -sp * x1 + cp * dlz;
    return [
        x2,
        cr * y1 - sr * z2,
        sr * y1 + cr * z2,
    ];
}

// World (dx, dy, dz) -> local (lx, ly, lz) via R^T = Rz(-yaw) Ry(-pitch) Rx(-roll).
export function worldDeltaToLocal(box: Cuboid, dx: number, dy: number, dz: number): [number, number, number] {
    const cy = Math.cos(box.yaw);
    const sy = Math.sin(box.yaw);
    if (Math.abs(box.roll) < 1e-6 && Math.abs(box.pitch) < 1e-6) {
        return [cy * dx + sy * dy, -sy * dx + cy * dy, dz];
    }
    const cr = Math.cos(box.roll);
    const sr = Math.sin(box.roll);
    const cp = Math.cos(box.pitch);
    const sp = Math.sin(box.pitch);
    const y1 = cr * dy + sr * dz;
    const z1 = -sr * dy + cr * dz;
    const x2 = cp * dx - sp * z1;
    const lz = sp * dx + cp * z1;
    return [
        cy * x2 + sy * y1,
        -sy * x2 + cy * y1,
        lz,
    ];
}

type Mat3 = [
    [number, number, number],
    [number, number, number],
    [number, number, number],
];

function eulerXYZToMat3(roll: number, pitch: number, yaw: number): Mat3 {
    const cr = Math.cos(roll);
    const sr = Math.sin(roll);
    const cp = Math.cos(pitch);
    const sp = Math.sin(pitch);
    const cy = Math.cos(yaw);
    const sy = Math.sin(yaw);
    return [
        [cp * cy, -cp * sy, sp],
        [sr * sp * cy + cr * sy, -sr * sp * sy + cr * cy, -sr * cp],
        [-cr * sp * cy + sr * sy, cr * sp * sy + sr * cy, cr * cp],
    ];
}

function mulMat3(a: Mat3, b: Mat3): Mat3 {
    const out: Mat3 = [
        [0, 0, 0],
        [0, 0, 0],
        [0, 0, 0],
    ];
    for (let r = 0; r < 3; r++) {
        for (let c = 0; c < 3; c++) {
            out[r][c] = a[r][0] * b[0][c] + a[r][1] * b[1][c] + a[r][2] * b[2][c];
        }
    }
    return out;
}

function mat3ToEulerXYZ(m: Mat3): { roll: number; pitch: number; yaw: number } {
    const r02 = Math.max(-1, Math.min(1, m[0][2]));
    const pitch = Math.asin(r02);
    if (Math.abs(r02) < 0.9999999) {
        return {
            roll: Math.atan2(-m[1][2], m[2][2]),
            pitch,
            yaw: Math.atan2(-m[0][1], m[0][0]),
        };
    }
    return {
        roll: Math.atan2(m[2][1], m[1][1]),
        pitch,
        yaw: 0,
    };
}

// Post-multiply cuboid local rotation matching THREE.Object3D.rotateZ / rotateY / rotateX in cvat-canvas3d:
//   Top   -> rotateZ(deltaAngleRad)  (yaw)
//   Side  -> rotateY(deltaAngleRad)  (pitch)
//   Front -> rotateX(deltaAngleRad)  (roll)
export function rotateBoxLocalAxis(
    startBox: Cuboid,
    view: OrthoView,
    deltaAngleRad: number,
    snapShift: boolean,
): Cuboid {
    let angle = deltaAngleRad;
    if (snapShift) {
        const step = Math.PI / 36; // 5 degrees
        angle = Math.round(angle / step) * step;
    }
    if (Math.abs(angle) < 1e-7) return startBox;

    if (view === 'top' && Math.abs(startBox.roll) < 1e-6 && Math.abs(startBox.pitch) < 1e-6) {
        let yaw = wrapAngle(startBox.yaw + angle);
        if (snapShift) {
            const step = Math.PI / 36;
            yaw = wrapAngle(Math.round(yaw / step) * step);
        }
        return { ...startBox, yaw };
    }

    const c = Math.cos(angle);
    const s = Math.sin(angle);
    let rAxis: Mat3;
    if (view === 'top') {
        rAxis = [
            [c, -s, 0],
            [s, c, 0],
            [0, 0, 1],
        ];
    } else if (view === 'side') {
        rAxis = [
            [c, 0, s],
            [0, 1, 0],
            [-s, 0, c],
        ];
    } else {
        rAxis = [
            [1, 0, 0],
            [0, c, -s],
            [0, s, c],
        ];
    }

    const rStart = eulerXYZToMat3(startBox.roll, startBox.pitch, startBox.yaw);
    const euler = mat3ToEulerXYZ(mulMat3(rStart, rAxis));
    return {
        ...startBox,
        roll: euler.roll,
        pitch: euler.pitch,
        yaw: euler.yaw,
    };
}

export interface RotationDeltaStep {
    view: OrthoView;
    deltaRad: number;
}

const MIN_ROTATION_DELTA_RAD = (0.05 * Math.PI) / 180;

function transposeMat3(m: Mat3): Mat3 {
    return [
        [m[0][0], m[1][0], m[2][0]],
        [m[0][1], m[1][1], m[2][1]],
        [m[0][2], m[1][2], m[2][2]],
    ];
}

export function extractLocalRotationDelta(startBox: Cuboid, endBox: Cuboid, view: OrthoView): number {
    const rStart = eulerXYZToMat3(startBox.roll, startBox.pitch, startBox.yaw);
    const rEnd = eulerXYZToMat3(endBox.roll, endBox.pitch, endBox.yaw);
    const rDelta = mulMat3(transposeMat3(rStart), rEnd);
    if (view === 'top') return wrapAngle(Math.atan2(rDelta[1][0], rDelta[0][0]));
    if (view === 'side') return wrapAngle(Math.atan2(rDelta[0][2], rDelta[0][0]));
    return wrapAngle(Math.atan2(rDelta[2][1], rDelta[1][1]));
}

export function mergeRotationDeltaStep(
    steps: readonly RotationDeltaStep[],
    next: RotationDeltaStep,
): RotationDeltaStep[] {
    const delta = wrapAngle(next.deltaRad);
    if (Math.abs(delta) < MIN_ROTATION_DELTA_RAD) return steps.slice();
    const out = steps.slice();
    if (out.length > 0 && out[out.length - 1].view === next.view) {
        const combined = wrapAngle(out[out.length - 1].deltaRad + delta);
        if (Math.abs(combined) < MIN_ROTATION_DELTA_RAD) {
            out.pop();
        } else {
            out[out.length - 1] = { view: next.view, deltaRad: combined };
        }
        return out;
    }
    out.push({ view: next.view, deltaRad: delta });
    return out;
}

export function applyRotationDeltaSteps(box: Cuboid, steps: readonly RotationDeltaStep[]): Cuboid {
    let cur = box;
    for (const step of steps) {
        cur = rotateBoxLocalAxis(cur, step.view, step.deltaRad, false);
    }
    return cur;
}

export function formatRotationDeltaSteps(steps: readonly RotationDeltaStep[]): string {
    const sums: Record<OrthoView, number> = { top: 0, side: 0, front: 0 };
    for (const s of steps) {
        sums[s.view] = wrapAngle(sums[s.view] + s.deltaRad);
    }
    const labels: [OrthoView, string][] = [
        ['top', 'yaw'],
        ['side', 'pitch'],
        ['front', 'roll'],
    ];
    const parts: string[] = [];
    for (const [view, name] of labels) {
        const deg = (sums[view] * 180) / Math.PI;
        if (Math.abs(deg) >= 0.05) {
            parts.push(`${deg >= 0 ? '+' : ''}${deg.toFixed(1)}° ${name}`);
        }
    }
    return parts.join(', ');
}

export function cuboidBodyAnglesDeg(box: Cuboid): { yaw: number; pitch: number; roll: number } {
    const m = eulerXYZToMat3(box.roll, box.pitch, box.yaw);
    return {
        yaw: (Math.atan2(m[1][0], m[0][0]) * 180) / Math.PI,
        pitch: (Math.asin(Math.max(-1, Math.min(1, -m[2][0]))) * 180) / Math.PI,
        roll: (Math.atan2(m[2][1], m[2][2]) * 180) / Math.PI,
    };
}

function viewWorldDims(view: OrthoView, box: Cuboid): [number, number] {
    if (view === 'top') return [Math.max(0.25, box.l), Math.max(0.25, box.w)];
    if (view === 'side') return [Math.max(0.25, box.l), Math.max(0.25, box.h)];
    return [Math.max(0.25, box.w), Math.max(0.25, box.h)];
}

function buildSingleViewLayout(
    view: OrthoView,
    label: string,
    outerRect: ViewportRect,
    camBox: Cuboid,
    zoomMul: number,
    panUV: [number, number],
    focusedObjectPadding: number,
): SingleViewLayout {
    const headerH = outerRect.h >= 120 ? 15 : (outerRect.h >= 48 ? 12 : 0);
    const headerRect: ViewportRect = {
        x: outerRect.x,
        y: outerRect.y,
        w: outerRect.w,
        h: headerH,
    };
    const viewRect: ViewportRect = {
        x: outerRect.x,
        y: outerRect.y + headerH,
        w: Math.max(1, outerRect.w),
        h: Math.max(1, outerRect.h - headerH),
    };

    const [objW, objH] = viewWorldDims(view, camBox);

    // Matches cvat-canvas3d updateSideViewsZoom: margin capped at min(W, H) / 4 so the 0.75 * objH
    // green rotation helper always fits comfortably inside the default 1.0x view.
    const minCanvasPx = Math.min(viewRect.w, viewRect.h);
    const marginPx = Math.max(6, Math.min(focusedObjectPadding, minCanvasPx * 0.25));
    const usableW = Math.max(4, viewRect.w - 2 * marginPx);
    const usableH = Math.max(4, viewRect.h - 2 * marginPx);

    const baseScale = Math.min(usableW / objW, usableH / objH);
    const safeZoom = Math.max(MIN_VIEW_ZOOM, Math.min(MAX_VIEW_ZOOM, zoomMul || 1));
    const scale = Math.max(0.5, baseScale * safeZoom);

    const spanU = (viewRect.w / (2 * scale)) + Math.abs(panUV[0]) + 0.35;
    const spanV = (viewRect.h / (2 * scale)) + Math.abs(panUV[1]) + 0.35;

    return {
        view,
        label,
        outerRect,
        headerRect,
        viewRect,
        cx: viewRect.x + viewRect.w / 2 + panUV[0] * scale,
        cy: viewRect.y + viewRect.h / 2 - panUV[1] * scale,
        scale,
        spanU,
        spanV,
    };
}

function isCuboid(v: ViewBoxes | Cuboid): v is Cuboid {
    return typeof (v as Cuboid).x === 'number';
}

export function computeTileLayout(
    width: number,
    height: number,
    viewBoxes: ViewBoxes | Cuboid,
    opts?: {
        zoom?: ViewZoomState;
        pan?: ViewPanState;
        focusedObjectPadding?: number;
    },
): TileLayout {
    const cams: ViewBoxes = isCuboid(viewBoxes) ?
        { top: viewBoxes, side: viewBoxes, front: viewBoxes } :
        viewBoxes;
    const zoom = opts?.zoom ?? DEFAULT_VIEW_ZOOM;
    const pan = opts?.pan ?? DEFAULT_VIEW_PAN;
    const pad = opts?.focusedObjectPadding ?? 50;

    const gap = 2;
    let topOuter: ViewportRect;
    let sideOuter: ViewportRect;
    let frontOuter: ViewportRect;

    if (width >= height * 1.75) {
        // Wide strip (e.g. expanded single-frame dock): 3 side-by-side columns [Top | Side | Front]
        // exactly matching CVAT's default bottom orthographic strip.
        const colW = Math.max(1, Math.floor((width - gap * 2) / 3));
        const col3W = Math.max(1, width - (colW + gap) * 2);
        topOuter = { x: 0, y: 0, w: colW, h: height };
        sideOuter = { x: colW + gap, y: 0, w: colW, h: height };
        frontOuter = { x: (colW + gap) * 2, y: 0, w: col3W, h: height };
    } else if (height >= width * 1.12) {
        // Tall tile (Row mode & Grid 10 on standard displays): 3 stacked horizontal views [Top / Side / Front]
        // so horizontal +X vehicle length fills the full width cleanly in both Top and Side.
        const rowH = Math.max(1, Math.floor((height - gap * 2) / 3));
        const row3H = Math.max(1, height - (rowH + gap) * 2);
        topOuter = { x: 0, y: 0, w: width, h: rowH };
        sideOuter = { x: 0, y: rowH + gap, w: width, h: rowH };
        frontOuter = { x: 0, y: (rowH + gap) * 2, w: width, h: row3H };
    } else {
        // Compact landscape tile (Grid 30): full-width Top on top half + [Side (56%) | Front (44%)] on bottom half.
        const topH = Math.max(1, Math.floor((height - gap) * 0.5));
        const botY = topH + gap;
        const botH = Math.max(1, height - botY);
        const sideW = Math.max(1, Math.floor((width - gap) * 0.56));
        const frontX = sideW + gap;
        const frontW = Math.max(1, width - frontX);

        topOuter = { x: 0, y: 0, w: width, h: topH };
        sideOuter = { x: 0, y: botY, w: sideW, h: botH };
        frontOuter = { x: frontX, y: botY, w: frontW, h: botH };
    }

    return {
        width,
        height,
        top: buildSingleViewLayout('top', 'Top', topOuter, cams.top, zoom.top, pan.top, pad),
        side: buildSingleViewLayout('side', 'Side', sideOuter, cams.side, zoom.side, pan.side, pad),
        front: buildSingleViewLayout('front', 'Front', frontOuter, cams.front, zoom.front, pan.front, pad),
    };
}

export function projectBoxInView(
    box: Cuboid,
    camBox: Cuboid,
    vl: SingleViewLayout,
): ProjectedBoxInView {
    const [relLx, relLy, relLz] = box === camBox ?
        [0, 0, 0] :
        worldDeltaToLocal(camBox, box.x - camBox.x, box.y - camBox.y, box.z - camBox.z);

    let u = 0;
    let v = 0;
    let spanU = box.l;
    let spanV = box.w;
    if (vl.view === 'top') {
        u = relLx;
        v = relLy;
        spanU = box.l;
        spanV = box.w;
    } else if (vl.view === 'side') {
        u = -relLx;
        v = relLz;
        spanU = box.l;
        spanV = box.h;
    } else {
        u = relLy;
        v = relLz;
        spanU = box.w;
        spanV = box.h;
    }

    const cx = vl.cx + u * vl.scale;
    const cy = vl.cy - v * vl.scale;
    const halfU = Math.max(0.1, spanU / 2) * vl.scale;
    const halfV = Math.max(0.1, spanV / 2) * vl.scale;

    // Matches cvat-canvas3d ROTATION_HELPER_OFFSET = 0.75 -> 1.5 * halfV above center (0.5 * halfV above top edge),
    // with a 9px minimum stem so tiny zoomed-out boxes never overlap the green circle with red corner dots.
    const stemPx = Math.max(9, 0.5 * halfV);
    const rawRotY = cy - halfV - stemPx;
    const topEdgeInside = cy - halfV >= vl.viewRect.y + 3;
    const rotY = topEdgeInside ? Math.max(vl.viewRect.y + 6, rawRotY) : rawRotY;

    return {
        cx,
        cy,
        halfU,
        halfV,
        rotX: cx,
        rotY,
    };
}

function inRect(px: number, py: number, r: ViewportRect): boolean {
    return px >= r.x && px <= r.x + r.w && py >= r.y && py <= r.y + r.h;
}

export function viewAtPoint(px: number, py: number, layout: TileLayout): OrthoView | null {
    for (const v of ORTHO_VIEWS) {
        if (inRect(px, py, layout[v].outerRect)) return v;
    }
    return null;
}

export function hitTestTile(
    px: number,
    py: number,
    layout: TileLayout,
    box: Cuboid,
    viewBoxes?: ViewBoxes,
    opts?: { pinned?: boolean; controlPointRadiusPx?: number },
): EditHandle | null {
    const cams: ViewBoxes = viewBoxes ?? { top: box, side: box, front: box };
    const cpHitTol = Math.max(7.5, (opts?.controlPointRadiusPx ?? 4) + 4.5);
    const rotHitTol = cpHitTol + 1;

    for (const view of ORTHO_VIEWS) {
        const vl = layout[view];
        if (!inRect(px, py, vl.viewRect)) continue;

        const proj = projectBoxInView(box, cams[view], vl);
        const dx = px - proj.cx;
        const dy = py - proj.cy;

        // 1. Priority #1 (matching cvat-canvas3d initiateAction): 4 Red corner resize circles.
        const corners: { su: -1 | 1; sv: -1 | 1 }[] = [
            { su: -1, sv: 1 },
            { su: 1, sv: 1 },
            { su: -1, sv: -1 },
            { su: 1, sv: -1 },
        ];
        for (const c of corners) {
            const cornerX = proj.cx + c.su * proj.halfU;
            const cornerY = proj.cy - c.sv * proj.halfV;
            if (Math.hypot(px - cornerX, py - cornerY) <= cpHitTol) {
                return { view, kind: 'corner', su: c.su, sv: c.sv };
            }
        }

        // 2. Priority #2: Green rotation circle above top edge in Top (yaw), Side (pitch), Front (roll).
        if (Math.hypot(px - proj.rotX, py - proj.rotY) <= rotHitTol) {
            return { view, kind: 'rotate' };
        }

        // 3. Optional 1D edge drag ONLY when the box is spacious enough on screen (>= 26px) so interior
        //    click-and-drag translation is never crowded on small Grid 30 boxes.
        const minSidePx = Math.min(proj.halfU * 2, proj.halfV * 2);
        if (minSidePx >= MIN_BOX_SIDE_FOR_EDGE_RESIZE_PX) {
            if (Math.abs(dy) <= proj.halfV - 3) {
                if (Math.abs(dx - proj.halfU) <= EDGE_TOL_PX) return { view, kind: 'edge-u', su: 1 };
                if (Math.abs(dx + proj.halfU) <= EDGE_TOL_PX) return { view, kind: 'edge-u', su: -1 };
            }
            if (Math.abs(dx) <= proj.halfU - 3) {
                if (Math.abs(dy + proj.halfV) <= EDGE_TOL_PX) return { view, kind: 'edge-v', sv: 1 };
                if (Math.abs(dy - proj.halfV) <= EDGE_TOL_PX) return { view, kind: 'edge-v', sv: -1 };
            }
        }

        // 4. Priority #3: Interior cuboid body -> 2D translate in that view's plane (unless pinned).
        if (!opts?.pinned && Math.abs(dx) <= proj.halfU && Math.abs(dy) <= proj.halfV) {
            return { view, kind: 'move' };
        }

        return null;
    }

    return null;
}

export function handlesEqual(a: EditHandle | null, b: EditHandle | null): boolean {
    if (!a || !b) return a === b;
    if (a.view !== b.view || a.kind !== b.kind) return false;
    if (a.kind === 'corner' && b.kind === 'corner') return a.su === b.su && a.sv === b.sv;
    if (a.kind === 'edge-u' && b.kind === 'edge-u') return a.su === b.su;
    if (a.kind === 'edge-v' && b.kind === 'edge-v') return a.sv === b.sv;
    return true;
}

export function cursorForHandle(handle: EditHandle | null, dragging = false): string {
    if (!handle) return 'default';
    if (handle.kind === 'rotate') return dragging ? 'grabbing' : 'grab';
    if (handle.kind === 'move') return 'move';
    if (handle.kind === 'corner') return handle.su * handle.sv > 0 ? 'nesw-resize' : 'nwse-resize';
    if (handle.kind === 'edge-u') return 'ew-resize';
    return 'ns-resize';
}

// Per-view camera assignment during active drags, mirroring cvat-canvas3d detachCamera(view):
//   - Rotate: all 3 cameras follow draftBox live so point clouds rotate smoothly in Top/Side/Front.
//   - Translate / Resize: active view stays fixed at startBox (no cursor feedback oscillation, opposite
//     corner stays pinned on screen) while the OTHER 2 views track draftBox live.
export function buildDragViewBoxes(startBox: Cuboid, draftBox: Cuboid, handle: EditHandle): ViewBoxes {
    if (handle.kind === 'rotate') {
        return { top: draftBox, side: draftBox, front: draftBox };
    }
    return {
        top: handle.view === 'top' ? startBox : draftBox,
        side: handle.view === 'side' ? startBox : draftBox,
        front: handle.view === 'front' ? startBox : draftBox,
    };
}

function mapViewDeltaToLocal(view: OrthoView, du: number, dv: number): [number, number, number] {
    if (view === 'top') return [du, dv, 0];
    if (view === 'side') return [-du, 0, dv];
    return [0, du, dv];
}

export function applyHandleDrag(
    startBox: Cuboid,
    layout: TileLayout,
    handle: EditHandle,
    startPx: number,
    startPy: number,
    curPx: number,
    curPy: number,
    opts?: {
        shiftKey?: boolean;
        ctrlKey?: boolean;
        accumRotationRad?: number;
    },
): Cuboid {
    const vl = layout[handle.view];
    const s = vl.scale;

    if (handle.kind === 'rotate') {
        let deltaAngle = opts?.accumRotationRad;
        if (deltaAngle === undefined) {
            const a0 = Math.atan2(-(startPy - vl.cy), startPx - vl.cx);
            const a1 = Math.atan2(-(curPy - vl.cy), curPx - vl.cx);
            deltaAngle = wrapAngle(a1 - a0);
        }
        return rotateBoxLocalAxis(startBox, handle.view, deltaAngle, Boolean(opts?.shiftKey));
    }

    let du = (curPx - startPx) / s;
    let dv = -(curPy - startPy) / s;

    // Optional Ctrl/Cmd modifier locks corner resize or move to dominant screen axis.
    if (opts?.ctrlKey) {
        if (Math.abs(du) >= Math.abs(dv)) dv = 0;
        else du = 0;
    }

    if (handle.kind === 'move') {
        const [dlx, dly, dlz] = mapViewDeltaToLocal(handle.view, du, dv);
        const [wx, wy, wz] = localToWorldDelta(startBox, dlx, dly, dlz);
        return {
            ...startBox,
            x: startBox.x + wx,
            y: startBox.y + wy,
            z: startBox.z + wz,
        };
    }

    const [startSpanU, startSpanV] = viewWorldDims(handle.view, startBox);
    let newSpanU = startSpanU;
    let newSpanV = startSpanV;
    let centerU = 0;
    let centerV = 0;

    if (handle.kind === 'corner') {
        newSpanU = Math.max(MIN_CUBOID_DIM, startSpanU + handle.su * du);
        newSpanV = Math.max(MIN_CUBOID_DIM, startSpanV + handle.sv * dv);
        centerU = handle.su * (newSpanU - startSpanU) * 0.5;
        centerV = handle.sv * (newSpanV - startSpanV) * 0.5;
    } else if (handle.kind === 'edge-u') {
        newSpanU = Math.max(MIN_CUBOID_DIM, startSpanU + handle.su * du);
        centerU = handle.su * (newSpanU - startSpanU) * 0.5;
    } else {
        newSpanV = Math.max(MIN_CUBOID_DIM, startSpanV + handle.sv * dv);
        centerV = handle.sv * (newSpanV - startSpanV) * 0.5;
    }

    const [dlx, dly, dlz] = mapViewDeltaToLocal(handle.view, centerU, centerV);
    const [wx, wy, wz] = localToWorldDelta(startBox, dlx, dly, dlz);

    let newL = startBox.l;
    let newW = startBox.w;
    let newH = startBox.h;
    if (handle.view === 'top') {
        newL = newSpanU;
        newW = newSpanV;
    } else if (handle.view === 'side') {
        newL = newSpanU;
        newH = newSpanV;
    } else {
        newW = newSpanU;
        newH = newSpanV;
    }

    return {
        ...startBox,
        l: newL,
        w: newW,
        h: newH,
        x: startBox.x + wx,
        y: startBox.y + wy,
        z: startBox.z + wz,
    };
}

export function formatDragHud(startBox: Cuboid, draftBox: Cuboid, handle: EditHandle): string {
    if (handle.kind === 'rotate') {
        const m = eulerXYZToMat3(draftBox.roll, draftBox.pitch, draftBox.yaw);
        if (handle.view === 'top') {
            const yawRad = Math.atan2(m[1][0], m[0][0]);
            const deg = (yawRad * 180) / Math.PI;
            return `yaw ${deg >= 0 ? '+' : ''}${deg.toFixed(1)}°`;
        }
        if (handle.view === 'side') {
            const bodyPitchRad = Math.asin(Math.max(-1, Math.min(1, -m[2][0])));
            const deg = (bodyPitchRad * 180) / Math.PI;
            return `pitch ${deg >= 0 ? '+' : ''}${deg.toFixed(1)}°`;
        }
        const bodyRollRad = Math.atan2(m[2][1], m[2][2]);
        const deg = (bodyRollRad * 180) / Math.PI;
        return `roll ${deg >= 0 ? '+' : ''}${deg.toFixed(1)}°`;
    }
    if (handle.kind === 'move') {
        const dx = draftBox.x - startBox.x;
        const dy = draftBox.y - startBox.y;
        const dz = draftBox.z - startBox.z;
        if (handle.view === 'top') {
            return `Δxy (${dx >= 0 ? '+' : ''}${dx.toFixed(2)}, ${dy >= 0 ? '+' : ''}${dy.toFixed(2)})m`;
        }
        return `Δz ${dz >= 0 ? '+' : ''}${dz.toFixed(2)}m`;
    }
    return `${draftBox.l.toFixed(2)}×${draftBox.w.toFixed(2)}×${draftBox.h.toFixed(2)}m`;
}
