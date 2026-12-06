// Copyright (C) 2026 cvat-lidar-3d-autolabel contributors
//
// SPDX-License-Identifier: MIT

// Browser-side CheckID candidate & chain finder used ONLY when POST /api/tools/check-id returns 404
// (before the sidecar check_id tool is installed). Always tagged `local-preview`.

import {
    CheckIdChain, CheckIdPair, WorldBoxSample, WorldMapDataLike,
} from './types';

interface TrackObs {
    frame: number;
    x: number;
    y: number;
    z: number;
    yaw: number;
    l: number;
    w: number;
    h: number;
}

interface TrackSummary {
    clientID: number;
    label: string;
    group: string;
    obs: TrackObs[];
    frameSet: Set<number>;
    firstFrame: number;
    lastFrame: number;
    avgL: number;
    avgW: number;
    avgH: number;
}

const MAX_GAP_FRAMES = 15;
const MIN_SCORE = 0.35;

function yawOfQuat(q: { x: number; y: number; z: number; w: number }): number {
    const siny = 2 * (q.w * q.z + q.x * q.y);
    const cosy = 1 - 2 * (q.y * q.y + q.z * q.z);
    return Math.atan2(siny, cosy);
}

function wrapAngle(a: number): number {
    return Math.atan2(Math.sin(a), Math.cos(a));
}

function classGroup(label: string): string {
    const raw = label.trim().toLowerCase().split('.').pop() || label.trim().toLowerCase();
    if (['car', 'van', 'suv', 'sedan', 'vehicle', 'truck', 'pickup', 'bus', 'trailer', 'construction_vehicle'].includes(raw)) {
        return 'vehicle';
    }
    if (['bicycle', 'bike', 'cyclist', 'motorcycle', 'motorbike', 'motorcyclist', 'scooter', 'two-wheels'].includes(raw)) {
        return 'two-wheel';
    }
    if (['pedestrian', 'person', 'ped', 'adult', 'child', 'human'].includes(raw)) {
        return 'pedestrian';
    }
    return raw;
}

function pointNearBox2D(px: number, py: number, box: WorldBoxSample, pad = 0.15): boolean {
    const yaw = yawOfQuat(box.quaternion);
    const dx = px - box.position.x;
    const dy = py - box.position.y;
    const cy = Math.cos(-yaw);
    const sy = Math.sin(-yaw);
    const lx = dx * cy - dy * sy;
    const ly = dx * sy + dy * cy;
    return Math.abs(lx) <= box.scale.x / 2 + pad && Math.abs(ly) <= box.scale.y / 2 + pad;
}

function segmentIntersectsBox2D(
    ax: number,
    ay: number,
    bx: number,
    by: number,
    box: WorldBoxSample,
): boolean {
    const steps = 10;
    for (let s = 1; s < steps; s++) {
        const t = s / steps;
        if (pointNearBox2D(ax + (bx - ax) * t, ay + (by - ay) * t, box, 0.25)) {
            return true;
        }
    }
    return false;
}

function velocityOfTail(obs: TrackObs[]): { vx: number; vy: number } {
    if (obs.length < 2) return { vx: 0, vy: 0 };
    const tail = obs.slice(-Math.min(4, obs.length));
    const first = tail[0];
    const last = tail[tail.length - 1];
    const dt = last.frame - first.frame;
    if (dt <= 0) return { vx: 0, vy: 0 };
    return {
        vx: (last.x - first.x) / dt,
        vy: (last.y - first.y) / dt,
    };
}

function findOccluder(
    data: WorldMapDataLike,
    fromID: number,
    toID: number,
    startObs: TrackObs,
    endObs: TrackObs,
): number | null {
    const counts = new Map<number, number>();
    const gap = endObs.frame - startObs.frame;
    for (const mf of data.frames) {
        if (mf.frame <= startObs.frame || mf.frame >= endObs.frame) continue;
        const alpha = (mf.frame - startObs.frame) / Math.max(1, gap);
        const px = startObs.x + (endObs.x - startObs.x) * alpha;
        const py = startObs.y + (endObs.y - startObs.y) * alpha;
        for (const box of mf.boxes) {
            if (box.clientID === fromID || box.clientID === toID) continue;
            if (segmentIntersectsBox2D(mf.position.x, mf.position.y, px, py, box)) {
                counts.set(box.clientID, (counts.get(box.clientID) ?? 0) + 1);
            }
        }
    }
    let bestID: number | null = null;
    let bestHits = 0;
    counts.forEach((hits, id) => {
        if (hits > bestHits) {
            bestHits = hits;
            bestID = id;
        }
    });
    return bestID;
}

function buildChains(pairs: CheckIdPair[]): CheckIdChain[] {
    if (!pairs.length) return [];
    const byFrom = new Map<number, CheckIdPair[]>();
    const toSet = new Set<number>();
    pairs.forEach((p) => {
        const list = byFrom.get(p.from_id) || [];
        list.push(p);
        byFrom.set(p.from_id, list);
        toSet.add(p.to_id);
    });
    byFrom.forEach((list) => list.sort((a, b) => b.score - a.score));

    const chains: CheckIdChain[] = [];
    const visited = new Set<string>();

    const heads = Array.from(byFrom.keys())
        .filter((id) => !toSet.has(id))
        .sort((a, b) => a - b);

    for (const head of heads) {
        const trackIDs = [head];
        const pairIDs: string[] = [];
        const related = new Set<number>();
        let cur = head;
        let label = '';

        while (true) {
            const nextList = byFrom.get(cur);
            if (!nextList?.length) break;
            const nextPair = nextList.find((p) => !trackIDs.includes(p.to_id));
            if (!nextPair || visited.has(nextPair.id)) break;
            visited.add(nextPair.id);
            pairIDs.push(nextPair.id);
            trackIDs.push(nextPair.to_id);
            if (!label) label = nextPair.label;
            if (typeof nextPair.occluder_id === 'number') related.add(nextPair.occluder_id);
            cur = nextPair.to_id;
        }

        if (pairIDs.length >= 2) {
            chains.push({
                id: `chain:${trackIDs.join('->')}`,
                track_ids: trackIDs,
                pair_ids: pairIDs,
                related_ids: Array.from(related).sort((a, b) => a - b),
                label,
            });
        }
    }

    return chains;
}

export function computeLocalCheckId(data: WorldMapDataLike): {
    pairs: CheckIdPair[];
    chains: CheckIdChain[];
} {
    const trackMap = new Map<number, { label: string; obs: TrackObs[] }>();
    for (const mf of data.frames) {
        for (const box of mf.boxes) {
            let entry = trackMap.get(box.clientID);
            if (!entry) {
                entry = { label: box.label, obs: [] };
                trackMap.set(box.clientID, entry);
            }
            entry.obs.push({
                frame: mf.frame,
                x: box.position.x,
                y: box.position.y,
                z: box.position.z,
                yaw: yawOfQuat(box.quaternion),
                l: box.scale.x,
                w: box.scale.y,
                h: box.scale.z,
            });
        }
    }

    const tracks: TrackSummary[] = [];
    trackMap.forEach((entry, clientID) => {
        entry.obs.sort((a, b) => a.frame - b.frame);
        const n = entry.obs.length;
        if (!n) return;
        const avgL = entry.obs.reduce((s, o) => s + o.l, 0) / n;
        const avgW = entry.obs.reduce((s, o) => s + o.w, 0) / n;
        const avgH = entry.obs.reduce((s, o) => s + o.h, 0) / n;
        tracks.push({
            clientID,
            label: entry.label,
            group: classGroup(entry.label),
            obs: entry.obs,
            frameSet: new Set(entry.obs.map((o) => o.frame)),
            firstFrame: entry.obs[0].frame,
            lastFrame: entry.obs[n - 1].frame,
            avgL,
            avgW,
            avgH,
        });
    });

    const candidates: CheckIdPair[] = [];
    for (const a of tracks) {
        const endA = a.obs[a.obs.length - 1];
        const velA = velocityOfTail(a.obs);

        for (const b of tracks) {
            if (a.clientID === b.clientID) continue;
            if (a.group !== b.group) continue;
            const gap = b.firstFrame - a.lastFrame;
            if (gap <= 0 || gap > MAX_GAP_FRAMES) continue;

            let overlap = false;
            a.frameSet.forEach((f) => {
                if (b.frameSet.has(f)) overlap = true;
            });
            if (overlap) continue;

            const startB = b.obs[0];
            const predX = endA.x + velA.vx * gap;
            const predY = endA.y + velA.vy * gap;
            const deltaM = Math.hypot(predX - startB.x, predY - startB.y);
            const maxDelta = Math.max(4.5, 0.8 * gap + 1.5);
            if (deltaM > maxDelta) continue;

            const relSize = Math.max(
                Math.abs(a.avgL - b.avgL) / Math.max(0.2, Math.max(a.avgL, b.avgL)),
                Math.abs(a.avgW - b.avgW) / Math.max(0.2, Math.max(a.avgW, b.avgW)),
                Math.abs(a.avgH - b.avgH) / Math.max(0.2, Math.max(a.avgH, b.avgH)),
            );
            if (relSize > 0.45) continue;

            const dyaw = Math.abs(wrapAngle(endA.yaw - startB.yaw));
            const simDelta = Math.exp(-(deltaM * deltaM) / 8.0);
            const simGap = Math.exp(-gap / 18.0);
            const simSize = Math.exp(-relSize * 2.0);
            const simYaw = Math.max(0.25, Math.cos(Math.min(Math.PI / 2, dyaw)));
            const occluder = findOccluder(data, a.clientID, b.clientID, endA, startB);
            const occlBonus = occluder !== null ? 1.12 : 0.92;
            const rawScore = Math.min(0.99, simDelta * simGap * simSize * simYaw * occlBonus);
            if (rawScore < MIN_SCORE) continue;

            candidates.push({
                id: `${a.clientID}->${b.clientID}`,
                from_id: a.clientID,
                to_id: b.clientID,
                label: a.label,
                score: Math.round(rawScore * 1000) / 1000,
                from_frame: a.lastFrame,
                to_frame: b.firstFrame,
                delta_m: Math.round(deltaM * 100) / 100,
                gap_frames: gap,
                occluder_id: occluder,
                reason: occluder !== null ? `Hidden behind #${occluder}` : undefined,
            });
        }
    }

    candidates.sort((p1, p2) => p2.score - p1.score || p1.from_frame - p2.from_frame);

    // Keep highest-scoring outgoing edge per from_id and incoming edge per to_id for clean review queue.
    const usedFrom = new Set<number>();
    const usedTo = new Set<number>();
    const pairs: CheckIdPair[] = [];
    for (const p of candidates) {
        if (usedFrom.has(p.from_id) || usedTo.has(p.to_id)) continue;
        usedFrom.add(p.from_id);
        usedTo.add(p.to_id);
        pairs.push(p);
    }

    return {
        pairs,
        chains: buildChains(pairs),
    };
}
