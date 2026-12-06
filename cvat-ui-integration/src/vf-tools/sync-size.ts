// Copyright (C) 2026 cvat-lidar-3d-autolabel contributors
//
// SPDX-License-Identifier: MIT

// Browser-side "Apply reference frame to all other frames" tools:
//   1. `sync-size` ("Sync size to all"): copies (l, w, h) of the reference frame to all OTHER frames,
//      anchoring the sensor-facing walls and bottom face.
//   2. `sync-size-heading` ("Apply size + heading to all"): copies (l, w, h) AND fixes 180°-inverted
//      headings on other frames to match the reference frame's global forward direction.
//   3. `apply-box-all` ("Apply full 3D box to all (parked)"): transforms the reference frame's exact 3D
//      cuboid (position, roll, pitch, yaw, l, w, h) through Global LiDAR pose into every OTHER frame.
//
// In all modes, the reference frame itself is NEVER overwritten (proposal = null, marked as reference),
// and any other previously manually-edited frames are unchecked by default so manual edits stay safe.

import * as THREE from 'three';
import { Job, ObjectState, ObjectType } from 'cvat-core-wrapper';
import { getCVATStore } from 'cvat-store';
import { ToolProposal } from './api';
import {
    Cuboid, fromPoints, toPoints, withHeightKeepBottom,
} from './cuboid';
import { getLastManualEditedFrame, getManualEditedFrames } from './edited-frames';
import { localToWorldDelta, rotateBoxLocalAxis, worldDeltaToLocal } from './multi-frame/edit-math';
import { loadFrameCloud } from './pcd';
import { PreviewData, PreviewRow } from './preview-dialog';
import { isVisibleCuboid } from './run';

export type ApplyToAllMode = 'size' | 'size-heading' | 'full-global';

const SAME_SIZE_M = 0.001;
const SAME_POS_M = 0.002;
const SAME_ANG_RAD = (0.2 * Math.PI) / 180;

// The sensor (LiDAR origin) in the box's own 3D local frame: [along +X, across +Y].
function sensorInBox(box: Cuboid): [number, number] {
    const [lx, ly] = worldDeltaToLocal(box, -box.x, -box.y, -box.z);
    return [lx, ly];
}

// The box resized to (l, w, h): the face along each axis that is nearer the sensor stays in place,
// and the bottom face stays on the ground.
export function resizeKeepingSeenFaces(box: Cuboid, l: number, w: number, h: number): { box: Cuboid; kept: string } {
    const [su, sv] = sensorInBox(box);
    const du = ((box.l - l) / 2) * (su >= 0 ? 1 : -1);
    const dv = ((box.w - w) / 2) * (sv >= 0 ? 1 : -1);
    const [wx, wy, wz] = localToWorldDelta(box, du, dv, 0);
    const moved: Cuboid = {
        ...box,
        x: box.x + wx,
        y: box.y + wy,
        z: box.z + wz,
        l,
        w,
    };
    const kept = `${su >= 0 ? 'front' : 'back'}, ${sv >= 0 ? 'left' : 'right'} side, bottom kept`;
    return { box: withHeightKeepBottom(moved, h), kept };
}

export function transformCuboidBetweenFrames(
    srcBox: Cuboid,
    srcPose: THREE.Matrix4,
    dstPose: THREE.Matrix4,
): Cuboid {
    const srcToDst = dstPose.clone().invert().multiply(srcPose);
    const pos = new THREE.Vector3(srcBox.x, srcBox.y, srcBox.z).applyMatrix4(srcToDst);

    const rSrcToDst = new THREE.Matrix4().extractRotation(srcToDst);
    const rBox = new THREE.Matrix4().makeRotationFromEuler(
        new THREE.Euler(srcBox.roll, srcBox.pitch, srcBox.yaw, 'XYZ'),
    );
    const rFinal = rSrcToDst.multiply(rBox);
    const euler = new THREE.Euler().setFromRotationMatrix(rFinal, 'XYZ');

    return {
        x: pos.x,
        y: pos.y,
        z: pos.z,
        roll: euler.x,
        pitch: euler.y,
        yaw: euler.z,
        l: srcBox.l,
        w: srcBox.w,
        h: srcBox.h,
    };
}

function isHeadingInvertedInGlobal(
    refBox: Cuboid,
    refPose: THREE.Matrix4,
    dstBox: Cuboid,
    dstPose: THREE.Matrix4,
): boolean {
    const [rx, ry, rz] = localToWorldDelta(refBox, 1, 0, 0);
    const [dx, dy, dz] = localToWorldDelta(dstBox, 1, 0, 0);

    const rRef = new THREE.Matrix4().extractRotation(refPose);
    const rDst = new THREE.Matrix4().extractRotation(dstPose);
    const fwdRefGlobal = new THREE.Vector3(rx, ry, rz).applyMatrix4(rRef).normalize();
    const fwdDstGlobal = new THREE.Vector3(dx, dy, dz).applyMatrix4(rDst).normalize();

    return fwdRefGlobal.x * fwdDstGlobal.x + fwdRefGlobal.y * fwdDstGlobal.y < -0.25;
}

function boxesNearlyEqual(a: Cuboid, b: Cuboid): boolean {
    if (Math.hypot(a.x - b.x, a.y - b.y, a.z - b.z) > SAME_POS_M) return false;
    if (Math.abs(a.l - b.l) > SAME_SIZE_M || Math.abs(a.w - b.w) > SAME_SIZE_M || Math.abs(a.h - b.h) > SAME_SIZE_M) {
        return false;
    }
    const angDiff = (u: number, v: number): number => Math.abs(Math.atan2(Math.sin(u - v), Math.cos(u - v)));
    return (
        angDiff(a.yaw, b.yaw) <= SAME_ANG_RAD &&
        angDiff(a.pitch, b.pitch) <= SAME_ANG_RAD &&
        angDiff(a.roll, b.roll) <= SAME_ANG_RAD
    );
}

async function resolveReferenceFrame(
    job: Job,
    clientID: number,
    frameOverride?: number,
): Promise<{ frame: number; source: ObjectState }> {
    const store = getCVATStore().getState();
    const lastEdited = getLastManualEditedFrame(job.id, clientID);
    const candidates = [
        frameOverride,
        lastEdited ?? undefined,
        store.annotation.player.frame.number,
    ].filter((v): v is number => typeof v === 'number');

    for (const f of candidates) {
        const onFrame: ObjectState[] = await job.annotations.get(f, false, []);
        const found = onFrame.find((s) => s.clientID === clientID);
        if (isVisibleCuboid(found)) {
            return { frame: f, source: found };
        }
    }
    throw new Error(
        `Object #${clientID} is not visible on frame ${frameOverride ?? store.annotation.player.frame.number}.`,
    );
}

export async function runApplyFromReference(
    clientID: number,
    frameOverride?: number,
    mode: ApplyToAllMode = 'size',
): Promise<PreviewData> {
    const t0 = performance.now();
    const store = getCVATStore().getState();
    const job: Job | null = store.annotation.job.instance;
    if (!job) throw new Error('No job is open.');

    const { frame: refFrame, source } = await resolveReferenceFrame(job, clientID, frameOverride);
    if (source.objectType !== ObjectType.TRACK) {
        throw new Error('Apply to all requires a track object (across multiple frames).');
    }

    const refBox = fromPoints(source.points as number[]);
    const label = source.label?.name ?? '';
    const manualSet = getManualEditedFrames(job.id, clientID);

    // Collect all visible frames of this track first.
    const trackEntries: { frame: number; state: ObjectState; points: number[]; box: Cuboid }[] = [];
    for (let f = job.startFrame; f <= job.stopFrame; f++) {
        const states: ObjectState[] = await job.annotations.get(f, false, []);
        const st = states.find((s) => s.clientID === clientID);
        if (!isVisibleCuboid(st)) continue;
        const pts = (st.points as number[]).slice(0, 16);
        trackEntries.push({
            frame: f,
            state: st,
            points: pts,
            box: fromPoints(pts),
        });
    }

    // Load PCD poses when Global pose alignment is needed ('full-global' or 'size-heading').
    const poses = new Map<number, THREE.Matrix4 | null>();
    if (mode === 'full-global' || mode === 'size-heading') {
        await Promise.all(
            trackEntries.map(async ({ frame: f }) => {
                try {
                    const cloud = await loadFrameCloud(job, f);
                    poses.set(f, cloud.pose);
                } catch (_err) {
                    poses.set(f, null);
                }
            }),
        );
    }

    const refPose = poses.get(refFrame) ?? null;
    if (mode === 'full-global' && !refPose) {
        throw new Error(
            `Frame ${refFrame} does not carry a LiDAR-to-World pose header (# NUSCENES_POSE). Use "Sync size to all" instead.`,
        );
    }

    const rows: PreviewRow[] = [];
    let flippedCount = 0;

    for (const entry of trackEntries) {
        const { frame: f, points, box } = entry;
        const key = `${clientID}:${f}`;

        // NEVER overwrite the reference frame the user just adjusted!
        if (f === refFrame) {
            rows.push({
                key,
                clientID,
                frame: f,
                label,
                proposal: null,
                defaultSelected: false,
                report: {
                    size: `${refBox.l.toFixed(2)} × ${refBox.w.toFixed(2)} × ${refBox.h.toFixed(2)}`,
                    note: '★ reference frame (kept as edited)',
                },
            });
            continue;
        }

        const editedEarlier = manualSet.has(f);

        if (mode === 'full-global') {
            const dstPose = poses.get(f) ?? null;
            if (!dstPose || !refPose) {
                rows.push({
                    key,
                    clientID,
                    frame: f,
                    label,
                    proposal: null,
                    report: { note: 'missing frame pose header (skipped)' },
                });
                continue;
            }
            const projected = transformCuboidBetweenFrames(refBox, refPose, dstPose);
            if (boxesNearlyEqual(box, projected)) {
                rows.push({
                    key,
                    clientID,
                    frame: f,
                    label,
                    proposal: null,
                    report: { note: 'already matches reference pose' },
                });
                continue;
            }
            const shiftM = Math.hypot(projected.x - box.x, projected.y - box.y, projected.z - box.z);
            const noteParts = [`Δxyz ${shiftM.toFixed(2)} m from F#${refFrame} global pose`];
            if (editedEarlier) noteParts.push('manually edited earlier (unchecked)');
            rows.push({
                key,
                clientID,
                frame: f,
                label,
                proposal: {
                    client_id: clientID,
                    frame: f,
                    points: toPoints(projected, points),
                },
                defaultSelected: !editedEarlier,
                report: {
                    size: `${box.l.toFixed(2)} × ${box.w.toFixed(2)} × ${box.h.toFixed(2)} → ` +
                        `${projected.l.toFixed(2)} × ${projected.w.toFixed(2)} × ${projected.h.toFixed(2)}`,
                    note: noteParts.join('; '),
                },
            });
            continue;
        }

        // 'size' or 'size-heading'
        let targetBox = box;
        let flipped = false;
        if (mode === 'size-heading' && refPose) {
            const dstPose = poses.get(f) ?? null;
            if (dstPose && isHeadingInvertedInGlobal(refBox, refPose, box, dstPose)) {
                // Rotate 180 deg around the box's own local +Z up-axis so road pitch/roll stay intact.
                targetBox = rotateBoxLocalAxis(targetBox, 'top', Math.PI, false);
                flipped = true;
            }
        }

        const sameSize =
            Math.abs(targetBox.l - refBox.l) < SAME_SIZE_M &&
            Math.abs(targetBox.w - refBox.w) < SAME_SIZE_M &&
            Math.abs(targetBox.h - refBox.h) < SAME_SIZE_M;

        if (sameSize && !flipped) {
            rows.push({
                key,
                clientID,
                frame: f,
                label,
                proposal: null,
                report: {
                    note: mode === 'size-heading' ? 'same size & heading already' : 'same size already',
                },
            });
            continue;
        }

        const { box: resized, kept } = sameSize ?
            { box: targetBox, kept: 'size unchanged' } :
            resizeKeepingSeenFaces(targetBox, refBox.l, refBox.w, refBox.h);

        if (flipped) flippedCount += 1;
        const notes: string[] = [];
        if (flipped) notes.push(`turned 180° to match F#${refFrame}`);
        if (!sameSize) notes.push(kept);
        if (editedEarlier) notes.push('manually edited earlier (unchecked)');

        const proposal: ToolProposal = {
            client_id: clientID,
            frame: f,
            points: toPoints(resized, points),
        };
        rows.push({
            key,
            clientID,
            frame: f,
            label,
            proposal,
            defaultSelected: !editedEarlier,
            report: {
                size: `${box.l.toFixed(2)} × ${box.w.toFixed(2)} × ${box.h.toFixed(2)} → ` +
                    `${refBox.l.toFixed(2)} × ${refBox.w.toFixed(2)} × ${refBox.h.toFixed(2)}`,
                note: notes.join('; '),
            },
        });
    }

    const otherRows = rows.filter((r) => r.frame !== refFrame);
    const changed = otherRows.filter((r) => r.proposal && r.defaultSelected !== false).length;
    const elapsedMs = Math.round(performance.now() - t0);

    if (mode === 'full-global') {
        return {
            title: `Apply full 3D box from F#${refFrame} to other frames · #${clientID}`,
            summary: `Reference frame F#${refFrame} is kept untouched. Propagates its global 3D box ` +
                `(${refBox.l.toFixed(2)} × ${refBox.w.toFixed(2)} × ${refBox.h.toFixed(2)} m) to ` +
                `${changed} of ${otherRows.length} other frame(s).`,
            rows,
            elapsedMs,
        };
    }

    if (mode === 'size-heading') {
        return {
            title: `Apply size + heading from F#${refFrame} to other frames · #${clientID}`,
            summary: `Reference frame F#${refFrame} is kept untouched. Size ` +
                `${refBox.l.toFixed(2)} × ${refBox.w.toFixed(2)} × ${refBox.h.toFixed(2)} m applied to ` +
                `${changed} of ${otherRows.length} other frame(s)` +
                (flippedCount ? ` (${flippedCount} inverted heading(s) turned 180°).` : '.'),
            rows,
            elapsedMs,
        };
    }

    return {
        title: `Sync size from F#${refFrame} to other frames · #${clientID}`,
        summary: `Reference frame F#${refFrame} is kept untouched. Size ` +
            `${refBox.l.toFixed(2)} × ${refBox.w.toFixed(2)} × ${refBox.h.toFixed(2)} m changes ` +
            `${changed} of ${otherRows.length} other frame(s). Seen faces and bottom stay.`,
        rows,
        elapsedMs,
    };
}

export async function runSyncSize(clientID: number, frameOverride?: number): Promise<PreviewData> {
    return runApplyFromReference(clientID, frameOverride, 'size');
}
