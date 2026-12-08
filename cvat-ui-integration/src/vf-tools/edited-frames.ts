// Copyright (C) 2026 cvat-lidar-3d-autolabel contributors
//
// SPDX-License-Identifier: MIT

// Tracks frames manually edited by the annotator in the current session per (jobId, clientID), plus an undo
// stack aligned with edits so "Apply to all" / "Sync size to all" / Track tools always use the frame the
// annotator just fixed as the reference and never overwrite manually adjusted frames.

import { useEffect, useState } from 'react';
import { Cuboid } from './cuboid';
import { worldDeltaToLocal } from './multi-frame/edit-math';

// How one edit resized the box, per local axis (length along +X front, width along +Y left, height along +Z up):
// the size change and the centre shift along that axis. A face dragged out by d gives growth d and shift +-d/2;
// both faces dragged out by d give growth 2d and shift 0. A move or a turn changes no size and counts for nothing.
export interface FaceEdit {
    growth: [number, number, number];
    shift: [number, number, number];
}

interface EditEntry {
    jobId: number;
    clientID: number;
    frame: number;
    // Undefined when the edit's "before" box was not known, or once an "Apply to all" has used it.
    faces?: FaceEdit;
}

const MIN_GROWTH_M = 0.001;

export function faceEditOf(before: Cuboid, after: Cuboid): FaceEdit {
    const [su, sv, sz] = worldDeltaToLocal(before, after.x - before.x, after.y - before.y, after.z - before.z);
    const growth: [number, number, number] = [after.l - before.l, after.w - before.w, after.h - before.h];
    const shift: [number, number, number] = [su, sv, sz];
    // An axis whose size did not change was only moved: its shift says nothing about which face was dragged.
    for (let i = 0; i < 3; i++) {
        if (Math.abs(growth[i]) < MIN_GROWTH_M) {
            growth[i] = 0;
            shift[i] = 0;
        }
    }
    return { growth, shift };
}

const manualByObject = new Map<string, Set<number>>();
const lastFrameByObject = new Map<string, number>();
const editStack: EditEntry[] = [];
const listeners = new Set<() => void>();

function objKey(jobId: number, clientID: number): string {
    return `${jobId}:${clientID}`;
}

function emit(): void {
    listeners.forEach((fn) => fn());
}

export function recordManualFrameEdit(jobId: number, clientID: number, frame: number, faces?: FaceEdit): void {
    const key = objKey(jobId, clientID);
    let set = manualByObject.get(key);
    if (!set) {
        set = new Set<number>();
        manualByObject.set(key, set);
    }
    set.add(frame);
    lastFrameByObject.set(key, frame);
    editStack.push({
        jobId, clientID, frame, faces,
    });
    emit();
}

// The resizes made on a frame since the last "Apply to all" from it, summed per axis: growth and centre shift.
// Null when none of them was recorded with its "before" box (an edit made before the page was loaded, say).
export function getFrameFaceEdits(jobId: number, clientID: number, frame: number): FaceEdit | null {
    const sum: FaceEdit = { growth: [0, 0, 0], shift: [0, 0, 0] };
    let any = false;
    for (const e of editStack) {
        if (e.jobId !== jobId || e.clientID !== clientID || e.frame !== frame || !e.faces) continue;
        any = true;
        for (let i = 0; i < 3; i++) {
            sum.growth[i] += e.faces.growth[i];
            sum.shift[i] += e.faces.shift[i];
        }
    }
    return any ? sum : null;
}

// After "Apply to all" the other frames match the frame's new size: later edits there start a new split.
export function consumeFrameFaceEdits(jobId: number, clientID: number, frame: number): void {
    for (const e of editStack) {
        if (e.jobId === jobId && e.clientID === clientID && e.frame === frame) e.faces = undefined;
    }
}

export function popLastManualEdit(jobId: number): void {
    for (let i = editStack.length - 1; i >= 0; i--) {
        if (editStack[i].jobId === jobId) {
            const popped = editStack.splice(i, 1)[0];
            const key = objKey(popped.jobId, popped.clientID);
            const stillHasSameFrame = editStack.some(
                (e) => e.jobId === popped.jobId && e.clientID === popped.clientID && e.frame === popped.frame,
            );
            if (!stillHasSameFrame) {
                manualByObject.get(key)?.delete(popped.frame);
            }
            // Recompute last edited frame for this object if any remain.
            let latest: number | undefined;
            for (let j = editStack.length - 1; j >= 0; j--) {
                const e = editStack[j];
                if (e.jobId === popped.jobId && e.clientID === popped.clientID) {
                    latest = e.frame;
                    break;
                }
            }
            if (latest !== undefined) {
                lastFrameByObject.set(key, latest);
            } else {
                lastFrameByObject.delete(key);
            }
            emit();
            return;
        }
    }
}

export function getManualEditedFrames(jobId: number, clientID: number): ReadonlySet<number> {
    return manualByObject.get(objKey(jobId, clientID)) ?? new Set<number>();
}

export function getLastManualEditedFrame(jobId: number, clientID: number): number | null {
    return lastFrameByObject.get(objKey(jobId, clientID)) ?? null;
}

export function subscribeManualEdits(listener: () => void): () => void {
    listeners.add(listener);
    return () => {
        listeners.delete(listener);
    };
}

export function useManualEditsVersion(): number {
    const [ver, setVer] = useState(0);
    useEffect(() => subscribeManualEdits(() => setVer((v) => v + 1)), []);
    return ver;
}
