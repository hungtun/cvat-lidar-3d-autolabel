// Copyright (C) 2026 cvat-lidar-3d-autolabel contributors
//
// SPDX-License-Identifier: MIT

// Tracks frames manually edited by the annotator in the current session per (jobId, clientID), plus an undo
// stack aligned with edits so "Apply to all" / "Sync size to all" / Track tools always use the frame the
// annotator just fixed as the reference and never overwrite manually adjusted frames.

import { useEffect, useState } from 'react';

interface EditEntry {
    jobId: number;
    clientID: number;
    frame: number;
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

export function recordManualFrameEdit(jobId: number, clientID: number, frame: number): void {
    const key = objKey(jobId, clientID);
    let set = manualByObject.get(key);
    if (!set) {
        set = new Set<number>();
        manualByObject.set(key, set);
    }
    set.add(frame);
    lastFrameByObject.set(key, frame);
    editStack.push({ jobId, clientID, frame });
    emit();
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
