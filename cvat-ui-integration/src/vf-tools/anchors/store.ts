// Copyright (C) 2026 cvat-lidar-3d-autolabel contributors
//
// SPDX-License-Identifier: MIT

// Ground anchors (docs/VINFAST_TOOLS_PLAN.md, phase 3): objects the annotator marked as standing on the
// ground. Kept per job in localStorage, by CVAT server id (client id while the object is not saved). The
// sidecar reads each anchor's box on the frames where it exists: Fit ground uses them as source L3, and
// Follow mode fits the chosen boxes on the anchor only.

import { useEffect, useState } from 'react';

export interface AnchorRef {
    key: string;
    clientID: number;
    serverID: number | null;
    label: string;
}

export interface FollowState {
    anchor: AnchorRef;
    followers: number[]; // client ids, in the order they were picked
}

const listeners = new Set<() => void>();
let follow: FollowState | null = null;

function notify(): void {
    listeners.forEach((listener) => listener());
}

function storageKey(jobID: number): string {
    return `vf-ground-anchors:${jobID}`;
}

export function anchorKey(clientID: number, serverID: number | null | undefined): string {
    return serverID ? `s${serverID}` : `c${clientID}`;
}

export function loadAnchors(jobID: number): AnchorRef[] {
    try {
        const parsed = JSON.parse(window.localStorage.getItem(storageKey(jobID)) ?? '[]');
        return Array.isArray(parsed) ? parsed.filter((item) => item && typeof item.key === 'string') : [];
    } catch (_error) {
        return [];
    }
}

function saveAnchors(jobID: number, anchors: AnchorRef[]): void {
    try {
        window.localStorage.setItem(storageKey(jobID), JSON.stringify(anchors));
    } catch (_error) {
        // Storage full or blocked: the anchors last for this page only.
    }
    notify();
}

export function anchorKeys(jobID: number): Set<string> {
    return new Set(loadAnchors(jobID).map((anchor) => anchor.key));
}

export function isAnchor(jobID: number, clientID: number, serverID: number | null | undefined): boolean {
    return anchorKeys(jobID).has(anchorKey(clientID, serverID));
}

// Adds the object as an anchor, or removes it. Returns true when it is an anchor afterwards.
export function toggleAnchor(jobID: number, ref: Omit<AnchorRef, 'key'>): boolean {
    const key = anchorKey(ref.clientID, ref.serverID);
    const anchors = loadAnchors(jobID);
    const kept = anchors.filter((anchor) => anchor.key !== key);
    if (kept.length !== anchors.length) {
        saveAnchors(jobID, kept);
        if (follow?.anchor.key === key) stopFollow();
        return false;
    }
    saveAnchors(jobID, [...kept, { ...ref, key }]);
    return true;
}

export function followState(): FollowState | null {
    return follow;
}

export function startFollow(anchor: AnchorRef): void {
    follow = { anchor, followers: [] };
    notify();
}

export function toggleFollower(clientID: number): void {
    if (!follow || clientID === follow.anchor.clientID) return;
    const has = follow.followers.includes(clientID);
    follow = {
        ...follow,
        followers: has ? follow.followers.filter((id) => id !== clientID) : [...follow.followers, clientID],
    };
    notify();
}

export function stopFollow(): void {
    if (!follow) return;
    follow = null;
    notify();
}

export function subscribeAnchors(listener: () => void): () => void {
    listeners.add(listener);
    return () => { listeners.delete(listener); };
}

// Re-renders when anchors or Follow mode change.
export function useAnchorsVersion(): number {
    const [version, setVersion] = useState(0);
    useEffect(() => subscribeAnchors(() => setVersion((v) => v + 1)), []);
    return version;
}
