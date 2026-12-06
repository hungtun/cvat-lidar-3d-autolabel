// Copyright (C) 2026 cvat-lidar-3d-autolabel contributors
//
// SPDX-License-Identifier: MIT

// Shared open/close/selection state for Multi-frame mode, coordinated with Global Map so the two
// full-screen overlays never stack on top of each other.

import { useEffect, useState } from 'react';

export interface MultiFrameState {
    open: boolean;
    clientID: number | null;
}

let state: MultiFrameState = {
    open: false,
    clientID: null,
};

const listeners = new Set<() => void>();
const onOpenHooks = new Set<() => void>();

function emit(): void {
    listeners.forEach((listener) => listener());
}

export function getMultiFrameState(): MultiFrameState {
    return state;
}

export function subscribeMultiFrame(listener: () => void): () => void {
    listeners.add(listener);
    return () => {
        listeners.delete(listener);
    };
}

export function onMultiFrameOpened(hook: () => void): () => void {
    onOpenHooks.add(hook);
    return () => {
        onOpenHooks.delete(hook);
    };
}

export function useMultiFrameState(): MultiFrameState {
    const [current, setCurrent] = useState<MultiFrameState>(() => state);
    useEffect(() => {
        setCurrent(state);
        return subscribeMultiFrame(() => setCurrent(state));
    }, []);
    return current;
}

export function openMultiFrame(clientID?: number | null): void {
    onOpenHooks.forEach((hook) => hook());
    state = {
        open: true,
        clientID: clientID !== undefined ? clientID : state.clientID,
    };
    emit();
}

export function closeMultiFrame(): void {
    if (!state.open) return;
    state = { ...state, open: false };
    emit();
}

export function toggleMultiFrame(defaultClientID?: number | null): void {
    if (state.open) {
        closeMultiFrame();
    } else {
        openMultiFrame(defaultClientID);
    }
}

export function setMultiFrameClientID(clientID: number | null): void {
    if (state.clientID === clientID) return;
    state = { ...state, clientID };
    emit();
}
