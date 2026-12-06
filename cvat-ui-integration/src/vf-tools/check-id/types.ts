// Copyright (C) 2026 cvat-lidar-3d-autolabel contributors
//
// SPDX-License-Identifier: MIT

export interface CheckIdPair {
    id: string;
    from_id: number;
    to_id: number;
    from_server_id?: number | null;
    to_server_id?: number | null;
    label: string;
    score: number;
    from_frame: number;
    to_frame: number;
    delta_m: number;
    gap_frames: number;
    occluder_id?: number | null;
    reason?: string;
}

export interface CheckIdChain {
    id: string;
    track_ids: number[];
    pair_ids: string[];
    related_ids: number[];
    label: string;
}

export interface CheckIdDecision {
    status: 'merged' | 'rejected' | 'dismissed';
    merged_into?: number;
    a_server_id?: number;
    b_server_id?: number;
    timestamp: number;
    summary?: string;
}

export interface CheckIdResult {
    pairs: CheckIdPair[];
    chains: CheckIdChain[];
    reviewed?: Record<string, CheckIdDecision>;
    source: 'sidecar' | 'local-preview';
    note?: string;
}

export interface InspectedPairOverlay {
    pair: CheckIdPair;
    showNearby: boolean;
    nearbyIDs: number[];
}

export interface WorldVec3 {
    x: number;
    y: number;
    z: number;
}

export interface WorldQuat {
    x: number;
    y: number;
    z: number;
    w: number;
}

export interface WorldBoxSample {
    clientID: number;
    label: string;
    position: WorldVec3;
    quaternion: WorldQuat;
    scale: WorldVec3;
}

export interface WorldFrameSample {
    frame: number;
    position: WorldVec3;
    boxes: WorldBoxSample[];
}

export interface WorldMapDataLike {
    frames: WorldFrameSample[];
}
