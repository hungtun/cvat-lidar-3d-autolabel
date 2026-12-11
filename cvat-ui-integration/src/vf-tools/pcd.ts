// Copyright (C) 2026 cvat-lidar-3d-autolabel contributors
//
// SPDX-License-Identifier: MIT

// Point clouds of job frames with their pose, kept in an LRU cache shared by the global map and the
// annotation tools, so a frame is downloaded and parsed once. The pose comes from the PCD header when
// it carries one (``# NUSCENES_POSE:``, ``# POSE:`` or ``# LIDAR_TO_WORLD:``, 16 numbers, row-major
// LiDAR -> world).

import * as THREE from 'three';
import { PCDLoader } from 'three/examples/jsm/loaders/PCDLoader';
import { Job } from 'cvat-core-wrapper';
import { clearJobMetadataCache, loadJobPose } from './job-metadata';

export interface FrameCloud {
    frame: number;
    // x, y, z of each finite point in the LiDAR frame. Shared by every reader: never modify it.
    points: Float32Array;
    header: string;
    pose: THREE.Matrix4 | null;
}

// About 0.4 MB per nuScenes frame.
const MAX_FRAMES = 120;
const POSE_LINE = /^#\s*(?:NUSCENES_POSE|POSE|LIDAR_TO_WORLD)\s*:?\s*(.+)$/m;

const loader = new PCDLoader();
const cache = new Map<string, Promise<FrameCloud>>();

function headerOf(buffer: ArrayBuffer): string {
    const text = new TextDecoder('latin1').decode(new Uint8Array(buffer, 0, Math.min(32768, buffer.byteLength)));
    const end = text.indexOf('\nDATA');
    return end >= 0 ? text.slice(0, end) : text;
}

export function poseFromHeader(header: string): THREE.Matrix4 | null {
    const match = header.match(POSE_LINE);
    if (!match) return null;
    const values = match[1].trim().split(/[\s,]+/).map(Number).filter((v) => Number.isFinite(v));
    if (values.length < 16) return null;
    // Matrix4.set takes row-major values.
    return new THREE.Matrix4().set(...(values.slice(0, 16) as [
        number, number, number, number, number, number, number, number,
        number, number, number, number, number, number, number, number,
    ]));
}

function finitePositions(points: THREE.Points): Float32Array {
    const source = points.geometry.getAttribute('position').array as Float32Array;
    const out = new Float32Array(source.length);
    let n = 0;
    for (let i = 0; i < source.length; i += 3) {
        const x = source[i];
        const y = source[i + 1];
        const z = source[i + 2];
        if (Number.isFinite(x) && Number.isFinite(y) && Number.isFinite(z) && (x !== 0 || y !== 0 || z !== 0)) {
            out[n++] = x;
            out[n++] = y;
            out[n++] = z;
        }
    }
    points.geometry.dispose();
    return out.slice(0, n);
}

async function download(job: Job, frame: number): Promise<FrameCloud> {
    const frameData = await job.frames.get(frame);
    const { imageData } = await frameData.data();
    const buffer = await (imageData as Blob).arrayBuffer();
    const header = headerOf(buffer);
    let pose = poseFromHeader(header);
    if (!pose) {
        pose = await loadJobPose(job.id, frame);
    }
    return {
        frame,
        points: finitePositions(loader.parse(buffer)),
        header,
        pose,
    };
}

export function loadFrameCloud(job: Job, frame: number): Promise<FrameCloud> {
    const key = `${job.id}:${frame}`;
    let entry = cache.get(key);
    if (entry) {
        // Most recently used goes last.
        cache.delete(key);
    } else {
        entry = download(job, frame);
        // A failed download is not cached: the next call tries again.
        entry.catch(() => { if (cache.get(key) === entry) cache.delete(key); });
    }
    cache.set(key, entry);
    while (cache.size > MAX_FRAMES) {
        cache.delete(cache.keys().next().value as string);
    }
    return entry;
}

export function clearFrameClouds(): void {
    cache.clear();
    clearJobMetadataCache();
}
