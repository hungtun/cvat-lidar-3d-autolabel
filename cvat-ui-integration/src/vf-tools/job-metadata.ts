// Copyright (C) 2026 cvat-lidar-3d-autolabel contributors
//
// SPDX-License-Identifier: MIT

// Shared read-only metadata loader for CVAT 3D jobs whose .pcd headers carry no # NUSCENES_* lines.
// Fetches LiDAR-to-World poses (from task ZIP calibration or backend LiDAR ego-motion ICP) and
// camera calibration matrices (K, T_lidar_to_cam) once per jobId from /api/tools/job-metadata/{job_id}.

import * as THREE from 'three';
import { getAutoLabelDashboardUrl } from 'components/common/auto-label-button';

export interface BackendCameraCalib {
    name: string;
    K: number[]; // 9 floats (3x3 row-major)
    T: number[]; // 16 floats (4x4 row-major T_lidar_to_cam)
    width?: number;
    height?: number;
}

export interface JobMetadataResponse {
    job_id: number;
    task_id: number;
    pose_source: string;
    calib_source: string;
    poses: Record<string, number[]>;
    cameras: Record<string, Record<string, BackendCameraCalib>>;
}

const poseCache = new Map<number, Promise<Map<number, THREE.Matrix4>>>();
const cameraCache = new Map<number, Promise<Map<number, Record<string, BackendCameraCalib>>>>();

async function fetchJobMetadata(jobId: number, includeCameras: boolean): Promise<JobMetadataResponse | null> {
    const controller = new AbortController();
    const timer = window.setTimeout(() => controller.abort(), 90000);
    try {
        const suffix = includeCameras ? '?include_cameras=1' : '';
        const response = await fetch(
            `${getAutoLabelDashboardUrl()}/api/tools/job-metadata/${encodeURIComponent(String(jobId))}${suffix}`,
            {
                credentials: 'same-origin',
                headers: { Accept: 'application/json' },
                signal: controller.signal,
            },
        );
        if (!response.ok) return null;
        return (await response.json()) as JobMetadataResponse;
    } catch (_err) {
        return null;
    } finally {
        window.clearTimeout(timer);
    }
}

function matrixFromRowMajor(values: number[] | undefined): THREE.Matrix4 | null {
    if (!Array.isArray(values) || values.length < 16) return null;
    if (!values.slice(0, 16).every((v) => Number.isFinite(v))) return null;
    return new THREE.Matrix4().set(...(values.slice(0, 16) as [
        number, number, number, number, number, number, number, number,
        number, number, number, number, number, number, number, number,
    ]));
}

export function loadJobPoses(jobId: number): Promise<Map<number, THREE.Matrix4>> {
    let entry = poseCache.get(jobId);
    if (!entry) {
        entry = fetchJobMetadata(jobId, false).then((data) => {
            const map = new Map<number, THREE.Matrix4>();
            if (data && data.poses) {
                Object.entries(data.poses).forEach(([k, vals]) => {
                    const frame = Number(k);
                    const mat = matrixFromRowMajor(vals);
                    if (Number.isInteger(frame) && mat) {
                        map.set(frame, mat);
                    }
                });
            }
            if (map.size === 0 && poseCache.get(jobId) === entry) {
                poseCache.delete(jobId);
            }
            return map;
        });
        poseCache.set(jobId, entry);
    }
    return entry;
}

export async function loadJobPose(jobId: number, frame: number): Promise<THREE.Matrix4 | null> {
    const poses = await loadJobPoses(jobId);
    const hit = poses.get(frame);
    return hit ? hit.clone() : null;
}

export function loadJobCameras(jobId: number): Promise<Map<number, Record<string, BackendCameraCalib>>> {
    let entry = cameraCache.get(jobId);
    if (!entry) {
        entry = fetchJobMetadata(jobId, true).then((data) => {
            const map = new Map<number, Record<string, BackendCameraCalib>>();
            if (data && data.cameras) {
                Object.entries(data.cameras).forEach(([k, cams]) => {
                    const frame = Number(k);
                    if (Number.isInteger(frame) && cams && Object.keys(cams).length > 0) {
                        map.set(frame, cams);
                    }
                });
            }
            // Populate poseCache opportunistically from the same response so poses are not fetched twice.
            if (data && data.poses && !poseCache.has(jobId)) {
                const pMap = new Map<number, THREE.Matrix4>();
                Object.entries(data.poses).forEach(([k, vals]) => {
                    const frame = Number(k);
                    const mat = matrixFromRowMajor(vals);
                    if (Number.isInteger(frame) && mat) pMap.set(frame, mat);
                });
                if (pMap.size > 0) poseCache.set(jobId, Promise.resolve(pMap));
            }
            if (!data && cameraCache.get(jobId) === entry) {
                cameraCache.delete(jobId);
            }
            return map;
        });
        cameraCache.set(jobId, entry);
    }
    return entry;
}

export async function loadJobFrameCameras(
    jobId: number,
    frame: number,
): Promise<Record<string, BackendCameraCalib> | null> {
    const all = await loadJobCameras(jobId);
    return all.get(frame) ?? null;
}

export function clearJobMetadataCache(): void {
    poseCache.clear();
    cameraCache.clear();
}
