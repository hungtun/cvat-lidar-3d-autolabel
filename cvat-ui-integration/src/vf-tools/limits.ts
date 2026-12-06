// Copyright (C) 2026 cvat-lidar-3d-autolabel contributors
//
// SPDX-License-Identifier: MIT

// Size limit evaluation for the timeline bar and Multi-frame tiles. Fetches the shared table from
// GET /api/tools/size-limits and mirrors qc_rules.py (check_size, check_track_sizes).

import { Job, Label, ShapeType } from 'cvat-core-wrapper';
import { getSizeLimits, SizeLimits } from './api';

export type SizeSeverity = 'ok' | 'warning' | 'error';

export interface BoxSizeIssue {
    clientID: number;
    serverID: number | null;
    frame: number;
    label: string;
    severity: 'warning' | 'error';
    reason: string;
}

export interface FrameSizeSummary {
    frame: number;
    severity: SizeSeverity;
    errorCount: number;
    warningCount: number;
    issues: BoxSizeIssue[];
}

export interface ObjectFrameSizeStatus {
    severity: SizeSeverity;
    reasons: string[];
}

export interface JobSizeReport {
    frames: Map<number, FrameSizeSummary>;
    errorFrames: number[];
    warningFrames: number[];
    byObjectFrame: Map<string, ObjectFrameSizeStatus>;
    source: string;
}

export interface ExportedShapeLike {
    type?: string;
    clientID?: number;
    id?: number | null;
    frame?: number;
    label_id?: number;
    group?: number | null;
    outside?: boolean;
    points?: number[];
}

export interface ExportedTrackLike {
    clientID?: number;
    id?: number | null;
    label_id?: number;
    shapes?: ExportedShapeLike[];
}

export interface ExportedCollectionLike {
    tracks?: ExportedTrackLike[];
    shapes?: ExportedShapeLike[];
}

interface ExtractedBox {
    clientID: number;
    trackClientID: number | null;
    serverID: number | null;
    frame: number;
    label: string;
    l: number;
    w: number;
    h: number;
}

const TRACK_WARNING_DEVIATION = 0.03;
const TRACK_ERROR_DEVIATION = 0.20;
const TRACK_ERROR_MIN_FRAMES = 3;

const limitsCache = new Map<string, Promise<SizeLimits>>();

export function emptyJobSizeReport(source = 'unavailable'): JobSizeReport {
    return {
        frames: new Map(),
        errorFrames: [],
        warningFrames: [],
        byObjectFrame: new Map(),
        source,
    };
}

export function clearSizeLimitsCache(): void {
    limitsCache.clear();
}

export function fetchSizeLimitsForLabels(labelNames: string[]): Promise<SizeLimits> {
    const sorted = Array.from(new Set(labelNames.map((n) => n.trim()).filter(Boolean))).sort();
    const key = sorted.join('\0');
    let pending = limitsCache.get(key);
    if (!pending) {
        pending = getSizeLimits(sorted).catch((error) => {
            if (limitsCache.get(key) === pending) {
                limitsCache.delete(key);
            }
            throw error;
        });
        limitsCache.set(key, pending);
    }
    return pending;
}

export function labelNamesMap(labels: Label[]): Record<number, string> {
    const map: Record<number, string> = {};
    for (const lbl of labels) {
        if (typeof lbl.id === 'number') {
            map[lbl.id] = lbl.name;
        }
    }
    return map;
}

export async function fetchSizeLimitsForJob(job: Job): Promise<SizeLimits> {
    const names = (job.labels || []).map((l) => l.name);
    return fetchSizeLimitsForLabels(names);
}

function median(values: number[]): number {
    if (!values.length) return 0;
    const sorted = values.slice().sort((a, b) => a - b);
    const mid = Math.floor(sorted.length / 2);
    return sorted.length % 2 === 1 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
}

function resolveClassName(label: string, limits: SizeLimits): string | null {
    if (Object.prototype.hasOwnProperty.call(limits.labels, label)) {
        return limits.labels[label] ?? null;
    }
    const lower = label.trim().toLowerCase();
    if (Object.prototype.hasOwnProperty.call(limits.labels, lower)) {
        return limits.labels[lower] ?? null;
    }
    if (Object.prototype.hasOwnProperty.call(limits.classes, lower)) {
        return lower;
    }
    return null;
}

function extractBoxes(
    exported: ExportedCollectionLike,
    labelNamesById: Record<number, string>,
): { standalone: ExtractedBox[]; tracks: Map<number, ExtractedBox[]> } {
    const shapes = (exported.shapes || []).filter(
        (s) => s.type === ShapeType.CUBOID && !s.outside && Array.isArray(s.points) && s.points.length >= 9,
    );

    // Heading pointers may share a small group with their parent cuboid: keep only the largest per (frame, group).
    const biggest = new Map<string, { vol: number; idx: number }>();
    shapes.forEach((shape, idx) => {
        const group = Number(shape.group || 0);
        if (group <= 0) return;
        const pts = shape.points as number[];
        const vol = Math.abs(pts[6]) * Math.abs(pts[7]) * Math.abs(pts[8]);
        const frame = Math.trunc(Number(shape.frame ?? 0));
        const key = `${frame}:${group}`;
        const prev = biggest.get(key);
        if (!prev || vol > prev.vol) {
            biggest.set(key, { vol, idx });
        }
    });
    const keepGroupIdx = new Set<number>(Array.from(biggest.values(), (v) => v.idx));

    const standalone: ExtractedBox[] = [];
    shapes.forEach((shape, idx) => {
        const group = Number(shape.group || 0);
        if (group > 0 && !keepGroupIdx.has(idx)) return;
        const pts = shape.points as number[];
        const frame = Math.trunc(Number(shape.frame ?? 0));
        const labelId = Number(shape.label_id ?? -1);
        const clientID = typeof shape.clientID === 'number' ? shape.clientID : -1;
        standalone.push({
            clientID,
            trackClientID: null,
            serverID: typeof shape.id === 'number' ? shape.id : null,
            frame,
            label: labelNamesById[labelId] ?? String(labelId),
            l: Math.abs(Number(pts[6])),
            w: Math.abs(Number(pts[7])),
            h: Math.abs(Number(pts[8])),
        });
    });

    const tracks = new Map<number, ExtractedBox[]>();
    (exported.tracks || []).forEach((track, trackIdx) => {
        const labelId = Number(track.label_id ?? -1);
        const label = labelNamesById[labelId] ?? String(labelId);
        const trackClientID = typeof track.clientID === 'number' ? track.clientID : -(trackIdx + 1);
        const serverID = typeof track.id === 'number' ? track.id : null;
        const keyframes: ExtractedBox[] = [];
        const rawShapes = (track.shapes || []).slice().sort((a, b) => Number(a.frame ?? 0) - Number(b.frame ?? 0));
        for (const ks of rawShapes) {
            if (ks.outside || ks.type !== ShapeType.CUBOID || !Array.isArray(ks.points) || ks.points.length < 9) {
                continue;
            }
            const pts = ks.points;
            keyframes.push({
                clientID: trackClientID,
                trackClientID,
                serverID,
                frame: Math.trunc(Number(ks.frame ?? 0)),
                label,
                l: Math.abs(Number(pts[6])),
                w: Math.abs(Number(pts[7])),
                h: Math.abs(Number(pts[8])),
            });
        }
        if (keyframes.length > 0) {
            tracks.set(trackClientID, keyframes);
        }
    });

    return { standalone, tracks };
}

function recordIssue(
    frames: Map<number, FrameSizeSummary>,
    byObjectFrame: Map<string, ObjectFrameSizeStatus>,
    issue: BoxSizeIssue,
): void {
    let summary = frames.get(issue.frame);
    if (!summary) {
        summary = {
            frame: issue.frame,
            severity: 'ok',
            errorCount: 0,
            warningCount: 0,
            issues: [],
        };
        frames.set(issue.frame, summary);
    }
    summary.issues.push(issue);
    if (issue.severity === 'error') {
        summary.errorCount += 1;
        summary.severity = 'error';
    } else {
        summary.warningCount += 1;
        if (summary.severity === 'ok') summary.severity = 'warning';
    }

    const objKey = `${issue.clientID}:${issue.frame}`;
    const existing = byObjectFrame.get(objKey);
    if (!existing) {
        byObjectFrame.set(objKey, {
            severity: issue.severity,
            reasons: [issue.reason],
        });
    } else {
        if (issue.severity === 'error') existing.severity = 'error';
        existing.reasons.push(issue.reason);
    }
}

function fmtPair(a: number, b: number): [string, string] {
    const a2 = a.toFixed(2);
    const b2 = b.toFixed(2);
    if (a2 !== b2) return [a2, b2];
    return [a.toFixed(3), b.toFixed(3)];
}

export function evaluateExportedAnnotations(
    exported: ExportedCollectionLike,
    labelNamesById: Record<number, string>,
    limits: SizeLimits,
): JobSizeReport {
    const { standalone, tracks } = extractBoxes(exported, labelNamesById);
    const frames = new Map<number, FrameSizeSummary>();
    const byObjectFrame = new Map<string, ObjectFrameSizeStatus>();
    const slack = Number.isFinite(limits.slack) ? limits.slack : 0.1;

    const allBoxes: ExtractedBox[] = [...standalone];
    tracks.forEach((kfs) => allBoxes.push(...kfs));

    // Rule 1: Class min/max bounds with warning slack buffer (mirrors qc_rules.check_size + size_range).
    for (const box of allBoxes) {
        const cls = resolveClassName(box.label, limits);
        if (!cls) continue;
        const classLimits = limits.classes[cls];
        if (!classLimits) continue;

        const dims: { key: 'l' | 'w' | 'h'; val: number; range: [number, number] }[] = [
            { key: 'l', val: box.l, range: classLimits.l },
            { key: 'w', val: box.w, range: classLimits.w },
            { key: 'h', val: box.h, range: classLimits.h },
        ];

        let worstErrRatio = 0;
        let worstErrReason = '';
        let worstWarnRatio = 0;
        let worstWarnReason = '';

        for (const { key, val, range } of dims) {
            const [lo, hi] = range;
            const loSlack = lo * (1 - slack);
            const hiSlack = hi * (1 + slack);
            if (val < loSlack) {
                const r = (loSlack - val) / loSlack;
                if (r > worstErrRatio) {
                    worstErrRatio = r;
                    const [vs, bs] = fmtPair(val, loSlack);
                    worstErrReason = `${key} ${vs}m < ${bs}m`;
                }
            } else if (val > hiSlack) {
                const r = (val - hiSlack) / hiSlack;
                if (r > worstErrRatio) {
                    worstErrRatio = r;
                    const [vs, bs] = fmtPair(val, hiSlack);
                    worstErrReason = `${key} ${vs}m > ${bs}m`;
                }
            } else if (val < lo) {
                const r = (lo - val) / lo;
                if (r > worstWarnRatio) {
                    worstWarnRatio = r;
                    const [vs, bs] = fmtPair(val, lo);
                    worstWarnReason = `${key} ${vs}m < ${bs}m (slack)`;
                }
            } else if (val > hi) {
                const r = (val - hi) / hi;
                if (r > worstWarnRatio) {
                    worstWarnRatio = r;
                    const [vs, bs] = fmtPair(val, hi);
                    worstWarnReason = `${key} ${vs}m > ${bs}m (slack)`;
                }
            }
        }

        if (worstErrRatio > 0) {
            recordIssue(frames, byObjectFrame, {
                clientID: box.clientID,
                serverID: box.serverID,
                frame: box.frame,
                label: box.label,
                severity: 'error',
                reason: worstErrReason,
            });
        } else if (worstWarnRatio > 0) {
            recordIssue(frames, byObjectFrame, {
                clientID: box.clientID,
                serverID: box.serverID,
                frame: box.frame,
                label: box.label,
                severity: 'warning',
                reason: worstWarnReason,
            });
        }
    }

    // Rule 2: Track size consistency across keyframes (> 3% warning, >= 20% with >= 3 keyframes error).
    tracks.forEach((keyframes) => {
        if (keyframes.length < 2) return;
        const medL = median(keyframes.map((k) => k.l));
        const medW = median(keyframes.map((k) => k.w));
        const medH = median(keyframes.map((k) => k.h));

        for (const kf of keyframes) {
            const checks: { name: string; val: number; med: number }[] = [
                { name: 'l', val: kf.l, med: medL },
                { name: 'w', val: kf.w, med: medW },
                { name: 'h', val: kf.h, med: medH },
            ];
            let worstDev = 0;
            let worstTxt = '';
            for (const { name, val, med } of checks) {
                if (med <= 1e-3) continue;
                const dev = Math.abs(val - med) / med;
                if (dev > worstDev) {
                    worstDev = dev;
                    worstTxt = `${name} ${val.toFixed(2)}m vs track ${med.toFixed(2)}m (${Math.round(dev * 100)}%)`;
                }
            }

            if (keyframes.length >= TRACK_ERROR_MIN_FRAMES && worstDev >= TRACK_ERROR_DEVIATION) {
                recordIssue(frames, byObjectFrame, {
                    clientID: kf.clientID,
                    serverID: kf.serverID,
                    frame: kf.frame,
                    label: kf.label,
                    severity: 'error',
                    reason: worstTxt,
                });
            } else if (worstDev > TRACK_WARNING_DEVIATION) {
                recordIssue(frames, byObjectFrame, {
                    clientID: kf.clientID,
                    serverID: kf.serverID,
                    frame: kf.frame,
                    label: kf.label,
                    severity: 'warning',
                    reason: worstTxt,
                });
            }
        }
    });

    const errorFrames: number[] = [];
    const warningFrames: number[] = [];
    Array.from(frames.values())
        .sort((a, b) => a.frame - b.frame)
        .forEach((summary) => {
            if (summary.errorCount > 0) errorFrames.push(summary.frame);
            if (summary.warningCount > 0) warningFrames.push(summary.frame);
        });

    return {
        frames,
        errorFrames,
        warningFrames,
        byObjectFrame,
        source: limits.source,
    };
}
