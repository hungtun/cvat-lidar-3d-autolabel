// Copyright (C) 2026 cvat-lidar-3d-autolabel contributors
//
// SPDX-License-Identifier: MIT

// Client for POST /api/tools/check-id, local persistence of Reviewed decisions, and single-undo
// track merging via job.annotations.merge([stateA, stateB]).

import { fetchAnnotationsAsync } from 'actions/annotation-actions';
import { getAutoLabelDashboardUrl } from 'components/common/auto-label-button';
import { Job, ObjectState, ShapeType } from 'cvat-core-wrapper';
import { getCVATStore } from 'cvat-store';

import { ToolBox, ToolError } from '../api';
import { refreshSizeTimeline } from '../timeline/store';
import { computeLocalCheckId } from './local-fallback';
import {
    CheckIdChain, CheckIdDecision, CheckIdPair, CheckIdResult, WorldMapDataLike,
} from './types';

const CHECK_ID_TIMEOUT_MS = 60000;
const MAX_REQUEST_BOXES = 50000;

function storageKey(jobId: number): string {
    return `vf-checkid-reviewed:${jobId}`;
}

export function loadCheckIdDecisions(jobId: number): Record<string, CheckIdDecision> {
    try {
        const raw = window.localStorage.getItem(storageKey(jobId));
        if (!raw) return {};
        const parsed = JSON.parse(raw);
        return parsed && typeof parsed === 'object' ? parsed : {};
    } catch (_err) {
        return {};
    }
}

export function saveCheckIdDecision(
    jobId: number,
    key: string,
    decision: CheckIdDecision,
): Record<string, CheckIdDecision> {
    const next = { ...loadCheckIdDecisions(jobId), [key]: decision };
    try {
        window.localStorage.setItem(storageKey(jobId), JSON.stringify(next));
    } catch (_err) {
        // Ignore storage quota issues.
    }
    return next;
}

export function removeCheckIdDecision(jobId: number, key: string): Record<string, CheckIdDecision> {
    const next = { ...loadCheckIdDecisions(jobId) };
    delete next[key];
    try {
        window.localStorage.setItem(storageKey(jobId), JSON.stringify(next));
    } catch (_err) {
        // Ignore storage errors.
    }
    return next;
}

function normalizePair(raw: any): CheckIdPair | null {
    if (!raw || typeof raw.from_id !== 'number' || typeof raw.to_id !== 'number') return null;
    return {
        id: String(raw.id ?? `${raw.from_id}->${raw.to_id}`),
        from_id: raw.from_id,
        to_id: raw.to_id,
        from_server_id: typeof raw.from_server_id === 'number' ? raw.from_server_id : null,
        to_server_id: typeof raw.to_server_id === 'number' ? raw.to_server_id : null,
        label: String(raw.label ?? ''),
        score: Number(raw.score ?? 0),
        from_frame: Number(raw.from_frame ?? 0),
        to_frame: Number(raw.to_frame ?? 0),
        delta_m: Number(raw.delta_m ?? 0),
        gap_frames: Number(raw.gap_frames ?? Math.max(0, Number(raw.to_frame ?? 0) - Number(raw.from_frame ?? 0))),
        occluder_id: typeof raw.occluder_id === 'number' ? raw.occluder_id : null,
        reason: raw.reason ? String(raw.reason) : undefined,
    };
}

function normalizeChain(raw: any): CheckIdChain | null {
    if (!raw || !Array.isArray(raw.track_ids) || raw.track_ids.length < 2) return null;
    return {
        id: String(raw.id ?? `chain:${raw.track_ids.join('->')}`),
        track_ids: raw.track_ids.map(Number),
        pair_ids: Array.isArray(raw.pair_ids) ? raw.pair_ids.map(String) : [],
        related_ids: Array.isArray(raw.related_ids) ? raw.related_ids.map(Number) : [],
        label: String(raw.label ?? ''),
    };
}

function parseServerReviewed(rawList: any): Record<string, CheckIdDecision> {
    const out: Record<string, CheckIdDecision> = {};
    if (!Array.isArray(rawList)) return out;
    for (const item of rawList) {
        if (!item || typeof item.a !== 'number' || typeof item.b !== 'number') continue;
        const status = item.decision === 'merged' || item.decision === 'rejected' || item.decision === 'dismissed' ?
            item.decision :
            'rejected';
        const parsedTime = typeof item.at === 'string' ? Date.parse(item.at) : NaN;
        const key = `server:${item.a}-${item.b}`;
        out[key] = {
            status,
            a_server_id: item.a,
            b_server_id: item.b,
            timestamp: Number.isFinite(parsedTime) ? parsedTime : Date.now(),
            summary: typeof item.note === 'string' && item.note ? item.note : `Server #${item.a} → #${item.b}`,
        };
    }
    return out;
}

function parseSidecarResponse(body: any): {
    pairs: CheckIdPair[];
    chains: CheckIdChain[];
    reviewed: Record<string, CheckIdDecision>;
    note?: string;
} {
    const directPairs = Array.isArray(body?.pairs) ? body.pairs : null;
    const reportRows = Array.isArray(body?.report) ? body.report : null;
    const rawPairs = directPairs ?? reportRows ?? [];
    const pairs = rawPairs.map(normalizePair).filter((p: CheckIdPair | null): p is CheckIdPair => Boolean(p));
    const chains = (Array.isArray(body?.chains) ? body.chains : [])
        .map(normalizeChain)
        .filter((c: CheckIdChain | null): c is CheckIdChain => Boolean(c));
    return {
        pairs,
        chains,
        reviewed: parseServerReviewed(body?.reviewed),
        note: typeof body?.summary === 'string' ? body.summary : undefined,
    };
}

async function collectJobBoxes(job: Job): Promise<ToolBox[]> {
    const boxes: ToolBox[] = [];
    for (let f = job.startFrame; f <= job.stopFrame; f++) {
        const states: ObjectState[] = await job.annotations.get(f, false, []);
        for (const st of states) {
            if (st.shapeType !== ShapeType.CUBOID || st.outside) continue;
            if (!Array.isArray(st.points) || st.points.length < 9) continue;
            boxes.push({
                client_id: st.clientID as number,
                label: st.label?.name ?? '',
                frame: f,
                points: (st.points as number[]).slice(0, 16),
                server_id: st.serverID ?? null,
            });
            if (boxes.length >= MAX_REQUEST_BOXES) return boxes;
        }
    }
    return boxes;
}

export async function runCheckId(job: Job, mapData: WorldMapDataLike): Promise<CheckIdResult> {
    const boxes = await collectJobBoxes(job);
    const controller = new AbortController();
    const timer = window.setTimeout(() => controller.abort(), CHECK_ID_TIMEOUT_MS);

    let response: Response | null = null;
    try {
        response = await fetch(`${getAutoLabelDashboardUrl()}/api/tools/check-id`, {
            method: 'POST',
            credentials: 'same-origin',
            headers: { Accept: 'application/json', 'Content-Type': 'application/json' },
            body: JSON.stringify({ job_id: job.id, boxes, options: {} }),
            signal: controller.signal,
        });
    } catch (error) {
        if (controller.signal.aborted) {
            throw new ToolError('CheckID timed out.');
        }
        // Network failure to sidecar: fall back cleanly to local preview? No, warn user unless 404.
        throw new ToolError('Auto label service is not reachable.');
    } finally {
        window.clearTimeout(timer);
    }

    if (response.status === 404) {
        const local = computeLocalCheckId(mapData);
        return {
            ...local,
            source: 'local-preview',
            note: 'Showing client-side candidates (sidecar check-id endpoint not enabled yet).',
        };
    }

    const text = await response.text();
    let body: any = null;
    try {
        body = text ? JSON.parse(text) : null;
    } catch (_err) {
        throw new ToolError('Auto label service is not ready. Try again in a few seconds.');
    }

    if (!response.ok) {
        throw new ToolError(body?.detail ? String(body.detail) : `HTTP ${response.status}`);
    }

    const parsed = parseSidecarResponse(body);
    return {
        pairs: parsed.pairs,
        chains: parsed.chains,
        reviewed: parsed.reviewed,
        source: 'sidecar',
        note: parsed.note,
    };
}

export async function recordServerCheckIdDecision(
    jobId: number,
    aServerId: number | null | undefined,
    bServerId: number | null | undefined,
    decision: 'merged' | 'rejected' | 'dismissed' | 'reopen',
    note?: string,
): Promise<void> {
    if (typeof aServerId !== 'number' || typeof bServerId !== 'number') return;
    try {
        const res = await fetch(`${getAutoLabelDashboardUrl()}/api/tools/check-id/review`, {
            method: 'POST',
            credentials: 'same-origin',
            headers: { Accept: 'application/json', 'Content-Type': 'application/json' },
            body: JSON.stringify({
                job_id: jobId,
                a_server_id: aServerId,
                b_server_id: bServerId,
                decision,
                ...(note ? { note: note.slice(0, 500) } : {}),
            }),
        });
        if (!res.ok && res.status !== 404) {
            // eslint-disable-next-line no-console
            console.warn('CheckID review persistence failed:', res.status);
        }
    } catch (_err) {
        // Offline / restarted sidecar: localStorage decision still preserves state.
    }
}

export async function mergeCheckIdPair(
    job: Job,
    fromID: number,
    fromFrame: number,
    toID: number,
    toFrame: number,
): Promise<{ mergedClientID: number | null }> {
    const statesA: ObjectState[] = await job.annotations.get(fromFrame, false, []);
    const statesB: ObjectState[] = await job.annotations.get(toFrame, false, []);
    const stateA = statesA.find((s) => s.clientID === fromID && !s.outside);
    const stateB = statesB.find((s) => s.clientID === toID && !s.outside);

    if (!stateA) throw new Error(`Track #${fromID} was not found on frame ${fromFrame}.`);
    if (!stateB) throw new Error(`Track #${toID} was not found on frame ${toFrame}.`);
    if (stateA.lock || stateB.lock) {
        throw new Error('Cannot merge locked objects. Unlock them first.');
    }

    if (stateA.label.id !== stateB.label.id) {
        stateB.label = stateA.label;
        await stateB.save();
    }

    const existingAtA = new Set(statesA.map((s) => s.clientID));
    await job.annotations.merge([stateA, stateB]);
    await getCVATStore().dispatch(fetchAnnotationsAsync() as any);
    refreshSizeTimeline();

    const updatedAtA: ObjectState[] = await job.annotations.get(fromFrame, false, []);
    const mergedState = updatedAtA.find((s) => s.clientID !== null && !existingAtA.has(s.clientID));
    return { mergedClientID: mergedState?.clientID ?? null };
}
