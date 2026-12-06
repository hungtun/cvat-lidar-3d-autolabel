// Copyright (C) 2026 cvat-lidar-3d-autolabel contributors
//
// SPDX-License-Identifier: MIT

// Runs a sidecar tool on the boxes the UI shows (unsaved edits included) and turns the answer into
// preview rows. For track-scope tools, manually edited frames are passed in `pinned_frames` and kept
// untouched so running a sequence tool never overwrites a frame the annotator already adjusted by hand.

import {
    Job, ObjectState, ObjectType, ShapeType,
} from 'cvat-core-wrapper';
import { getCVATStore } from 'cvat-store';
import { ToolBox, runTool } from './api';
import { anchorKey, anchorKeys } from './anchors/store';
import { getLastManualEditedFrame, getManualEditedFrames } from './edited-frames';
import { PreviewData, PreviewRow } from './preview-dialog';
import { VfTool } from './tools';

// Frames on each side whose box of the same object goes with a one-frame tool (its motion, for heading).
const MOTION_HALF_WINDOW = 2;

export function toToolBox(state: ObjectState, frame: number): ToolBox {
    return {
        client_id: state.clientID as number,
        label: state.label?.name ?? '',
        frame,
        points: (state.points as number[]).slice(0, 16),
        server_id: state.serverID ?? null,
    };
}

export function isVisibleCuboid(state: ObjectState | undefined): state is ObjectState {
    return Boolean(state && state.shapeType === ShapeType.CUBOID && !state.outside);
}

async function collectBoxes(job: Job, tool: VfTool, clientID: number, frame: number): Promise<ToolBox[]> {
    let onFrame: ObjectState[] = await job.annotations.get(frame, false, []);
    let selected = onFrame.find((state) => state.clientID === clientID);
    let anchorFrame = frame;

    // From Multi-frame mode, track-scope tools may be invoked when the player is on an absent frame.
    if (!isVisibleCuboid(selected) && tool.scope === 'track') {
        for (let f = job.startFrame; f <= job.stopFrame; f++) {
            const states: ObjectState[] = await job.annotations.get(f, false, []);
            const found = states.find((s) => s.clientID === clientID);
            if (isVisibleCuboid(found)) {
                onFrame = states;
                selected = found;
                anchorFrame = f;
                break;
            }
        }
    }

    if (!isVisibleCuboid(selected)) {
        throw new Error(`Object #${clientID} is not a visible cuboid on frame ${frame}.`);
    }
    if (tool.scope === 'frame') {
        return onFrame.filter(isVisibleCuboid).map((state) => toToolBox(state, anchorFrame));
    }
    if (tool.scope === 'box' || selected.objectType !== ObjectType.TRACK) {
        return [toToolBox(selected, anchorFrame)];
    }
    // The track on every frame where it is visible, interpolated frames included.
    const boxes: ToolBox[] = [];
    for (let f = job.startFrame; f <= job.stopFrame; f++) {
        const states: ObjectState[] = f === anchorFrame ? onFrame : await job.annotations.get(f, false, []);
        const state = states.find((s) => s.clientID === clientID);
        if (isVisibleCuboid(state)) boxes.push(toToolBox(state, f));
    }
    return boxes;
}

// What the tool reads but does not change: the other objects on the frames it works on (their points are
// not this object's), the worked-on objects on the neighbouring frames (their motion), and the ground
// anchors on those frames. `onlyAnchors` keeps the anchors with these keys (Follow mode).
async function collectContext(
    job: Job, boxes: ToolBox[], onlyAnchors?: Set<string>,
): Promise<{ context: ToolBox[]; anchors: ToolBox[] }> {
    const worked = new Set(boxes.map((box) => `${box.client_id}:${box.frame}`));
    const objects = new Set(boxes.map((box) => box.client_id));
    const boxFrames = new Set(boxes.map((box) => box.frame));
    const frames = new Set<number>(boxFrames);
    boxFrames.forEach((f) => {
        for (let d = -MOTION_HALF_WINDOW; d <= MOTION_HALF_WINDOW; d++) {
            if (f + d >= job.startFrame && f + d <= job.stopFrame) frames.add(f + d);
        }
    });
    const anchorSet = onlyAnchors ?? anchorKeys(job.id);
    const context: ToolBox[] = [];
    const anchors: ToolBox[] = [];
    for (const f of [...frames].sort((a, b) => a - b)) {
        const states: ObjectState[] = await job.annotations.get(f, false, []);
        for (const state of states) {
            if (!isVisibleCuboid(state)) continue;
            const id = state.clientID as number;
            if (worked.has(`${id}:${f}`)) continue;
            const onBoxFrame = boxFrames.has(f);
            const isAnchorBox = anchorSet.has(anchorKey(id, state.serverID ?? null));
            if (isAnchorBox && onBoxFrame) anchors.push(toToolBox(state, f));
            if (onBoxFrame || objects.has(id)) context.push(toToolBox(state, f));
        }
    }
    return { context, anchors };
}

export async function runSidecarTool(
    tool: VfTool,
    clientID: number,
    frameOverride?: number,
    run?: { boxes?: ToolBox[]; options?: Record<string, unknown>; anchors?: Set<string>; title?: string },
): Promise<PreviewData> {
    const state = getCVATStore().getState();
    const job: Job | null = state.annotation.job.instance;
    if (!job) throw new Error('No job is open.');

    const lastEdited = tool.scope === 'track' ? getLastManualEditedFrame(job.id, clientID) : null;
    const frame: number = frameOverride ?? lastEdited ?? state.annotation.player.frame.number;

    const boxes = run?.boxes ?? await collectBoxes(job, tool, clientID, frame);
    const { context, anchors } = await collectContext(job, boxes, run?.anchors);

    const pinnedFrames = tool.scope === 'track' ?
        [...getManualEditedFrames(job.id, clientID)].sort((a, b) => a - b) :
        [];
    const pinnedSet = new Set<number>(pinnedFrames);

    const extraOptions: Record<string, unknown> = {};
    if (pinnedFrames.length > 0 && tool.scope === 'track') {
        extraOptions.pinned_frames = pinnedFrames;
    }

    const response = await runTool(tool.id, {
        job_id: job.id,
        frame,
        boxes,
        context,
        anchors,
        frame_range: [job.startFrame, job.stopFrame],
        options: { ...extraOptions, ...(tool.options ?? {}), ...(run?.options ?? {}) },
    });

    const labels = new Map(boxes.map((box) => [box.client_id, box.label]));
    const proposals = new Map(response.proposals.map((p) => [`${p.client_id}:${p.frame}`, p]));
    const rows = new Map<string, PreviewRow>();
    for (const report of response.report) {
        if (typeof report.client_id !== 'number' || typeof report.frame !== 'number') continue;
        const key = `${report.client_id}:${report.frame}`;
        const isPinned = tool.scope === 'track' && report.client_id === clientID && pinnedSet.has(report.frame);
        const mergedReport = isPinned && !String(report.note ?? '').includes('manual') ?
            {
                ...report,
                note: [report.note, '★ manual reference (kept)'].filter(Boolean).join('; '),
            } :
            report;
        rows.set(key, {
            key,
            clientID: report.client_id,
            frame: report.frame,
            label: String(report.label ?? labels.get(report.client_id) ?? ''),
            proposal: isPinned ? null : (proposals.get(key) ?? null),
            defaultSelected: !isPinned,
            report: mergedReport,
        });
    }
    // A proposal the report does not describe still gets a row (unless pinned by manual edit).
    proposals.forEach((proposal, key) => {
        if (!rows.has(key)) {
            const isPinned = tool.scope === 'track' && proposal.client_id === clientID && pinnedSet.has(proposal.frame);
            rows.set(key, {
                key,
                clientID: proposal.client_id,
                frame: proposal.frame,
                label: labels.get(proposal.client_id) ?? '',
                proposal: isPinned ? null : proposal,
                defaultSelected: !isPinned,
                report: isPinned ? { note: '★ manual reference (kept)' } : null,
            });
        }
    });

    return {
        title: run?.title ?? (tool.scope === 'frame' ? `${tool.title} · frame ${frame}` : `${tool.title} · #${clientID}`),
        summary: response.summary,
        rows: [...rows.values()].sort((a, b) => a.frame - b.frame || a.clientID - b.clientID),
        elapsedMs: response.elapsed_ms,
    };
}
