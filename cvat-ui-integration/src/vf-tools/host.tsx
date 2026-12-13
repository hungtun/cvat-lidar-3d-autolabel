// Copyright (C) 2026 cvat-lidar-3d-autolabel contributors
//
// SPDX-License-Identifier: MIT

// Mounted once in the 3D workspace: loads the sidecar's tool list and owns the preview dialog and
// Multi-frame overlay. Menus and the left sidebar call requestTool(); the host runs the tool and
// shows its preview.

import React, { useCallback, useEffect, useRef, useState } from 'react';
import { useSelector } from 'react-redux';
import message from 'antd/lib/message';
import notification from 'antd/lib/notification';

import { CombinedState } from 'reducers';
import { getCVATStore } from 'cvat-store';

import { listTools, loadedTools, ToolProposal } from './api';
import { applyProposals } from './apply';
import { fromPoints, toPoints } from './cuboid';
import { popLastManualEdit, recordManualFrameEdit } from './edited-frames';
import { flipTrackProposals } from './flip-track';
import { rotateBoxLocalAxis } from './multi-frame/edit-math';
import MultiFrameOverlay from './multi-frame/multi-frame-overlay';
import PreviewDialog, { PreviewData, PreviewRow } from './preview-dialog';
import { isVisibleCuboid, runSidecarTool } from './run';
import { runApplyFromReference } from './sync-size';
import { refreshSizeTimeline, useSizeTimelineSync } from './timeline/store';
import { isToolAvailable, toolById } from './tools';
import './vf-tools.scss';

type Runner = (toolId: string, clientID: number | null, frameOverride?: number) => void;
let runner: Runner | null = null;

// Called by menus and the left sidebar. Does nothing visible when the host is not mounted (not a 3D job).
export function requestTool(toolId: string, clientID: number | null, frameOverride?: number): void {
    if (runner) runner(toolId, clientID, frameOverride);
}

function errorText(error: unknown): string {
    return error instanceof Error ? error.message : String(error);
}

export default function VfToolsHost(): JSX.Element {
    const job = useSelector((state: CombinedState) => state.annotation.job.instance);
    const canvasInstance = useSelector((state: CombinedState) => state.annotation.canvas.instance);
    const undoLen = useSelector((state: CombinedState) => state.annotation.annotations.history.undo.length);

    const [preview, setPreview] = useState<PreviewData | null>(null);
    // A new key per result, so the dialog starts with that result's rows selected.
    const [previewKey, setPreviewKey] = useState(0);
    const [applying, setApplying] = useState(false);
    const onAppliedRef = useRef<(() => void) | null>(null);

    const prevUndoLenRef = useRef(undoLen);

    useSizeTimelineSync();

    // Pop last manual edit record whenever the user triggers Undo.
    useEffect(() => {
        if (job && undoLen < prevUndoLenRef.current) {
            popLastManualEdit(job.id);
        }
        prevUndoLenRef.current = undoLen;
    }, [job, undoLen]);

    // Track manual edits performed directly in CVAT's 3D workspace (Top/Side/Front or redraw) too.
    useEffect(() => {
        if (!job || !canvasInstance || typeof (canvasInstance as any).html !== 'function') return undefined;
        const dom = (canvasInstance as any).html()?.perspective as HTMLElement | undefined;
        if (!dom) return undefined;
        const onCanvasEdited = (event: Event): void => {
            const detail = (event as CustomEvent)?.detail;
            const cid = detail?.state?.clientID;
            if (typeof cid === 'number') {
                const frame = getCVATStore().getState().annotation.player.frame.number;
                recordManualFrameEdit(job.id, cid, frame);
            }
        };
        dom.addEventListener('canvas.edited', onCanvasEdited);
        return () => dom.removeEventListener('canvas.edited', onCanvasEdited);
    }, [job, canvasInstance]);

    useEffect(() => {
        listTools().catch((error) => {
            // The menu and sidebar show sidecar tools greyed out; say why once.
            notification.warning({
                message: 'Annotation tools are unavailable',
                description: errorText(error),
            });
        });
    }, []);

    const show = useCallback((title: string, work: Promise<PreviewData>, onApplied?: () => void) => {
        const hide = message.loading(`${title}…`, 0);
        work.then((data) => {
            onAppliedRef.current = onApplied ?? null;
            setPreviewKey((key) => key + 1);
            setPreview(data);
        }).catch((error) => {
            notification.error({ message: `${title} failed`, description: errorText(error) });
        }).finally(hide);
    }, []);

    const run = useCallback<Runner>((toolId, clientID, frameOverride) => {
        const tool = toolById(toolId);
        if (!tool || !isToolAvailable(tool, loadedTools())) return;
        if (tool.id === 'rotate-90') {
            if (clientID === null) return;
            const { annotation } = getCVATStore().getState();
            const currentJob = annotation.job.instance;
            if (!currentJob) return;
            const hide = message.loading(`${tool.title}…`, 0);
            void (async () => {
                try {
                    const proposals: ToolProposal[] = [];
                    for (let f = currentJob.startFrame; f <= currentJob.stopFrame; f++) {
                        const states = await currentJob.annotations.get(f, false, []);
                        const st = states.find((item: any) => item.clientID === clientID);
                        if (!isVisibleCuboid(st) || st.lock || !Array.isArray(st.points) || st.points.length < 9) {
                            continue;
                        }
                        const src = fromPoints(st.points as number[]);
                        const rotated = rotateBoxLocalAxis(src, 'top', Math.PI / 2, false);
                        const nextBox = { ...rotated, l: src.w, w: src.l };
                        const nextPoints = toPoints(nextBox, st.points as number[]);
                        proposals.push({ client_id: clientID, frame: f, points: nextPoints });
                    }

                    if (proposals.length === 0) {
                        throw new Error(`No visible, unlocked frames for object #${clientID} to rotate.`);
                    }

                    const res = await applyProposals(currentJob, proposals);
                    if (res.applied > 0) {
                        refreshSizeTimeline();
                        message.success(`Rotated axes +90° on ${res.applied} frame(s). Ctrl+Z undoes it.`);
                    }
                    if (res.skipped.length > 0) {
                        notification.warning({
                            message: `${res.skipped.length} box(es) not applied`,
                            description: (
                                <div className='vf-tools-lines'>
                                    {res.skipped.slice(0, 5)
                                        .map(({ proposal, reason }) => `#${proposal.client_id}, frame ${proposal.frame}: ${reason}`)
                                        .join('\n')}
                                </div>
                            ),
                        });
                    }
                } catch (error) {
                    notification.error({ message: `${tool.title} failed`, description: errorText(error) });
                } finally {
                    hide();
                }
            })();
            return;
        }
        if (tool.id === 'flip-track') {
            if (clientID === null) return;
            const { annotation } = getCVATStore().getState();
            const currentJob = annotation.job.instance;
            if (!currentJob) return;
            // No preview: the result is the same box facing the other way, and one Ctrl+Z takes it back.
            flipTrackProposals(currentJob, clientID, frameOverride ?? annotation.player.frame.number)
                .then((proposals) => applyProposals(currentJob, proposals))
                .then(({ applied, frames, skipped }) => {
                    if (applied) {
                        refreshSizeTimeline();
                        message.success(`Turned #${clientID} around on ${frames} frame(s). Ctrl+Z undoes it.`);
                    }
                    if (skipped.length) {
                        notification.warning({
                            message: `${skipped.length} frame(s) not turned`,
                            description: skipped[0].reason,
                        });
                    }
                })
                .catch((error) => {
                    notification.error({ message: `${tool.title} failed`, description: errorText(error) });
                });
            return;
        }
        if (tool.id === 'sync-size-heading') {
            if (clientID === null) return;
            show(tool.title, runApplyFromReference(clientID, frameOverride, 'size-heading'));
            return;
        }
        if (tool.id === 'apply-orientation-all') {
            if (clientID === null) return;
            show(tool.title, runApplyFromReference(clientID, frameOverride, 'orientation-global'));
            return;
        }
        if (tool.id === 'apply-box-all') {
            if (clientID === null) return;
            show(tool.title, runApplyFromReference(clientID, frameOverride, 'full-global'));
            return;
        }
        const hide = message.loading(`${tool.title}…`, 0);
        runSidecarTool(tool, clientID, frameOverride).then((data) => {
            onAppliedRef.current = null;
            setPreviewKey((key) => key + 1);
            setPreview(data);
        }).catch((error) => {
            notification.error({ message: `${tool.title} failed`, description: errorText(error) });
        }).finally(hide);
    }, [show]);

    useEffect(() => {
        runner = run;
        return () => { if (runner === run) runner = null; };
    }, [run]);

    const apply = useCallback((rows: PreviewRow[]) => {
        const currentJob = getCVATStore().getState().annotation.job.instance;
        if (!currentJob) return;
        setApplying(true);
        applyProposals(currentJob, rows.map((row) => row.proposal!)).then((result) => {
            const cb = onAppliedRef.current;
            onAppliedRef.current = null;
            setPreview(null);
            if (result.applied) {
                cb?.();
                refreshSizeTimeline();
                message.success(`Applied to ${result.applied} box(es) on ${result.frames} frame(s). Ctrl+Z undoes it.`);
            }
            if (result.skipped.length) {
                notification.warning({
                    message: `${result.skipped.length} box(es) not applied`,
                    description: (
                        <div className='vf-tools-lines'>
                            {result.skipped.slice(0, 5)
                                .map(({ proposal, reason }) => `#${proposal.client_id}, frame ${proposal.frame}: ${reason}`)
                                .join('\n')}
                        </div>
                    ),
                });
            }
        }).catch((error) => {
            notification.error({ message: 'Could not apply the result', description: errorText(error) });
        }).finally(() => setApplying(false));
    }, []);

    return (
        <>
            {preview ? (
                <PreviewDialog
                    key={previewKey}
                    data={preview}
                    applying={applying}
                    onApply={apply}
                    onCancel={() => {
                        onAppliedRef.current = null;
                        setPreview(null);
                    }}
                />
            ) : null}
            <MultiFrameOverlay onRunTool={run} onShowPreview={show} />
        </>
    );
}
