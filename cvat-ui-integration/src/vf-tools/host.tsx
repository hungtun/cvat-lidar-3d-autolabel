// Copyright (C) 2026 cvat-lidar-3d-autolabel contributors
//
// SPDX-License-Identifier: MIT

// Mounted once in the 3D workspace: loads the sidecar's tool list, owns the preview dialog, and binds
// the tool shortcuts. Menus call requestTool(); the host runs the tool and shows its preview.

import React, { useCallback, useEffect, useRef, useState } from 'react';
import { useSelector } from 'react-redux';
import message from 'antd/lib/message';
import notification from 'antd/lib/notification';

import { CombinedState } from 'reducers';
import { getCVATStore } from 'cvat-store';
import GlobalHotKeys, { KeyMapItem } from 'utils/mousetrap-react';
import { subKeyMap } from 'utils/component-subkeymap';
import { ShortcutScope } from 'utils/enums';
import { registerComponentShortcuts } from 'actions/shortcuts-actions';

import { listTools, loadedTools } from './api';
import FollowBanner from './anchors/follow-banner';
import {
    anchorKey, followState, isAnchor, loadAnchors, startFollow, stopFollow, toggleAnchor, toggleFollower,
} from './anchors/store';
import { applyProposals } from './apply';
import { popLastManualEdit, recordManualFrameEdit } from './edited-frames';
import MultiFrameOverlay from './multi-frame/multi-frame-overlay';
import PreviewDialog, { PreviewData, PreviewRow } from './preview-dialog';
import { runSidecarTool, toToolBox } from './run';
import { runApplyFromReference } from './sync-size';
import { refreshSizeTimeline, useSizeTimelineSync } from './timeline/store';
import { isToolAvailable, toolById } from './tools';
import './vf-tools.scss';

export const componentShortcuts: Record<string, KeyMapItem> = {
    VF_SET_GROUND_ANCHOR: {
        name: 'Set as ground anchor',
        description: 'Use the active box as a ground anchor for the boxes around it, or stop using it',
        sequences: ['alt+b'],
        scope: ShortcutScope['3D_ANNOTATION_WORKSPACE'],
    },
    VF_FOLLOW_GROUND_ANCHOR: {
        name: 'Follow ground anchor',
        description: 'Pick the boxes that follow the active anchor; press again to fit them',
        sequences: ['alt+f'],
        scope: ShortcutScope['3D_ANNOTATION_WORKSPACE'],
    },
};

registerComponentShortcuts(componentShortcuts);

type Runner = (toolId: string, clientID: number, frameOverride?: number) => void;
let runner: Runner | null = null;

// Called by menus. Does nothing visible when the host is not mounted (not a 3D job).
export function requestTool(toolId: string, clientID: number, frameOverride?: number): void {
    if (runner) runner(toolId, clientID, frameOverride);
}

function errorText(error: unknown): string {
    return error instanceof Error ? error.message : String(error);
}

function currentJobAndStates(): { job: any; frame: number; states: any[] } | null {
    const { annotation } = getCVATStore().getState();
    const job = annotation.job.instance;
    if (!job) return null;
    return { job, frame: annotation.player.frame.number, states: annotation.annotations.states };
}

// Alt+B, or the menu: the object becomes a ground anchor, or stops being one.
function toggleAnchorOf(clientID: number): void {
    const current = currentJobAndStates();
    const state = current?.states.find((s) => s.clientID === clientID);
    if (!current || !state) return;
    const on = toggleAnchor(current.job.id, {
        clientID, serverID: state.serverID ?? null, label: state.label?.name ?? '',
    });
    message.info(on ? `#${clientID} is a ground anchor.` : `#${clientID} is no longer a ground anchor.`);
}

export default function VfToolsHost(): JSX.Element {
    const keyMap = useSelector((state: CombinedState) => state.shortcuts.keyMap);
    const job = useSelector((state: CombinedState) => state.annotation.job.instance);
    const canvasInstance = useSelector((state: CombinedState) => state.annotation.canvas.instance);
    const undoLen = useSelector((state: CombinedState) => state.annotation.annotations.history.undo.length);

    const [preview, setPreview] = useState<PreviewData | null>(null);
    // A new key per result, so the dialog starts with that result's rows selected.
    const [previewKey, setPreviewKey] = useState(0);
    const [applying, setApplying] = useState(false);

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
            // The menu shows every tool greyed out; say why once.
            notification.warning({
                message: 'Annotation tools are unavailable',
                description: errorText(error),
            });
        });
    }, []);

    const show = useCallback((title: string, work: Promise<PreviewData>) => {
        const hide = message.loading(`${title}…`, 0);
        work.then((data) => {
            setPreviewKey((key) => key + 1);
            setPreview(data);
        }).catch((error) => {
            notification.error({ message: `${title} failed`, description: errorText(error) });
        }).finally(hide);
    }, []);

    const run = useCallback<Runner>((toolId, clientID, frameOverride) => {
        const tool = toolById(toolId);
        if (!tool || !isToolAvailable(tool, loadedTools())) return;
        if (tool.id === 'set-anchor') {
            toggleAnchorOf(clientID);
            return;
        }
        if (tool.id === 'sync-size') {
            show(tool.title, runApplyFromReference(clientID, frameOverride, 'size'));
            return;
        }
        if (tool.id === 'sync-size-heading') {
            show(tool.title, runApplyFromReference(clientID, frameOverride, 'size-heading'));
            return;
        }
        if (tool.id === 'apply-box-all') {
            show(tool.title, runApplyFromReference(clientID, frameOverride, 'full-global'));
            return;
        }
        const hide = message.loading(`${tool.title}…`, 0);
        runSidecarTool(tool, clientID, frameOverride).then((data) => {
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
            setPreview(null);
            if (result.applied) {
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

    // Follow mode: a box activated while it is on joins (or leaves) the followers.
    const activated = useSelector((state: CombinedState) => state.annotation.annotations.activatedStateID);
    useEffect(() => {
        if (activated !== null && followState()) toggleFollower(activated);
    }, [activated]);

    useEffect(() => {
        // Capture phase: CVAT's own Esc handling stops the event before it bubbles up to window.
        const onKey = (event: KeyboardEvent): void => {
            if (event.key === 'Escape' && followState()) stopFollow();
        };
        window.addEventListener('keydown', onKey, true);
        return () => window.removeEventListener('keydown', onKey, true);
    }, []);

    const setAnchor = (event?: KeyboardEvent): void => {
        event?.preventDefault();
        const id = getCVATStore().getState().annotation.annotations.activatedStateID;
        if (id === null) {
            message.info('Select a box first (Alt+B makes it a ground anchor).');
            return;
        }
        toggleAnchorOf(id);
    };

    // Alt+F on an anchor starts Follow mode; Alt+F again fits the picked boxes on that anchor (Fit ground,
    // source forced to L3) and leaves.
    const followAnchor = (event?: KeyboardEvent): void => {
        event?.preventDefault();
        const current = currentJobAndStates();
        if (!current) return;
        const follow = followState();
        if (follow) {
            stopFollow();
            const tool = toolById('fit-ground');
            if (!follow.followers.length || !tool || !isToolAvailable(tool, loadedTools())) return;
            const boxes = follow.followers
                .map((id) => current.states.find((s) => s.clientID === id && !s.outside))
                .filter(Boolean)
                .map((state) => toToolBox(state, current.frame));
            if (!boxes.length) return;
            show(`Fit ground on anchor #${follow.anchor.clientID}`, runSidecarTool(tool, boxes[0].client_id, current.frame, {
                boxes,
                options: { force: 'L3' },
                anchors: new Set([follow.anchor.key]),
                title: `Fit ground on anchor #${follow.anchor.clientID} · frame ${current.frame}`,
            }));
            return;
        }
        const id = getCVATStore().getState().annotation.annotations.activatedStateID;
        const state = current.states.find((s) => s.clientID === id);
        if (!state || !isAnchor(current.job.id, state.clientID, state.serverID)) {
            const n = loadAnchors(current.job.id).length;
            message.info(n ? 'Select a ground anchor first, then press Alt+F.' : 'Make a box a ground anchor first (Alt+B).');
            return;
        }
        startFollow({
            key: anchorKey(state.clientID, state.serverID ?? null),
            clientID: state.clientID,
            serverID: state.serverID ?? null,
            label: state.label?.name ?? '',
        });
    };

    return (
        <>
            <GlobalHotKeys
                keyMap={subKeyMap(componentShortcuts, keyMap)}
                handlers={{ VF_SET_GROUND_ANCHOR: setAnchor, VF_FOLLOW_GROUND_ANCHOR: followAnchor }}
            />
            <FollowBanner />
            {preview ? (
                <PreviewDialog
                    key={previewKey}
                    data={preview}
                    applying={applying}
                    onApply={apply}
                    onCancel={() => setPreview(null)}
                />
            ) : null}
            <MultiFrameOverlay onRunTool={run} />
        </>
    );
}
