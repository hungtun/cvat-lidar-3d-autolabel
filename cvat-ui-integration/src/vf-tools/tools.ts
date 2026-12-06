// Copyright (C) 2026 cvat-lidar-3d-autolabel contributors
//
// SPDX-License-Identifier: MIT

// Every tool of the Auto menu, in menu order (docs/VINFAST_TOOLS_PLAN.md). A sidecar tool is enabled when
// the sidecar lists it (GET /api/tools); a browser tool when it has an implementation in BROWSER_TOOLS.

import { ToolInfo } from './api';

export type ToolGroup = 'frame' | 'track' | 'anchors' | 'dev';
// What the tool reads: the selected box on this frame, every box of this frame, or the selected
// object on every frame where it is visible.
export type ToolScope = 'box' | 'frame' | 'track';

export interface VfTool {
    id: string;
    title: string;
    group: ToolGroup;
    scope: ToolScope;
    runsIn: 'sidecar' | 'browser';
    devOnly?: boolean;
    options?: Record<string, unknown>;
}

export const GROUP_TITLES: Record<ToolGroup, string> = {
    frame: 'This frame',
    track: 'Track',
    anchors: 'Ground anchors',
    dev: 'Developer',
};

export const TOOLS: VfTool[] = [
    { id: 'snap-frame', title: 'Snap this frame', group: 'frame', scope: 'box', runsIn: 'sidecar' },
    { id: 'snap-measure', title: 'Snap + measure size', group: 'frame', scope: 'box', runsIn: 'sidecar' },
    { id: 'snap-all', title: 'Snap every box of this frame', group: 'frame', scope: 'frame', runsIn: 'sidecar' },
    { id: 'fit-ground', title: 'Fit ground', group: 'frame', scope: 'box', runsIn: 'sidecar' },
    { id: 'align-heading', title: 'Align heading to motion', group: 'frame', scope: 'box', runsIn: 'sidecar' },
    { id: 'check-heading', title: 'Check heading', group: 'frame', scope: 'box', runsIn: 'sidecar' },
    { id: 'snap-sequence', title: 'Snap the sequence', group: 'track', scope: 'track', runsIn: 'sidecar' },
    { id: 'fit-ground-track', title: 'Fit ground on the track', group: 'track', scope: 'track', runsIn: 'sidecar' },
    { id: 'fix-flips', title: 'Fix 180° flips', group: 'track', scope: 'track', runsIn: 'sidecar' },
    {
        id: 'align-heading-track', title: 'Align heading to motion (track)', group: 'track', scope: 'track', runsIn: 'sidecar',
    },
    { id: 'sync-size', title: 'Sync size to all', group: 'track', scope: 'track', runsIn: 'browser' },
    {
        id: 'sync-size-heading',
        title: 'Apply size + heading to all',
        group: 'track',
        scope: 'track',
        runsIn: 'browser',
    },
    {
        id: 'apply-box-all',
        title: 'Apply full 3D box to all (parked)',
        group: 'track',
        scope: 'track',
        runsIn: 'browser',
    },
    { id: 'analyze-track', title: 'Analyze track', group: 'track', scope: 'track', runsIn: 'sidecar' },
    { id: 'set-anchor', title: 'Set / remove the active box as anchor', group: 'anchors', scope: 'box', runsIn: 'browser' },
    { id: 'anchor-settings', title: 'Settings', group: 'anchors', scope: 'box', runsIn: 'browser' },
    {
        id: 'raise-test', title: 'Raise box 10 cm (test)', group: 'dev', scope: 'track', runsIn: 'sidecar', devOnly: true,
    },
];

// Browser tools by id (run in host.tsx).
export const BROWSER_TOOLS: Record<string, true> = {
    'sync-size': true,
    'sync-size-heading': true,
    'apply-box-all': true,
    'set-anchor': true,
};

export const IS_DEV_BUILD = process.env.NODE_ENV === 'development';

export function toolById(id: string): VfTool | undefined {
    return TOOLS.find((tool) => tool.id === id);
}

export function isToolAvailable(tool: VfTool, sidecarTools: ToolInfo[] | null): boolean {
    if (tool.runsIn === 'browser') return Boolean(BROWSER_TOOLS[tool.id]);
    return Boolean(sidecarTools?.some((info) => info.id === tool.id));
}
