// Copyright (C) 2026 cvat-lidar-3d-autolabel contributors
//
// SPDX-License-Identifier: MIT

// Every VF 3D annotation tool:
// - `frame`: shown on the 3D main workspace left sidebar (single-frame tools).
// - `track`: shown in the Auto / Auto Tools menu (whole-track sidecar tools).
// - `apply`: browser-side Multi-frame "Apply F# to all" propagation tools.
// - `dev`: development-only test tools.

import { ToolInfo } from './api';

export type ToolGroup = 'frame' | 'track' | 'apply' | 'dev';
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
    multiFrameOnly?: boolean;
    options?: Record<string, unknown>;
}

export const GROUP_TITLES: Record<ToolGroup, string> = {
    frame: 'This frame',
    track: 'Track',
    apply: 'Apply to all',
    dev: 'Developer',
};

export const TOOLS: VfTool[] = [
    // Left sidebar (3D main workspace — single frame)
    { id: 'snap-frame', title: 'Snap this frame', group: 'frame', scope: 'box', runsIn: 'sidecar' },
    { id: 'snap-all', title: 'Snap every box of this frame', group: 'frame', scope: 'frame', runsIn: 'sidecar' },
    { id: 'fit-ground', title: 'Fit ground', group: 'frame', scope: 'box', runsIn: 'sidecar' },
    {
        id: 'fit-ground-all',
        title: 'Fit ground every box of this frame',
        group: 'frame',
        scope: 'frame',
        runsIn: 'sidecar',
    },
    { id: 'align-heading', title: 'Align heading to motion', group: 'frame', scope: 'box', runsIn: 'sidecar' },

    // Auto menu (Track tools)
    { id: 'snap-sequence', title: 'Snap the sequence', group: 'track', scope: 'track', runsIn: 'sidecar' },
    { id: 'fit-ground-track', title: 'Fit ground on the track', group: 'track', scope: 'track', runsIn: 'sidecar' },
    { id: 'flip-track', title: 'Flip the whole track 180°', group: 'track', scope: 'track', runsIn: 'browser' },
    { id: 'fix-flips', title: 'Fix 180° flips (single frames)', group: 'track', scope: 'track', runsIn: 'sidecar' },
    {
        id: 'align-heading-track',
        title: 'Align heading to motion (track)',
        group: 'track',
        scope: 'track',
        runsIn: 'sidecar',
    },
    { id: 'analyze-track', title: 'Analyze track', group: 'track', scope: 'track', runsIn: 'sidecar' },
    {
        id: 'rotate-90',
        title: 'Rotate axes +90° (keep box)',
        group: 'track',
        scope: 'track',
        runsIn: 'browser',
        multiFrameOnly: true,
    },

    // Multi-frame "Apply F# to all" browser tools
    {
        id: 'sync-size-heading',
        title: 'Apply size + heading to all',
        group: 'apply',
        scope: 'track',
        runsIn: 'browser',
    },
    {
        id: 'apply-orientation-all',
        title: 'Apply orientation (yaw/pitch/roll) to all',
        group: 'apply',
        scope: 'track',
        runsIn: 'browser',
    },
    {
        id: 'apply-box-all',
        title: 'Apply full 3D box to all (parked)',
        group: 'apply',
        scope: 'track',
        runsIn: 'browser',
    },

    // Dev only
    {
        id: 'raise-test',
        title: 'Raise box 10 cm (test)',
        group: 'dev',
        scope: 'track',
        runsIn: 'sidecar',
        devOnly: true,
    },
];

// Browser tools by id (run in host.tsx).
export const BROWSER_TOOLS: Record<string, true> = {
    'rotate-90': true,
    'flip-track': true,
    'sync-size-heading': true,
    'apply-orientation-all': true,
    'apply-box-all': true,
};

export const IS_DEV_BUILD = process.env.NODE_ENV === 'development';

export function toolById(id: string): VfTool | undefined {
    return TOOLS.find((tool) => tool.id === id);
}

export function isToolAvailable(tool: VfTool, sidecarTools: ToolInfo[] | null): boolean {
    if (tool.runsIn === 'browser') return Boolean(BROWSER_TOOLS[tool.id]);
    return Boolean(sidecarTools?.some((info) => info.id === tool.id));
}
