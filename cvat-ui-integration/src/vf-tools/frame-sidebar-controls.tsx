// Copyright (C) 2026 cvat-lidar-3d-autolabel contributors
//
// SPDX-License-Identifier: MIT

// Single-frame VF tools mounted on the 3D main workspace left sidebar:
//   - Snap this frame (selected box)
//   - Snap every box of this frame
//   - Fit ground (selected box)
//   - Fit ground every box of this frame
//   - Align heading to motion (selected box)
//   - Flip the whole track 180° (selected object, every frame)

import React from 'react';
import { useSelector } from 'react-redux';
import Icon from '@ant-design/icons';

import CVATTooltip from 'components/common/cvat-tooltip';
import { ShapeType } from 'cvat-core-wrapper';
import { CombinedState } from 'reducers';
import { useLoadedTools } from './api';
import { requestTool } from './host';
import { isToolAvailable, toolById } from './tools';

const SnapBoxSvg = (): JSX.Element => (
    <svg viewBox='0 0 24 24' fill='none' stroke='currentColor' strokeWidth='1.8' strokeLinecap='round' strokeLinejoin='round'>
        <path d='M4 8V5a1 1 0 0 1 1-1h3' />
        <path d='M20 8V5a1 1 0 0 0-1-1h-3' />
        <path d='M4 16v3a1 1 0 0 0 1 1h3' />
        <path d='M20 16v3a1 1 0 0 1-1 1h-3' />
        <rect x='8' y='8' width='8' height='8' rx='1' />
        <circle cx='12' cy='12' r='1.2' fill='currentColor' stroke='none' />
    </svg>
);

const SnapAllSvg = (): JSX.Element => (
    <svg viewBox='0 0 24 24' fill='none' stroke='currentColor' strokeWidth='1.8' strokeLinecap='round' strokeLinejoin='round'>
        <path d='M3 7V4h3' />
        <path d='M21 7V4h-3' />
        <path d='M3 17v3h3' />
        <path d='M21 17v3h-3' />
        <rect x='6.5' y='6.5' width='4.5' height='4.5' rx='0.7' />
        <rect x='13' y='6.5' width='4.5' height='4.5' rx='0.7' />
        <rect x='6.5' y='13' width='4.5' height='4.5' rx='0.7' />
        <rect x='13' y='13' width='4.5' height='4.5' rx='0.7' />
    </svg>
);

const FitGroundBoxSvg = (): JSX.Element => (
    <svg viewBox='0 0 24 24' fill='none' stroke='currentColor' strokeWidth='1.8' strokeLinecap='round' strokeLinejoin='round'>
        <rect x='7' y='4' width='10' height='7' rx='1' />
        <path d='M12 11v5' />
        <path d='M9.5 14l2.5 2.5 2.5-2.5' />
        <path d='M3 19.5h18' />
    </svg>
);

const FitGroundAllSvg = (): JSX.Element => (
    <svg viewBox='0 0 24 24' fill='none' stroke='currentColor' strokeWidth='1.8' strokeLinecap='round' strokeLinejoin='round'>
        <rect x='4' y='5' width='6.5' height='5.5' rx='0.8' />
        <rect x='13.5' y='5' width='6.5' height='5.5' rx='0.8' />
        <path d='M7.25 10.5v5' />
        <path d='M5.5 14l1.75 1.8L9 14' />
        <path d='M16.75 10.5v5' />
        <path d='M15 14l1.75 1.8L18.5 14' />
        <path d='M3 19.5h18' />
    </svg>
);

const AlignHeadingSvg = (): JSX.Element => (
    <svg viewBox='0 0 24 24' fill='none' stroke='currentColor' strokeWidth='1.8' strokeLinecap='round' strokeLinejoin='round'>
        <rect x='4' y='7.5' width='10' height='9' rx='1.2' />
        <path d='M10 12h10' />
        <path d='M16.5 8.5L20 12l-3.5 3.5' />
    </svg>
);

const Rotate90Svg = (): JSX.Element => (
    <svg viewBox='0 0 24 24' fill='none' stroke='currentColor' strokeWidth='1.8' strokeLinecap='round' strokeLinejoin='round'>
        <path d='M19.5 11.5A7.5 7.5 0 1 1 12 4a7.4 7.4 0 0 1 5.3 2.2L20 9' />
        <path d='M20 4.5V9h-4.5' />
        <text
            x='12'
            y='14.5'
            textAnchor='middle'
            fill='currentColor'
            stroke='none'
            fontSize='7.2'
            fontWeight='700'
            fontFamily='system-ui, sans-serif'
        >
            90°
        </text>
    </svg>
);

const FlipTrackSvg = (): JSX.Element => (
    <svg viewBox='0 0 24 24' fill='none' stroke='currentColor' strokeWidth='1.8' strokeLinecap='round' strokeLinejoin='round'>
        <path d='M4 8.5h14' />
        <path d='M14.5 5L18 8.5 14.5 12' />
        <path d='M20 15.5H6' />
        <path d='M9.5 12L6 15.5 9.5 19' />
    </svg>
);

interface SidebarEntry {
    id: string;
    label: string;
    icon: () => JSX.Element;
}

const SIDEBAR_ENTRIES: SidebarEntry[] = [
    { id: 'snap-frame', label: 'Snap this frame (selected box · keep size)', icon: SnapBoxSvg },
    { id: 'snap-all', label: 'Snap every box of this frame', icon: SnapAllSvg },
    { id: 'fit-ground', label: 'Fit ground (selected box · Z + pitch/roll)', icon: FitGroundBoxSvg },
    { id: 'fit-ground-all', label: 'Fit ground every box of this frame', icon: FitGroundAllSvg },
    { id: 'align-heading', label: 'Align heading to motion (selected box)', icon: AlignHeadingSvg },
    { id: 'rotate-90', label: 'Rotate axes +90° (keep box · click twice for 180°)', icon: Rotate90Svg },
    { id: 'flip-track', label: 'Flip the whole track 180° (front ↔ back, every frame)', icon: FlipTrackSvg },
];

export default function VfFrameSidebarControls(): JSX.Element {
    const sidecarTools = useLoadedTools();
    const activatedStateID = useSelector((s: CombinedState) => s.annotation.annotations.activatedStateID);
    const states = useSelector((s: CombinedState) => s.annotation.annotations.states);

    const visibleUnlocked = states.filter(
        (st) => st.shapeType === ShapeType.CUBOID && !st.outside && !st.lock,
    );
    const activeState = activatedStateID !== null ?
        states.find((st) => st.clientID === activatedStateID && st.shapeType === ShapeType.CUBOID && !st.outside) :
        undefined;

    return (
        <>
            <hr />
            {SIDEBAR_ENTRIES.map((entry) => {
                const tool = toolById(entry.id);
                if (!tool) return null;

                let reason = '';
                if (!isToolAvailable(tool, sidecarTools)) {
                    reason = sidecarTools === null ? 'Loading annotation tools…' : 'Tool unavailable';
                } else if (tool.scope !== 'frame') {
                    if (!activeState) {
                        reason = 'Select a 3D cuboid first';
                    } else if (activeState.lock) {
                        reason = 'The selected cuboid is locked';
                    }
                } else if (visibleUnlocked.length === 0) {
                    reason = 'No unlocked 3D cuboids on this frame';
                }

                const disabled = Boolean(reason);
                const tooltip = reason ? `${entry.label} — ${reason}` : entry.label;
                const className = disabled ?
                    `cvat-vf-frame-control cvat-vf-${entry.id}-control cvat-disabled-canvas-control` :
                    `cvat-vf-frame-control cvat-vf-${entry.id}-control`;

                return (
                    <CVATTooltip key={entry.id} title={tooltip} placement='right'>
                        <Icon
                            className={className}
                            component={entry.icon}
                            onClick={() => {
                                if (disabled) return;
                                requestTool(
                                    tool.id,
                                    tool.scope === 'frame' ? null : (activeState?.clientID ?? null),
                                );
                            }}
                        />
                    </CVATTooltip>
                );
            })}
        </>
    );
}
