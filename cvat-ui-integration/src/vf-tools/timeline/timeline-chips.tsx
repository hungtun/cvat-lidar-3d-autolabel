// Copyright (C) 2026 cvat-lidar-3d-autolabel contributors
//
// SPDX-License-Identifier: MIT

// Size:N and Warning over size:N chips shown next to the frame input; clicking jumps to the next
// matching frame.

import React from 'react';
import { useSelector } from 'react-redux';
import { DimensionType } from 'cvat-core-wrapper';

import CVATTooltip from 'components/common/cvat-tooltip';
import { CombinedState } from 'reducers';
import { useSizeTimeline } from './store';
import './timeline.scss';

interface Props {
    frameNumber: number;
    onSelectFrame(frame: number): void;
}

function nextFrameIn(frames: number[], currentFrame: number): number | null {
    if (!frames.length) return null;
    const next = frames.find((f) => f > currentFrame);
    return next !== undefined ? next : frames[0];
}

export function VfTimelineChips(props: Props): JSX.Element | null {
    const { frameNumber, onSelectFrame } = props;
    const job = useSelector((state: CombinedState) => state.annotation.job.instance);
    const { report, error } = useSizeTimeline();

    if (!job || job.dimension !== DimensionType.DIMENSION_3D) {
        return null;
    }

    const sizeCount = report.errorFrames.length;
    const warningCount = report.warningFrames.length;

    const jumpToNextError = (): void => {
        const target = nextFrameIn(report.errorFrames, frameNumber);
        if (target !== null) onSelectFrame(target);
    };

    const jumpToNextWarning = (): void => {
        const target = nextFrameIn(report.warningFrames, frameNumber);
        if (target !== null) onSelectFrame(target);
    };

    const errorTitle = error ?
        `Size limits unavailable: ${error}` :
        (sizeCount > 0 ?
            `${sizeCount} frame(s) outside class size limits or inconsistent along track. Click to jump to next.` :
            'All boxes are within class size limits');

    const warningTitle = `${warningCount} frame(s) in slack margin or deviating > 3% from track median. Click to jump to next.`;

    return (
        <div className='vf-timeline-chips'>
            <CVATTooltip title={errorTitle}>
                <button
                    type='button'
                    disabled={sizeCount === 0}
                    className={`vf-timeline-chip ${sizeCount > 0 ? 'vf-timeline-chip-error' : 'vf-timeline-chip-ok'}`}
                    aria-label={`Size:${sizeCount}`}
                    onClick={jumpToNextError}
                >
                    <span>{`Size:${sizeCount}`}</span>
                </button>
            </CVATTooltip>
            {warningCount > 0 && (
                <CVATTooltip title={warningTitle}>
                    <button
                        type='button'
                        className='vf-timeline-chip vf-timeline-chip-warning'
                        aria-label={`Warning over size:${warningCount}`}
                        onClick={jumpToNextWarning}
                    >
                        <span className='vf-timeline-chip-full'>{`Warning over size:${warningCount}`}</span>
                        <span className='vf-timeline-chip-short'>{`Warn:${warningCount}`}</span>
                    </button>
                </CVATTooltip>
            )}
        </div>
    );
}
