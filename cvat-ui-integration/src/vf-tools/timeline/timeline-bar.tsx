// Copyright (C) 2026 cvat-lidar-3d-autolabel contributors
//
// SPDX-License-Identifier: MIT

// Thin coloured bar directly under the CVAT player slider + hover frame-grid popup.

import React, {
    useCallback, useEffect, useMemo, useRef, useState,
} from 'react';
import { createPortal } from 'react-dom';
import { useSelector } from 'react-redux';
import { DimensionType } from 'cvat-core-wrapper';

import { CombinedState } from 'reducers';
import { useSizeTimeline } from './store';
import './timeline.scss';

interface Props {
    startFrame: number;
    stopFrame: number;
    frameNumber: number;
    onSelectFrame(frame: number): void;
}

interface HoverPopupState {
    hoverFrame: number;
    anchorX: number;
    anchorBottom: number;
}

const WINDOW_RADIUS = 6; // 13 frame cells centered on hovered frame

export function VfTimelineBar(props: Props): JSX.Element | null {
    const {
        startFrame, stopFrame, frameNumber, onSelectFrame,
    } = props;
    const job = useSelector((state: CombinedState) => state.annotation.job.instance);
    const { report } = useSizeTimeline();

    const barRef = useRef<HTMLDivElement>(null);
    const canvasRef = useRef<HTMLCanvasElement>(null);
    const closeTimerRef = useRef<number | null>(null);
    const [hover, setHover] = useState<HoverPopupState | null>(null);

    const is3D = Boolean(job && job.dimension === DimensionType.DIMENSION_3D && stopFrame >= startFrame);
    const totalFrames = Math.max(1, stopFrame - startFrame + 1);

    const drawBar = useCallback(() => {
        const canvas = canvasRef.current;
        if (!canvas || !is3D) return;
        const rect = canvas.getBoundingClientRect();
        const width = Math.max(1, Math.round(rect.width));
        const height = Math.max(1, Math.round(rect.height));
        const dpr = Math.min(2, window.devicePixelRatio || 1);
        if (canvas.width !== Math.round(width * dpr) || canvas.height !== Math.round(height * dpr)) {
            canvas.width = Math.round(width * dpr);
            canvas.height = Math.round(height * dpr);
        }
        const ctx = canvas.getContext('2d');
        if (!ctx) return;
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        ctx.clearRect(0, 0, width, height);

        const segW = width / totalFrames;
        const drawW = Math.max(1.5, segW);
        for (let frame = startFrame; frame <= stopFrame; frame++) {
            const summary = report.frames.get(frame);
            if (!summary || summary.severity === 'ok') continue;
            ctx.fillStyle = summary.severity === 'error' ? '#ff4d4f' : '#fa8c16';
            const x = ((frame - startFrame) / totalFrames) * width;
            ctx.fillRect(x, 0, drawW, height);
        }

        // Subtle marker for the current frame.
        const curX = ((frameNumber - startFrame + 0.5) / totalFrames) * width;
        ctx.fillStyle = 'rgba(250, 219, 20, 0.9)';
        ctx.fillRect(Math.max(0, Math.min(width - 2, curX - 1)), 0, 2, height);
    }, [is3D, report, startFrame, stopFrame, totalFrames, frameNumber]);

    useEffect(() => {
        drawBar();
    }, [drawBar]);

    useEffect(() => {
        const node = barRef.current;
        if (!node || !is3D) return undefined;
        const observer = new ResizeObserver(() => drawBar());
        observer.observe(node);
        return () => observer.disconnect();
    }, [drawBar, is3D]);

    useEffect(() => () => {
        if (closeTimerRef.current !== null) {
            window.clearTimeout(closeTimerRef.current);
        }
    }, []);

    const cancelClose = (): void => {
        if (closeTimerRef.current !== null) {
            window.clearTimeout(closeTimerRef.current);
            closeTimerRef.current = null;
        }
    };

    const scheduleClose = (): void => {
        cancelClose();
        closeTimerRef.current = window.setTimeout(() => {
            closeTimerRef.current = null;
            setHover(null);
        }, 140);
    };

    const frameFromClientX = (clientX: number): number => {
        const node = barRef.current;
        if (!node) return startFrame;
        const rect = node.getBoundingClientRect();
        const ratio = Math.min(1, Math.max(0, (clientX - rect.left) / Math.max(1, rect.width)));
        const idx = Math.min(totalFrames - 1, Math.floor(ratio * totalFrames));
        return startFrame + idx;
    };

    const handleMouseMove = (event: React.MouseEvent<HTMLDivElement>): void => {
        cancelClose();
        const node = barRef.current;
        if (!node) return;
        const rect = node.getBoundingClientRect();
        setHover({
            hoverFrame: frameFromClientX(event.clientX),
            anchorX: Math.min(window.innerWidth - 220, Math.max(220, event.clientX)),
            anchorBottom: rect.bottom + 6,
        });
    };

    const handleClick = (event: React.MouseEvent<HTMLDivElement>): void => {
        onSelectFrame(frameFromClientX(event.clientX));
    };

    const popupFrames = useMemo(() => {
        if (!hover) return [];
        const list: number[] = [];
        const from = Math.max(startFrame, hover.hoverFrame - WINDOW_RADIUS);
        const to = Math.min(stopFrame, hover.hoverFrame + WINDOW_RADIUS);
        for (let f = from; f <= to; f++) list.push(f);
        return list;
    }, [hover, startFrame, stopFrame]);

    if (!is3D) return null;

    const hoveredSummary = hover ? report.frames.get(hover.hoverFrame) : undefined;

    return (
        <div
            ref={barRef}
            className='vf-timeline-bar'
            role='presentation'
            onMouseMove={handleMouseMove}
            onMouseEnter={cancelClose}
            onMouseLeave={scheduleClose}
            onClick={handleClick}
        >
            <canvas ref={canvasRef} className='vf-timeline-bar-canvas' />
            {hover && createPortal((
                <div
                    className='vf-timeline-popup'
                    style={{ left: hover.anchorX, top: hover.anchorBottom }}
                    onMouseEnter={cancelClose}
                    onMouseLeave={scheduleClose}
                >
                    <div className='vf-timeline-popup-grid'>
                        {popupFrames.map((f) => {
                            const s = report.frames.get(f);
                            const sev = s?.severity ?? 'ok';
                            const cls = [
                                'vf-timeline-popup-cell',
                                `vf-timeline-sev-${sev}`,
                                f === frameNumber ? 'is-current' : '',
                                f === hover.hoverFrame ? 'is-hovered' : '',
                            ].filter(Boolean).join(' ');
                            return (
                                <button
                                    key={f}
                                    type='button'
                                    className={cls}
                                    onClick={(e) => {
                                        e.stopPropagation();
                                        onSelectFrame(f);
                                    }}
                                >
                                    {f}
                                </button>
                            );
                        })}
                    </div>
                    <div className='vf-timeline-popup-detail'>
                        <span className='vf-timeline-popup-frame'>{`F#${hover.hoverFrame}`}</span>
                        {hoveredSummary && hoveredSummary.issues.length > 0 ? (
                            <span className='vf-timeline-popup-issues'>
                                {hoveredSummary.issues.slice(0, 2)
                                    .map((issue) => `#${issue.clientID} ${issue.label}: ${issue.reason}`)
                                    .join(' · ')}
                                {hoveredSummary.issues.length > 2 ? ` (+${hoveredSummary.issues.length - 2})` : ''}
                            </span>
                        ) : (
                            <span className='vf-timeline-popup-ok'>Within size limits</span>
                        )}
                    </div>
                </div>
            ), document.body)}
        </div>
    );
}
