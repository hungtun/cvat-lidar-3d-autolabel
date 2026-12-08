// Copyright (C) 2026 cvat-lidar-3d-autolabel contributors
//
// SPDX-License-Identifier: MIT

// Renders keyframe highlights for the currently selected (activated) object directly onto CVAT's
// built-in player slider rail (no second timeline bar), plus a 5-frame hover popup below the slider
// for clicking an exact frame/keyframe.

import React, {
    useEffect, useMemo, useRef, useState,
} from 'react';
import { createPortal } from 'react-dom';
import { useSelector } from 'react-redux';
import { Job } from 'cvat-core-wrapper';

import { CombinedState } from 'reducers';
import { ExportedCollectionLike } from '../limits';
import './timeline.scss';

interface Props {
    startFrame: number;
    stopFrame: number;
    frameNumber: number;
    onSelectFrame(frame: number): void;
}

interface KeyframeOverlayData {
    clientID: number;
    keyframes: number[];
    keyframeSet: Set<number>;
    visibleSpans: [number, number][];
}

interface HoverPopupState {
    hoverFrame: number;
    anchorX: number;
    anchorBottom: number;
}

const POPUP_FRAME_COUNT = 5;

function extractObjectKeyframes(
    exported: ExportedCollectionLike,
    clientID: number,
    startFrame: number,
    stopFrame: number,
): KeyframeOverlayData {
    const keyframeSet = new Set<number>();
    const visibleSpans: [number, number][] = [];

    const track = (exported.tracks || []).find((t) => t.clientID === clientID);
    if (track && Array.isArray(track.shapes) && track.shapes.length) {
        const sorted = track.shapes
            .slice()
            .sort((a, b) => Number(a.frame ?? 0) - Number(b.frame ?? 0));

        for (let i = 0; i < sorted.length; i++) {
            const cur = sorted[i];
            const f = Math.trunc(Number(cur.frame ?? startFrame));
            if (cur.outside) continue;
            if (f >= startFrame && f <= stopFrame) {
                keyframeSet.add(f);
            }
            const spanStart = Math.max(startFrame, f);
            const next = sorted[i + 1];
            const spanEnd = next ?
                Math.min(stopFrame, Math.trunc(Number(next.frame ?? stopFrame)) - 1) :
                stopFrame;
            if (spanStart <= spanEnd) {
                if (visibleSpans.length && spanStart <= visibleSpans[visibleSpans.length - 1][1] + 1) {
                    visibleSpans[visibleSpans.length - 1][1] = Math.max(
                        visibleSpans[visibleSpans.length - 1][1],
                        spanEnd,
                    );
                } else {
                    visibleSpans.push([spanStart, spanEnd]);
                }
            }
        }
    }

    for (const shape of exported.shapes || []) {
        if (shape.clientID !== clientID || shape.outside) continue;
        const f = Math.trunc(Number(shape.frame ?? startFrame));
        if (f >= startFrame && f <= stopFrame) {
            keyframeSet.add(f);
            visibleSpans.push([f, f]);
        }
    }

    return {
        clientID,
        keyframes: Array.from(keyframeSet).sort((a, b) => a - b),
        keyframeSet,
        visibleSpans,
    };
}

function isInSpans(frame: number, spans: [number, number][]): boolean {
    for (const [from, to] of spans) {
        if (frame >= from && frame <= to) return true;
    }
    return false;
}

export function VfKeyframeTimeline(props: Props): JSX.Element {
    const {
        startFrame, stopFrame, frameNumber, onSelectFrame,
    } = props;
    const job: Job | null | undefined = useSelector((state: CombinedState) => state.annotation.job.instance);
    const initialized = useSelector((state: CombinedState) => state.annotation.annotations.initialized);
    const activatedStateID = useSelector((state: CombinedState) => state.annotation.annotations.activatedStateID);
    const states = useSelector((state: CombinedState) => state.annotation.annotations.states);
    const undoLen = useSelector((state: CombinedState) => state.annotation.annotations.history.undo.length);
    const redoLen = useSelector((state: CombinedState) => state.annotation.annotations.history.redo.length);

    const svgRef = useRef<SVGSVGElement>(null);
    const closeTimerRef = useRef<number | null>(null);
    const [data, setData] = useState<KeyframeOverlayData | null>(null);
    const [hover, setHover] = useState<HoverPopupState | null>(null);

    useEffect(() => {
        if (!job || !initialized || activatedStateID === null || stopFrame < startFrame) {
            setData(null);
            return undefined;
        }
        let cancelled = false;
        (job.annotations.export() as Promise<ExportedCollectionLike>).then((exported) => {
            if (cancelled) return;
            setData(extractObjectKeyframes(exported, activatedStateID, startFrame, stopFrame));
        }).catch(() => {
            if (!cancelled) setData(null);
        });
        return () => { cancelled = true; };
    }, [job, initialized, activatedStateID, states, undoLen, redoLen, startFrame, stopFrame]);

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
        }, 160);
    };

    useEffect(() => () => {
        cancelClose();
    }, []);

    // Attach hover listeners to the parent <Col> wrapping CVAT's built-in <Slider> so dragging/clicking
    // the slider works natively while hovering opens the 5-frame picker directly underneath.
    useEffect(() => {
        const container = svgRef.current?.parentElement;
        if (!container || stopFrame < startFrame) return undefined;

        const frameFromClientX = (clientX: number): number => {
            const sliderEl = (container.querySelector('.cvat-player-slider') as HTMLElement | null) ?? container;
            const rect = sliderEl.getBoundingClientRect();
            const ratio = Math.min(1, Math.max(0, (clientX - rect.left) / Math.max(1, rect.width)));
            const span = Math.max(0, stopFrame - startFrame);
            return Math.min(stopFrame, Math.max(startFrame, startFrame + Math.round(ratio * span)));
        };

        const onMouseMove = (event: MouseEvent): void => {
            if (event.buttons !== 0) {
                setHover(null);
                return;
            }
            cancelClose();
            const sliderEl = (container.querySelector('.cvat-player-slider') as HTMLElement | null) ?? container;
            const rect = sliderEl.getBoundingClientRect();
            setHover({
                hoverFrame: frameFromClientX(event.clientX),
                anchorX: Math.min(window.innerWidth - 150, Math.max(150, event.clientX)),
                anchorBottom: rect.bottom + 8,
            });
        };

        const onMouseEnter = (): void => {
            cancelClose();
        };

        const onMouseLeave = (): void => {
            scheduleClose();
        };

        container.addEventListener('mousemove', onMouseMove);
        container.addEventListener('mouseenter', onMouseEnter);
        container.addEventListener('mouseleave', onMouseLeave);
        return () => {
            container.removeEventListener('mousemove', onMouseMove);
            container.removeEventListener('mouseenter', onMouseEnter);
            container.removeEventListener('mouseleave', onMouseLeave);
        };
    }, [startFrame, stopFrame]);

    const popupFrames = useMemo(() => {
        if (!hover || stopFrame < startFrame) return [];
        const total = stopFrame - startFrame + 1;
        const count = Math.min(POPUP_FRAME_COUNT, total);
        const half = Math.floor(count / 2);
        let from = hover.hoverFrame - half;
        let to = from + count - 1;
        if (from < startFrame) {
            from = startFrame;
            to = from + count - 1;
        }
        if (to > stopFrame) {
            to = stopFrame;
            from = Math.max(startFrame, to - count + 1);
        }
        const list: number[] = [];
        for (let f = from; f <= to; f++) list.push(f);
        return list;
    }, [hover, startFrame, stopFrame]);

    const span = Math.max(1, stopFrame - startFrame);
    const step = 1000 / span;
    const tickW = stopFrame === startFrame ? 1000 : Math.min(26, Math.max(5, step * 0.72));
    const frameX = (f: number): number => (stopFrame === startFrame ? 500 : ((f - startFrame) / span) * 1000);

    const frameStatus = (f: number): 'keyframe' | 'interp' | 'none' => {
        if (!data) return 'none';
        if (data.keyframeSet.has(f)) return 'keyframe';
        if (isInSpans(f, data.visibleSpans)) return 'interp';
        return 'none';
    };

    const hoveredStatus = hover ? frameStatus(hover.hoverFrame) : 'none';

    return (
        <>
            <svg
                ref={svgRef}
                className='vf-keyframe-timeline-overlay'
                viewBox='0 0 1000 8'
                preserveAspectRatio='none'
                xmlns='http://www.w3.org/2000/svg'
                aria-hidden='true'
            >
                {data && data.visibleSpans.map(([from, to]) => {
                    const x1 = Math.max(0, frameX(from) - tickW / 2);
                    const x2 = Math.min(1000, frameX(to) + tickW / 2);
                    return (
                        <rect
                            key={`span-${from}-${to}`}
                            className='vf-keyframe-timeline-span'
                            x={x1}
                            y={0}
                            width={Math.max(tickW, x2 - x1)}
                            height={8}
                            rx={2}
                        />
                    );
                })}
                {data && data.keyframes.map((f) => {
                    const cx = frameX(f);
                    const x = Math.max(0, Math.min(1000 - tickW, cx - tickW / 2));
                    return (
                        <rect
                            key={`kf-${f}`}
                            className='vf-keyframe-timeline-tick'
                            x={x}
                            y={0}
                            width={tickW}
                            height={8}
                            rx={1.5}
                        />
                    );
                })}
            </svg>
            {hover && popupFrames.length > 0 && createPortal((
                <div
                    className='vf-timeline-popup'
                    style={{ left: hover.anchorX, top: hover.anchorBottom }}
                    onMouseEnter={cancelClose}
                    onMouseLeave={scheduleClose}
                >
                    <div className='vf-timeline-popup-grid'>
                        {popupFrames.map((f) => {
                            const status = frameStatus(f);
                            const cls = [
                                'vf-timeline-popup-cell',
                                `vf-timeline-kf-${status}`,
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
                        {data ? (
                            hoveredStatus === 'keyframe' ? (
                                <span className='vf-timeline-popup-kf'>{`★ Keyframe (#${data.clientID})`}</span>
                            ) : hoveredStatus === 'interp' ? (
                                <span className='vf-timeline-popup-interp'>{`Interpolated (#${data.clientID})`}</span>
                            ) : (
                                <span className='vf-timeline-popup-none'>{`Not on frame (#${data.clientID})`}</span>
                            )
                        ) : (
                            <span className='vf-timeline-popup-none'>Select a box to highlight keyframes</span>
                        )}
                    </div>
                </div>
            ), document.body)}
        </>
    );
}
