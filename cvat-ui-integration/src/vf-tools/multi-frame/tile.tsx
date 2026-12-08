// Copyright (C) 2026 cvat-lidar-3d-autolabel contributors
//
// SPDX-License-Identifier: MIT

// One frame tile inside Multi-frame mode. Renders CVAT-style Top / Side / Front orthographic views
// with 4-corner resize (#ff2d2d), 3-axis rotation (#33b864: yaw/pitch/roll), 1-axis edge resize,
// 2D plane translation, per-subview wheel zoom, background/right/middle-drag pan, and dblclick fit.

import React, {
    useCallback, useEffect, useRef, useState,
} from 'react';
import {
    CompressOutlined,
    ExpandOutlined,
    ExportOutlined,
    LockOutlined,
    PushpinFilled,
} from '@ant-design/icons';
import CVATTooltip from 'components/common/cvat-tooltip';
import { Cuboid, fromPoints, toPoints } from '../cuboid';
import { ObjectFrameSizeStatus } from '../limits';
import { FrameCloud } from '../pcd';
import {
    adaptiveWheelZoom,
    applyHandleDrag,
    buildDragViewBoxes,
    computeTileLayout,
    controlPointRadiusPx,
    cursorForHandle,
    EditHandle,
    extractLocalRotationDelta,
    formatDragHud,
    handlesEqual,
    hitTestTile,
    OrthoView,
    projectBoxInView,
    TileLayout,
    viewAtPoint,
    ViewBoxes,
    ViewPanState,
    ViewZoomState,
    wrapAngle,
} from './edit-math';
import { Cvat3DViewAppearance, renderThreeViewTile } from './render2d';

export type TileEditMeta =
    | { kind: 'rotate'; view: OrthoView; deltaRad: number }
    | { kind: 'resize' | 'move'; view: OrthoView };

export interface TileBoxState {
    points: number[];
    color: string;
    keyframe: boolean;
    locked: boolean;
    occluded: boolean;
    pinned: boolean;
}

interface Props {
    frame: number;
    state: TileBoxState | null;
    cloud: FrameCloud | null;
    loadingCloud: boolean;
    isCurrent: boolean;
    isEdited?: boolean;
    expanded?: boolean;
    sizeStatus: ObjectFrameSizeStatus;
    zooms: ViewZoomState;
    resetNonce: number;
    appearance: Cvat3DViewAppearance;
    onZoomChange(view: OrthoView, nextZoom: number): void;
    onToggleExpand?(frame: number): void;
    onSelect(frame: number): void;
    onOpenFrame(frame: number): void;
    onEditCommit(frame: number, newPoints: number[], meta?: TileEditMeta): void;
}

type ActiveAction =
    | { kind: 'edit'; handle: EditHandle }
    | { kind: 'pan'; view: OrthoView };

interface DragSession {
    pointerId: number;
    button: number;
    action: ActiveAction;
    startBox: Cuboid;
    layout: TileLayout;
    startPx: number;
    startPy: number;
    startPanU: number;
    startPanV: number;
    rotCx: number;
    rotCy: number;
    prevScreenAngle: number;
    accumRotationRad: number;
    moved: boolean;
    draftBox: Cuboid;
}

const DRAG_THRESHOLD_PX = 3;

function freshPan(): ViewPanState {
    return {
        top: [0, 0],
        side: [0, 0],
        front: [0, 0],
    };
}

function MultiFrameTileComponent(props: Props): JSX.Element {
    const {
        frame,
        state,
        cloud,
        loadingCloud,
        isCurrent,
        isEdited = false,
        expanded = false,
        sizeStatus,
        zooms,
        resetNonce,
        appearance,
        onZoomChange,
        onToggleExpand,
        onSelect,
        onOpenFrame,
        onEditCommit,
    } = props;

    const canvasRef = useRef<HTMLCanvasElement>(null);
    const dragRef = useRef<DragSession | null>(null);
    const hoverHandleRef = useRef<EditHandle | null>(null);
    const isHoveredRef = useRef(false);
    const suppressClickRef = useRef(false);
    const suppressContextRef = useRef(false);

    const panRef = useRef<ViewPanState>(freshPan());
    const localZoomOverrideRef = useRef<Partial<Record<OrthoView, number>>>({});

    const [insideCount, setInsideCount] = useState<number | null>(null);
    const [dragHud, setDragHud] = useState<string | null>(null);
    const [editing, setEditing] = useState(false);

    const parseBox = useCallback((): Cuboid | null => {
        if (!state) return null;
        try {
            return fromPoints(state.points);
        } catch (_err) {
            return null;
        }
    }, [state]);

    const effectiveZoom = useCallback((): ViewZoomState => ({
        top: localZoomOverrideRef.current.top ?? zooms.top,
        side: localZoomOverrideRef.current.side ?? zooms.side,
        front: localZoomOverrideRef.current.front ?? zooms.front,
    }), [zooms]);

    const draw = useCallback((override?: {
        box?: Cuboid;
        viewBoxes?: ViewBoxes;
        activeHandle?: EditHandle | null;
        dragPointer?: [number, number] | null;
    }) => {
        const canvas = canvasRef.current;
        const baseBox = parseBox();
        if (!canvas || !state || !baseBox) return;

        const stats = renderThreeViewTile({
            canvas,
            points: cloud?.points ?? null,
            box: override?.box ?? baseBox,
            viewBoxes: override?.viewBoxes,
            zoom: effectiveZoom(),
            pan: panRef.current,
            boxColor: state.color,
            occluded: state.occluded,
            locked: state.locked,
            severity: sizeStatus.severity,
            showHandles: !state.locked,
            emphasisHandles: expanded || isCurrent || isHoveredRef.current || Boolean(dragRef.current),
            activeHandle: override?.activeHandle !== undefined ? override.activeHandle : hoverHandleRef.current,
            dragPointer: override?.dragPointer ?? null,
            appearance,
        });
        setInsideCount(cloud ? stats.insideCount : null);
    }, [state, cloud, sizeStatus.severity, expanded, isCurrent, appearance, parseBox, effectiveZoom]);

    useEffect(() => {
        panRef.current = freshPan();
        localZoomOverrideRef.current = {};
        if (!dragRef.current) draw();
    }, [resetNonce]);

    useEffect(() => {
        if (!dragRef.current) draw();
    }, [draw]);

    useEffect(() => {
        const canvas = canvasRef.current;
        if (!canvas || !state) return undefined;
        const observer = new ResizeObserver(() => {
            if (!dragRef.current) draw();
        });
        observer.observe(canvas);
        return () => observer.disconnect();
    }, [draw, state]);

    // Non-passive wheel listener for smooth CVAT orthographic per-view zoom.
    useEffect(() => {
        const canvas = canvasRef.current;
        if (!canvas || !state) return undefined;

        const onWheel = (e: WheelEvent): void => {
            const box = parseBox();
            if (!box) return;
            const rect = canvas.getBoundingClientRect();
            const px = e.clientX - rect.left;
            const py = e.clientY - rect.top;
            const layout = computeTileLayout(canvas.clientWidth, canvas.clientHeight, box, {
                zoom: effectiveZoom(),
                pan: panRef.current,
                focusedObjectPadding: appearance.focusedObjectPadding ?? 50,
            });
            const view = viewAtPoint(px, py, layout);
            if (!view) return;

            e.preventDefault();
            e.stopPropagation();

            const curZ = localZoomOverrideRef.current[view] ?? zooms[view];
            const nextZ = adaptiveWheelZoom(curZ, e.deltaY);
            if (e.altKey) {
                localZoomOverrideRef.current[view] = nextZ;
                draw();
            } else {
                delete localZoomOverrideRef.current[view];
                onZoomChange(view, nextZ);
            }
        };

        canvas.addEventListener('wheel', onWheel, { passive: false });
        return () => canvas.removeEventListener('wheel', onWheel);
    }, [state, zooms, appearance.focusedObjectPadding, parseBox, effectiveZoom, onZoomChange, draw]);

    // Esc cancels an active drag cleanly before bubbling to overlay close.
    useEffect(() => {
        if (!editing) return undefined;
        const onEsc = (event: KeyboardEvent): void => {
            if (event.key !== 'Escape' || !dragRef.current) return;
            event.preventDefault();
            event.stopPropagation();
            const canvas = canvasRef.current;
            try {
                canvas?.releasePointerCapture(dragRef.current.pointerId);
            } catch (_err) {
                // Ignore if already released.
            }
            dragRef.current = null;
            setEditing(false);
            setDragHud(null);
            draw();
        };
        window.addEventListener('keydown', onEsc, true);
        return () => window.removeEventListener('keydown', onEsc, true);
    }, [editing, draw]);

    const canvasPoint = (canvas: HTMLCanvasElement, clientX: number, clientY: number): [number, number] => {
        const rect = canvas.getBoundingClientRect();
        return [clientX - rect.left, clientY - rect.top];
    };

    const handlePointerDown = (e: React.PointerEvent<HTMLCanvasElement>): void => {
        if (!state) return;
        if (e.button !== 0 && e.button !== 1 && e.button !== 2) return;
        const canvas = canvasRef.current;
        const box = parseBox();
        if (!canvas || !box) return;

        const [px, py] = canvasPoint(canvas, e.clientX, e.clientY);
        const layout = computeTileLayout(canvas.clientWidth, canvas.clientHeight, box, {
            zoom: effectiveZoom(),
            pan: panRef.current,
            focusedObjectPadding: appearance.focusedObjectPadding ?? 50,
        });
        const viewUnderPointer = viewAtPoint(px, py, layout);
        if (!viewUnderPointer) return;

        let action: ActiveAction | null = null;
        if (e.button === 1 || e.button === 2) {
            action = { kind: 'pan', view: viewUnderPointer };
        } else if (!state.locked) {
            const cpRadius = controlPointRadiusPx(appearance.controlPointsSize ?? 5, canvas.clientHeight);
            const handle = hitTestTile(px, py, layout, box, undefined, {
                pinned: state.pinned,
                controlPointRadiusPx: cpRadius,
            });
            if (handle) {
                action = { kind: 'edit', handle };
            } else {
                action = { kind: 'pan', view: viewUnderPointer };
            }
        } else {
            action = { kind: 'pan', view: viewUnderPointer };
        }

        e.stopPropagation();
        try {
            canvas.setPointerCapture(e.pointerId);
        } catch (_err) {
            // Synthetic event or unsupported browser.
        }

        const activeView = action.kind === 'edit' ? action.handle.view : action.view;
        const proj = projectBoxInView(box, box, layout[activeView]);
        const initAngle = Math.atan2(-(py - proj.cy), px - proj.cx);

        dragRef.current = {
            pointerId: e.pointerId,
            button: e.button,
            action,
            startBox: box,
            layout,
            startPx: px,
            startPy: py,
            startPanU: panRef.current[activeView][0],
            startPanV: panRef.current[activeView][1],
            rotCx: proj.cx,
            rotCy: proj.cy,
            prevScreenAngle: initAngle,
            accumRotationRad: 0,
            moved: false,
            draftBox: box,
        };

        if (action.kind === 'edit') {
            hoverHandleRef.current = action.handle;
            canvas.style.cursor = cursorForHandle(action.handle, true);
            setEditing(true);
            draw({
                box,
                activeHandle: action.handle,
                dragPointer: [px, py],
            });
        } else {
            hoverHandleRef.current = null;
            canvas.style.cursor = 'grabbing';
        }
    };

    const handlePointerMove = (e: React.PointerEvent<HTMLCanvasElement>): void => {
        const canvas = canvasRef.current;
        if (!canvas || !state) return;
        const [px, py] = canvasPoint(canvas, e.clientX, e.clientY);

        const drag = dragRef.current;
        if (drag) {
            const dist = Math.hypot(px - drag.startPx, py - drag.startPy);
            if (!drag.moved && dist >= DRAG_THRESHOLD_PX) {
                drag.moved = true;
            }
            if (!drag.moved) return;

            if (drag.action.kind === 'pan') {
                const vl = drag.layout[drag.action.view];
                panRef.current = {
                    ...panRef.current,
                    [drag.action.view]: [
                        drag.startPanU + (px - drag.startPx) / vl.scale,
                        drag.startPanV - (py - drag.startPy) / vl.scale,
                    ],
                };
                if (drag.button === 2) suppressContextRef.current = true;
                draw({ activeHandle: null });
                return;
            }

            const { handle } = drag.action;
            if (handle.kind === 'rotate') {
                const curDist = Math.hypot(px - drag.rotCx, py - drag.rotCy);
                if (curDist >= 3) {
                    const curAngle = Math.atan2(-(py - drag.rotCy), px - drag.rotCx);
                    drag.accumRotationRad += wrapAngle(curAngle - drag.prevScreenAngle);
                    drag.prevScreenAngle = curAngle;
                }
            }

            const nextBox = applyHandleDrag(
                drag.startBox,
                drag.layout,
                handle,
                drag.startPx,
                drag.startPy,
                px,
                py,
                {
                    shiftKey: e.shiftKey,
                    ctrlKey: e.ctrlKey || e.metaKey,
                    accumRotationRad: handle.kind === 'rotate' ? drag.accumRotationRad : undefined,
                },
            );
            drag.draftBox = nextBox;
            setDragHud(formatDragHud(drag.startBox, nextBox, handle));
            draw({
                box: nextBox,
                viewBoxes: buildDragViewBoxes(drag.startBox, nextBox, handle),
                activeHandle: handle,
                dragPointer: [px, py],
            });
            return;
        }

        isHoveredRef.current = true;
        const box = parseBox();
        if (!box) return;
        const layout = computeTileLayout(canvas.clientWidth, canvas.clientHeight, box, {
            zoom: effectiveZoom(),
            pan: panRef.current,
            focusedObjectPadding: appearance.focusedObjectPadding ?? 50,
        });
        const cpRadius = controlPointRadiusPx(appearance.controlPointsSize ?? 5, canvas.clientHeight);
        const nextHandle = state.locked ?
            null :
            hitTestTile(px, py, layout, box, undefined, {
                pinned: state.pinned,
                controlPointRadiusPx: cpRadius,
            });
        canvas.style.cursor = state.locked ?
            'not-allowed' :
            (nextHandle ? cursorForHandle(nextHandle, false) : 'grab');
        if (!handlesEqual(hoverHandleRef.current, nextHandle)) {
            hoverHandleRef.current = nextHandle;
            draw({ activeHandle: nextHandle });
        }
    };

    const finishDrag = (e: React.PointerEvent<HTMLCanvasElement>, commit: boolean): void => {
        const drag = dragRef.current;
        if (!drag) return;
        const canvas = canvasRef.current;
        if (canvas) {
            try {
                if (canvas.hasPointerCapture(drag.pointerId)) {
                    canvas.releasePointerCapture(drag.pointerId);
                }
            } catch (_err) {
                // Ignore.
            }
            canvas.style.cursor = hoverHandleRef.current ?
                cursorForHandle(hoverHandleRef.current, false) :
                'grab';
        }
        e.stopPropagation();
        dragRef.current = null;
        setEditing(false);
        setDragHud(null);

        if (drag.moved) {
            suppressClickRef.current = true;
            window.requestAnimationFrame(() => { suppressClickRef.current = false; });
        }

        if (drag.action.kind === 'pan') {
            if (commit && !drag.moved && drag.button === 0) {
                onSelect(frame);
            }
            draw();
            return;
        }

        if (commit && drag.moved && state) {
            const { handle } = drag.action;
            let meta: TileEditMeta;
            if (handle.kind === 'rotate') {
                meta = {
                    kind: 'rotate',
                    view: handle.view,
                    deltaRad: extractLocalRotationDelta(drag.startBox, drag.draftBox, handle.view),
                };
            } else if (handle.kind === 'move') {
                meta = { kind: 'move', view: handle.view };
            } else {
                meta = { kind: 'resize', view: handle.view };
            }
            onEditCommit(frame, toPoints(drag.draftBox, state.points), meta);
        } else {
            if (commit && !drag.moved && drag.button === 0) {
                onSelect(frame);
            }
            draw();
        }
    };

    const handlePointerLeave = (): void => {
        if (dragRef.current) return;
        isHoveredRef.current = false;
        hoverHandleRef.current = null;
        if (canvasRef.current) {
            canvasRef.current.style.cursor = 'default';
        }
        draw({ activeHandle: null });
    };

    // Double-click inside a subview fits/resets that subview's zoom & pan (matching cvat-canvas3d dblclick).
    const handleCanvasDoubleClick = (e: React.MouseEvent<HTMLCanvasElement>): void => {
        const canvas = canvasRef.current;
        const box = parseBox();
        if (!canvas || !box) return;
        e.stopPropagation();
        const [px, py] = canvasPoint(canvas, e.clientX, e.clientY);
        const layout = computeTileLayout(canvas.clientWidth, canvas.clientHeight, box, {
            zoom: effectiveZoom(),
            pan: panRef.current,
            focusedObjectPadding: appearance.focusedObjectPadding ?? 50,
        });
        const view = viewAtPoint(px, py, layout);
        if (!view) return;
        panRef.current = {
            ...panRef.current,
            [view]: [0, 0],
        };
        delete localZoomOverrideRef.current[view];
        onZoomChange(view, 1);
        draw();
    };

    const tileClass = [
        'vf-mf-tile',
        !state ? 'is-absent' : '',
        isCurrent ? 'is-current' : '',
        isEdited ? 'is-edited' : '',
        expanded ? 'is-expanded' : '',
        editing ? 'is-editing' : '',
        sizeStatus.severity === 'error' ? 'is-size-error' : '',
        sizeStatus.severity === 'warning' ? 'is-size-warning' : '',
    ].filter(Boolean).join(' ');

    const headerMeta = state ?
        (insideCount !== null ? `${insideCount} pts` : (loadingCloud ? 'loading…' : '')) :
        'no box';

    const issueText = sizeStatus.reasons.join('; ');

    return (
        <div
            role='button'
            tabIndex={0}
            className={tileClass}
            onClick={() => {
                if (!suppressClickRef.current) onSelect(frame);
            }}
            onKeyDown={(e) => {
                if (e.key === 'Enter' || e.key === ' ') {
                    e.preventDefault();
                    onSelect(frame);
                }
            }}
        >
            <div
                className='vf-mf-tile-head'
                onDoubleClick={(e) => {
                    e.stopPropagation();
                    onOpenFrame(frame);
                }}
                title='Click to select frame · Double-click header (or ↗) to open in 3D workspace'
            >
                <span className='vf-mf-tile-frame'>{`F#${frame}`}</span>
                {isEdited && <span className='vf-mf-tile-ref' title='Manually adjusted reference frame (protected)'>REF</span>}
                {state?.keyframe && <span className='vf-mf-tile-kf' title='Keyframe'>KF</span>}
                {state?.locked && <LockOutlined className='vf-mf-tile-lock' title='Locked' />}
                {state?.pinned && !state?.locked && (
                    <PushpinFilled className='vf-mf-tile-lock' title='Pinned (move locked)' />
                )}
                {sizeStatus.severity !== 'ok' && !dragHud && (
                    <CVATTooltip title={issueText || 'Size issue'}>
                        <span className={`vf-mf-tile-badge is-${sizeStatus.severity}`}>
                            {sizeStatus.severity === 'error' ? 'Size' : 'Warn'}
                        </span>
                    </CVATTooltip>
                )}
                {dragHud ? (
                    <span className='vf-mf-tile-hud'>{dragHud}</span>
                ) : (
                    <span className='vf-mf-tile-pts'>{headerMeta}</span>
                )}
                {onToggleExpand && state && (
                    <button
                        type='button'
                        className='vf-mf-tile-open'
                        title={expanded ? 'Return to grid (Esc)' : 'Expand 3-view Top / Side / Front'}
                        aria-label={expanded ? 'Collapse tile' : `Expand frame ${frame}`}
                        onClick={(e) => {
                            e.stopPropagation();
                            onToggleExpand(frame);
                        }}
                    >
                        {expanded ? <CompressOutlined /> : <ExpandOutlined />}
                    </button>
                )}
                <button
                    type='button'
                    className='vf-mf-tile-open'
                    title={`Open frame ${frame} in 3D workspace`}
                    aria-label={`Open frame ${frame}`}
                    onClick={(e) => {
                        e.stopPropagation();
                        onOpenFrame(frame);
                    }}
                >
                    <ExportOutlined />
                </button>
            </div>
            {state ? (
                <div className='vf-mf-tile-body'>
                    <canvas
                        ref={canvasRef}
                        className='vf-mf-tile-canvas'
                        onPointerDown={handlePointerDown}
                        onPointerMove={handlePointerMove}
                        onPointerUp={(e) => finishDrag(e, true)}
                        onPointerCancel={(e) => finishDrag(e, false)}
                        onPointerLeave={handlePointerLeave}
                        onDoubleClick={handleCanvasDoubleClick}
                        onContextMenu={(e) => {
                            if (suppressContextRef.current) {
                                e.preventDefault();
                                suppressContextRef.current = false;
                            }
                        }}
                    />
                </div>
            ) : (
                <div
                    className='vf-mf-tile-empty'
                    onDoubleClick={() => onOpenFrame(frame)}
                >
                    <span>Object absent</span>
                </div>
            )}
        </div>
    );
}

const MultiFrameTile = React.memo(MultiFrameTileComponent);
export default MultiFrameTile;
