// Copyright (C) 2026 cvat-lidar-3d-autolabel contributors
//
// SPDX-License-Identifier: MIT

// Full-screen Multi-frame overlay (portal) for reviewing & interactively editing a 3D cuboid track
// across frames using CVAT-style Top / Side / Front orthographic views and Auto Tools.

import React, {
    useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState,
} from 'react';
import { createPortal } from 'react-dom';
import { useDispatch, useSelector } from 'react-redux';
import Button from 'antd/lib/button';
import Dropdown from 'antd/lib/dropdown';
import { MenuProps } from 'antd/lib/menu';
import Segmented from 'antd/lib/segmented';
import Select from 'antd/lib/select';
import {
    AimOutlined,
    CloseOutlined,
    ColumnWidthOutlined,
    CompassOutlined,
    CompressOutlined,
    DownOutlined,
    LeftOutlined,
    PushpinFilled,
    PushpinOutlined,
    RedoOutlined,
    RightOutlined,
    ToolOutlined,
    UndoOutlined,
} from '@ant-design/icons';
import notification from 'antd/lib/notification';

import {
    activateObject,
    changeFrameAsync,
    fetchAnnotationsAsync,
    redoActionAsync,
    undoActionAsync,
} from 'actions/annotation-actions';
import {
    DimensionType, Job, ObjectState, ShapeType,
} from 'cvat-core-wrapper';
import { CombinedState } from 'reducers';
import { shallowEqual } from 'utils/redux';
import { loadedTools } from '../api';
import {
    getLastManualEditedFrame,
    getManualEditedFrames,
    recordManualFrameEdit,
    useManualEditsVersion,
} from '../edited-frames';
import { ExportedCollectionLike, labelNamesMap } from '../limits';
import { FrameCloud, loadFrameCloud } from '../pcd';
import { PreviewData } from '../preview-dialog';
import { runApplyRotationDelta } from '../sync-size';
import { getObjectFrameSizeStatus, refreshSizeTimeline, useSizeTimeline } from '../timeline/store';
import {
    GROUP_TITLES, IS_DEV_BUILD, TOOLS, ToolGroup, VfTool, isToolAvailable,
} from '../tools';
import {
    closeMultiFrame, setMultiFrameClientID, useMultiFrameState,
} from './controller';
import {
    DEFAULT_VIEW_ZOOM,
    formatRotationDeltaSteps,
    MAX_VIEW_ZOOM,
    mergeRotationDeltaStep,
    MIN_VIEW_ZOOM,
    OrthoView,
    RotationDeltaStep,
    ViewZoomState,
} from './edit-math';
import { Cvat3DViewAppearance } from './render2d';
import MultiFrameTile, { TileBoxState, TileEditMeta } from './tile';
import './multi-frame.scss';

export type MultiFrameLayoutMode = 'grid4' | 'grid10' | 'grid30' | 'row';

interface CatalogObject {
    clientID: number;
    label: string;
    frameCount: number;
    firstFrame: number;
    frames: Set<number>;
}

interface Props {
    onRunTool(toolId: string, clientID: number, frameOverride?: number): void;
    onShowPreview?(title: string, work: Promise<PreviewData>, onApplied?: () => void): void;
}

const PAGE_SIZE: Record<MultiFrameLayoutMode, number> = {
    grid4: 4,
    grid10: 10,
    grid30: 30,
    row: 10,
};

const PCD_CONCURRENCY = 6;

function computeVisibleFrames(
    startFrame: number,
    stopFrame: number,
    keyframes: { frame?: number; outside?: boolean; type?: string; points?: number[] }[],
): Set<number> {
    const visible = new Set<number>();
    const sorted = keyframes
        .slice()
        .filter((s) => s.type === ShapeType.CUBOID || s.outside)
        .sort((a, b) => Number(a.frame ?? 0) - Number(b.frame ?? 0));
    if (!sorted.length) return visible;

    for (let i = 0; i < sorted.length; i++) {
        const cur = sorted[i];
        const fStart = Math.max(startFrame, Math.trunc(Number(cur.frame ?? startFrame)));
        if (cur.outside) continue;
        const next = sorted[i + 1];
        const fEnd = next ?
            Math.min(stopFrame, Math.trunc(Number(next.frame ?? stopFrame)) - 1) :
            stopFrame;
        for (let f = fStart; f <= fEnd; f++) {
            visible.add(f);
        }
    }
    return visible;
}

export default function MultiFrameOverlay(props: Props): JSX.Element | null {
    const { onRunTool, onShowPreview } = props;
    const dispatch = useDispatch();

    const mf = useMultiFrameState();
    const job: Job | null | undefined = useSelector((s: CombinedState) => s.annotation.job.instance);
    const currentFrame = useSelector((s: CombinedState) => s.annotation.player.frame.number);
    const activatedStateID = useSelector((s: CombinedState) => s.annotation.annotations.activatedStateID);
    const states = useSelector((s: CombinedState) => s.annotation.annotations.states);
    const undoLen = useSelector((s: CombinedState) => s.annotation.annotations.history.undo.length);
    const redoLen = useSelector((s: CombinedState) => s.annotation.annotations.history.redo.length);
    const labels = useSelector((s: CombinedState) => s.annotation.job.labels);

    const cvatSettings = useSelector((s: CombinedState) => ({
        selectedOpacity: s.settings.shapes.selectedOpacity,
        controlPointsSize: s.settings.workspace.controlPointsSize,
        focusedObjectPadding: s.settings.workspace.focusedObjectPadding,
        pointSize: s.settings.shapes.pointSize,
        pointBrightness: s.settings.shapes.pointBrightness,
        pointColorMode: s.settings.shapes.pointColorMode,
        orientX: s.settings.shapes.orientationVisibility.x,
        orientY: s.settings.shapes.orientationVisibility.y,
        orientZ: s.settings.shapes.orientationVisibility.z,
    }), shallowEqual);

    // Subscribe to size timeline & manual-edit state so tiles repaint badges automatically.
    useSizeTimeline();
    const manualEditsVer = useManualEditsVersion();

    const rootRef = useRef<HTMLDivElement>(null);
    const [top, setTop] = useState(0);
    const [layout, setLayout] = useState<MultiFrameLayoutMode>('grid10');
    const [pinned, setPinned] = useState(false);
    const [page, setPage] = useState(0);
    const [expandedFrame, setExpandedFrame] = useState<number | null>(null);
    const [catalog, setCatalog] = useState<CatalogObject[]>([]);
    const [frameBoxes, setFrameBoxes] = useState<Map<number, TileBoxState | null>>(() => new Map());
    const [clouds, setClouds] = useState<Map<number, FrameCloud>>(() => new Map());
    const [loadingFrames, setLoadingFrames] = useState<Set<number>>(() => new Set());
    const [objectLocked, setObjectLocked] = useState(false);
    const [showAxes, setShowAxes] = useState(true);
    const [resetNonce, setResetNonce] = useState(0);
    const [pendingRotDelta, setPendingRotDelta] = useState<{
        clientID: number;
        frame: number;
        steps: RotationDeltaStep[];
    } | null>(null);

    // Per-object zoom memory matching CVAT's sideViewsZoomMemory in cvat-canvas3d.
    const zoomMemoryRef = useRef<Map<number, ViewZoomState>>(new Map());
    const [activeZooms, setActiveZooms] = useState<ViewZoomState>(DEFAULT_VIEW_ZOOM);

    const prevOpenRef = useRef(false);
    const prevSelectedRef = useRef<number | null>(null);
    const prevUndoLenRef = useRef(undoLen);

    useEffect(() => {
        if (undoLen < prevUndoLenRef.current) {
            setPendingRotDelta(null);
        }
        prevUndoLenRef.current = undoLen;
    }, [undoLen]);

    useEffect(() => {
        if (!mf.open) {
            setPendingRotDelta(null);
        }
    }, [mf.open]);

    useEffect(() => {
        setPendingRotDelta(null);
    }, [mf.clientID]);

    useEffect(() => {
        if (cvatSettings.orientX || cvatSettings.orientY || cvatSettings.orientZ) {
            setShowAxes(true);
        }
    }, [cvatSettings.orientX, cvatSettings.orientY, cvatSettings.orientZ]);

    useEffect(() => {
        if (mf.clientID === null) {
            setActiveZooms(DEFAULT_VIEW_ZOOM);
            return;
        }
        const saved = zoomMemoryRef.current.get(mf.clientID);
        setActiveZooms(saved ? { ...saved } : DEFAULT_VIEW_ZOOM);
    }, [mf.clientID]);

    const handleZoomChange = useCallback((view: OrthoView, nextZoom: number) => {
        const clamped = Math.max(MIN_VIEW_ZOOM, Math.min(MAX_VIEW_ZOOM, nextZoom));
        setActiveZooms((prev) => {
            if (Math.abs(prev[view] - clamped) < 1e-4) return prev;
            const updated: ViewZoomState = { ...prev, [view]: clamped };
            if (mf.clientID !== null) {
                zoomMemoryRef.current.set(mf.clientID, updated);
            }
            return updated;
        });
    }, [mf.clientID]);

    const handleResetViews = useCallback(() => {
        if (mf.clientID !== null) {
            zoomMemoryRef.current.set(mf.clientID, { ...DEFAULT_VIEW_ZOOM });
        }
        setActiveZooms(DEFAULT_VIEW_ZOOM);
        setResetNonce((n) => n + 1);
    }, [mf.clientID]);

    const appearance = useMemo((): Cvat3DViewAppearance => ({
        selectedOpacity: cvatSettings.selectedOpacity,
        controlPointsSize: cvatSettings.controlPointsSize,
        focusedObjectPadding: cvatSettings.focusedObjectPadding,
        pointSize: cvatSettings.pointSize,
        pointBrightness: cvatSettings.pointBrightness,
        pointColorMode: cvatSettings.pointColorMode,
        showOrientationArrows: showAxes,
    }), [cvatSettings, showAxes]);

    // Sit right under CVAT's annotation header.
    useLayoutEffect(() => {
        if (!mf.open) return undefined;
        const measure = (): void => {
            const header = document.querySelector('.cvat-annotation-header');
            setTop(header ? Math.round(header.getBoundingClientRect().bottom) : 0);
        };
        measure();
        window.addEventListener('resize', measure);
        rootRef.current?.focus();
        return () => window.removeEventListener('resize', measure);
    }, [mf.open]);

    // Prevent keystrokes inside portalled Select / Auto Tools popups from bubbling to CVAT hotkeys.
    useEffect(() => {
        if (!mf.open) return undefined;
        const onPortalKey = (event: KeyboardEvent): void => {
            if ((event.target as HTMLElement | null)?.closest('.vf-multiframe-popup')) {
                event.stopPropagation();
            }
        };
        document.body.addEventListener('keydown', onPortalKey);
        return () => document.body.removeEventListener('keydown', onPortalKey);
    }, [mf.open]);

    // Build object catalog whenever overlay opens or annotations change.
    useEffect(() => {
        if (!mf.open || !job || job.dimension !== DimensionType.DIMENSION_3D) {
            setCatalog([]);
            return undefined;
        }
        let cancelled = false;
        (job.annotations.export() as Promise<ExportedCollectionLike>).then((exported) => {
            if (cancelled) return;
            const byId = labelNamesMap(labels || []);
            const items: CatalogObject[] = [];

            (exported.tracks || []).forEach((track) => {
                if (typeof track.clientID !== 'number') return;
                const vis = computeVisibleFrames(job.startFrame, job.stopFrame, track.shapes || []);
                if (!vis.size) return;
                const firstFrame = Math.min(...Array.from(vis));
                items.push({
                    clientID: track.clientID,
                    label: byId[Number(track.label_id ?? -1)] ?? '',
                    frameCount: vis.size,
                    firstFrame,
                    frames: vis,
                });
            });

            // Group standalone cuboid shapes by clientID.
            const shapeMap = new Map<number, CatalogObject>();
            (exported.shapes || []).forEach((shape) => {
                if (shape.outside || shape.type !== ShapeType.CUBOID || typeof shape.clientID !== 'number') return;
                const f = Math.trunc(Number(shape.frame ?? 0));
                const existing = shapeMap.get(shape.clientID);
                if (existing) {
                    existing.frames.add(f);
                    existing.frameCount = existing.frames.size;
                    existing.firstFrame = Math.min(existing.firstFrame, f);
                } else {
                    shapeMap.set(shape.clientID, {
                        clientID: shape.clientID,
                        label: byId[Number(shape.label_id ?? -1)] ?? '',
                        frameCount: 1,
                        firstFrame: f,
                        frames: new Set([f]),
                    });
                }
            });
            shapeMap.forEach((v) => items.push(v));

            items.sort((a, b) => a.clientID - b.clientID);
            setCatalog(items);
        }).catch(() => {
            if (!cancelled) setCatalog([]);
        });

        return () => { cancelled = true; };
    }, [mf.open, job, states, undoLen, redoLen, labels]);

    // Pick initial / followed object automatically when not pinned.
    useEffect(() => {
        if (!mf.open || !catalog.length) return;
        const hasCurrent = mf.clientID !== null && catalog.some((c) => c.clientID === mf.clientID);
        if (!pinned && activatedStateID !== null && catalog.some((c) => c.clientID === activatedStateID)) {
            if (mf.clientID === null || (!hasCurrent)) {
                setMultiFrameClientID(activatedStateID);
                return;
            }
        }
        if (!hasCurrent) {
            const onFrame = catalog.find((c) => c.frames.has(currentFrame));
            setMultiFrameClientID((onFrame ?? catalog[0]).clientID);
        }
    }, [mf.open, mf.clientID, catalog, pinned, activatedStateID, currentFrame]);

    const selectedObj = useMemo(
        () => catalog.find((c) => c.clientID === mf.clientID) ?? null,
        [catalog, mf.clientID],
    );

    const perPage = PAGE_SIZE[layout];
    const totalFrames = job ? Math.max(1, job.stopFrame - job.startFrame + 1) : 1;
    const totalPages = Math.max(1, Math.ceil(totalFrames / perPage));
    const safePage = Math.min(totalPages - 1, Math.max(0, page));

    // Jump to the page holding the current frame (or object's first visible frame) on open / object change.
    useEffect(() => {
        const justOpened = mf.open && !prevOpenRef.current;
        const changedObj = mf.clientID !== prevSelectedRef.current;
        prevOpenRef.current = mf.open;
        prevSelectedRef.current = mf.clientID;
        if (!mf.open) {
            setExpandedFrame(null);
            return;
        }
        if (!job || (!justOpened && !changedObj)) return;

        let anchorFrame = currentFrame;
        if (selectedObj && !selectedObj.frames.has(currentFrame)) {
            anchorFrame = selectedObj.firstFrame;
        }
        const targetPage = Math.floor(Math.max(0, anchorFrame - job.startFrame) / perPage);
        setPage(Math.min(totalPages - 1, targetPage));
        if (changedObj) setExpandedFrame(null);
    }, [mf.open, mf.clientID, job, currentFrame, selectedObj, perPage, totalPages]);

    const handleLayoutChange = useCallback((nextLayout: MultiFrameLayoutMode) => {
        setExpandedFrame(null);
        if (job) {
            const nextPerPage = PAGE_SIZE[nextLayout];
            const nextTotalPages = Math.max(1, Math.ceil(totalFrames / nextPerPage));
            const targetPage = Math.floor(Math.max(0, currentFrame - job.startFrame) / nextPerPage);
            setPage(Math.min(nextTotalPages - 1, targetPage));
        }
        setLayout(nextLayout);
    }, [job, currentFrame, totalFrames]);

    const pageFrames = useMemo(() => {
        if (!job) return [];
        const start = job.startFrame + safePage * perPage;
        const end = Math.min(job.stopFrame, start + perPage - 1);
        const list: number[] = [];
        for (let f = start; f <= end; f++) list.push(f);
        return list;
    }, [job, safePage, perPage]);

    const activeFramesToLoad = useMemo(() => {
        if (expandedFrame !== null && !pageFrames.includes(expandedFrame)) {
            return [...pageFrames, expandedFrame];
        }
        return pageFrames;
    }, [pageFrames, expandedFrame]);

    // Read interpolated ObjectState on each frame of the active page (plus expandedFrame if outside page).
    useEffect(() => {
        if (!mf.open || !job || mf.clientID === null || !activeFramesToLoad.length) {
            setFrameBoxes(new Map());
            setObjectLocked(false);
            return undefined;
        }
        let cancelled = false;
        const targetID = mf.clientID;

        Promise.all(
            activeFramesToLoad.map(async (f): Promise<[number, TileBoxState | null, boolean]> => {
                const list: ObjectState[] = await job.annotations.get(f, false, []);
                const st = list.find((item) => item.clientID === targetID);
                if (!st || st.outside || st.shapeType !== ShapeType.CUBOID || !Array.isArray(st.points) || st.points.length < 9) {
                    return [f, null, false];
                }
                return [
                    f,
                    {
                        points: (st.points as number[]).slice(0, 16),
                        color: st.label?.color || st.color || '#38bdf8',
                        keyframe: Boolean(st.keyframe),
                        locked: Boolean(st.lock),
                        occluded: Boolean(st.occluded),
                        pinned: Boolean(st.pinned),
                    },
                    Boolean(st.lock),
                ];
            }),
        ).then((entries) => {
            if (cancelled) return;
            const next = new Map<number, TileBoxState | null>();
            let anyLocked = false;
            entries.forEach(([f, tileState, locked]) => {
                next.set(f, tileState);
                if (locked) anyLocked = true;
            });
            setFrameBoxes(next);
            setObjectLocked(anyLocked);
        }).catch(() => {
            if (!cancelled) setFrameBoxes(new Map());
        });

        return () => { cancelled = true; };
    }, [mf.open, job, mf.clientID, activeFramesToLoad, states, undoLen, redoLen]);

    // Concurrently load point clouds (via shared vf-tools/pcd LRU cache) for visible tiles.
    useEffect(() => {
        if (!mf.open || !job || !activeFramesToLoad.length) return undefined;
        const needed = activeFramesToLoad.filter((f) => frameBoxes.get(f));
        if (!needed.length) {
            setLoadingFrames(new Set());
            return undefined;
        }

        let cancelled = false;
        let cursor = 0;
        setLoadingFrames(new Set(needed));

        const worker = async (): Promise<void> => {
            while (!cancelled && cursor < needed.length) {
                const frame = needed[cursor++];
                try {
                    const cloud = await loadFrameCloud(job, frame);
                    if (cancelled) return;
                    setClouds((prev) => {
                        const next = new Map(prev);
                        next.set(frame, cloud);
                        return next;
                    });
                } catch (_err) {
                    // Tile renders without points if frame download fails.
                } finally {
                    if (!cancelled) {
                        setLoadingFrames((prev) => {
                            if (!prev.has(frame)) return prev;
                            const next = new Set(prev);
                            next.delete(frame);
                            return next;
                        });
                    }
                }
            }
        };

        const workers = Array.from({ length: Math.min(PCD_CONCURRENCY, needed.length) }, () => worker());
        void Promise.all(workers);

        return () => { cancelled = true; };
    }, [mf.open, job, activeFramesToLoad, frameBoxes]);

    const jumpToFrame = useCallback((frame: number, exitAfter = false) => {
        if (!job) return;
        const clamped = Math.min(job.stopFrame, Math.max(job.startFrame, frame));
        const targetID = mf.clientID;
        if (exitAfter) {
            closeMultiFrame();
        } else {
            const targetPage = Math.floor(Math.max(0, clamped - job.startFrame) / perPage);
            setPage(Math.min(totalPages - 1, targetPage));
            if (expandedFrame !== null) setExpandedFrame(clamped);
        }
        if (clamped !== currentFrame) {
            Promise.resolve(dispatch(changeFrameAsync(clamped) as any)).then(() => {
                if (targetID !== null) dispatch(activateObject(targetID, null, null) as any);
            });
        } else if (targetID !== null) {
            dispatch(activateObject(targetID, null, null) as any);
        }
    }, [job, mf.clientID, currentFrame, perPage, totalPages, expandedFrame, dispatch]);

    const handleEditCommit = useCallback(async (targetFrame: number, newPoints: number[], meta?: TileEditMeta) => {
        if (!job || mf.clientID === null) return;
        const targetID = mf.clientID;

        // Immediately record this frame as a manual reference frame and focus it as the active frame
        // so clicking "Apply to all" / "Sync size to all" ALWAYS propagates FROM the edited frame.
        recordManualFrameEdit(job.id, targetID, targetFrame);
        jumpToFrame(targetFrame, false);

        setFrameBoxes((prev) => {
            const cur = prev.get(targetFrame);
            if (!cur) return prev;
            const next = new Map(prev);
            next.set(targetFrame, { ...cur, points: newPoints, keyframe: true });
            return next;
        });

        try {
            const list: ObjectState[] = await job.annotations.get(targetFrame, false, []);
            const st = list.find((item) => item.clientID === targetID);
            if (!st || st.outside) {
                throw new Error(`Object #${targetID} is no longer on frame ${targetFrame}.`);
            }
            if (st.lock) {
                throw new Error(`Object #${targetID} is locked.`);
            }
            st.points = newPoints;
            await st.save();
            await dispatch(fetchAnnotationsAsync() as any);
            refreshSizeTimeline();

            if (meta?.kind === 'rotate') {
                setPendingRotDelta((prev) => {
                    const base = prev && prev.clientID === targetID && prev.frame === targetFrame ? prev.steps : [];
                    const merged = mergeRotationDeltaStep(base, { view: meta.view, deltaRad: meta.deltaRad });
                    return merged.length ? { clientID: targetID, frame: targetFrame, steps: merged } : null;
                });
            } else {
                setPendingRotDelta((prev) => (
                    prev && (prev.clientID !== targetID || prev.frame !== targetFrame) ? null : prev
                ));
            }
        } catch (err: unknown) {
            notification.error({
                message: `Could not update frame ${targetFrame}`,
                description: err instanceof Error ? err.message : String(err),
            });
            await dispatch(fetchAnnotationsAsync() as any);
        }
    }, [job, mf.clientID, dispatch, jumpToFrame]);

    const handleToggleExpand = useCallback((targetFrame: number) => {
        setExpandedFrame((prev) => (prev === targetFrame ? null : targetFrame));
        if (targetFrame !== currentFrame) {
            jumpToFrame(targetFrame, false);
        }
    }, [currentFrame, jumpToFrame]);

    const manualEditedSet = useMemo(
        () => (job && mf.clientID !== null ? getManualEditedFrames(job.id, mf.clientID) : new Set<number>()),
        [job, mf.clientID, manualEditsVer],
    );

    const lastManualFrame = useMemo(
        () => (job && mf.clientID !== null ? getLastManualEditedFrame(job.id, mf.clientID) : null),
        [job, mf.clientID, manualEditsVer],
    );

    const toolFrame = useMemo(() => {
        if (expandedFrame !== null && frameBoxes.get(expandedFrame)) return expandedFrame;
        if (frameBoxes.get(currentFrame)) return currentFrame;
        if (lastManualFrame !== null && (frameBoxes.get(lastManualFrame) || selectedObj?.frames.has(lastManualFrame))) {
            return lastManualFrame;
        }
        const onPage = pageFrames.find((f) => Boolean(frameBoxes.get(f)));
        if (onPage !== undefined) return onPage;
        return selectedObj?.firstFrame ?? currentFrame;
    }, [expandedFrame, frameBoxes, currentFrame, lastManualFrame, pageFrames, selectedObj]);

    const canApplyToAll = Boolean(
        mf.clientID !== null &&
        !objectLocked &&
        selectedObj &&
        selectedObj.frameCount > 1 &&
        selectedObj.frames.has(toolFrame),
    );

    const activeRotDelta = useMemo(() => {
        if (
            !pendingRotDelta ||
            mf.clientID === null ||
            pendingRotDelta.clientID !== mf.clientID ||
            pendingRotDelta.frame !== toolFrame ||
            !pendingRotDelta.steps.length
        ) {
            return null;
        }
        return pendingRotDelta;
    }, [pendingRotDelta, mf.clientID, toolFrame]);

    const applyToAllMenu = useMemo((): MenuProps => {
        const rotLabel = activeRotDelta ? formatRotationDeltaSteps(activeRotDelta.steps) : '';
        const hasForwardFrames = Boolean(
            selectedObj && Array.from(selectedObj.frames).some((f) => f > toolFrame),
        );
        const itemLabel = (title: string, hint: string): JSX.Element => (
            <span className='vf-apply-menu-row'>
                <span className='vf-apply-menu-title'>{title}</span>
                <span className='vf-apply-menu-hint'>{hint}</span>
            </span>
        );
        return {
            items: [
                {
                    key: 'apply-size-heading',
                    label: itemLabel(
                        `Size + heading (F#${toolFrame} → all)`,
                        'moving · keep XYZ, sync size & fix 180°',
                    ),
                    disabled: !canApplyToAll,
                    onClick: () => {
                        if (mf.clientID !== null) onRunTool('sync-size-heading', mf.clientID, toolFrame);
                    },
                },
                {
                    key: 'apply-full-global',
                    label: itemLabel(
                        `Full 3D box (F#${toolFrame} → all)`,
                        'parked · lock same XYZ, angles & size',
                    ),
                    disabled: !canApplyToAll,
                    onClick: () => {
                        if (mf.clientID !== null) onRunTool('apply-box-all', mf.clientID, toolFrame);
                    },
                },
                {
                    key: 'apply-orientation-all',
                    label: itemLabel(
                        `Orientation yaw/pitch/roll (F#${toolFrame} → all)`,
                        'straight / parked · set same angles, keep XYZ',
                    ),
                    disabled: !canApplyToAll,
                    onClick: () => {
                        if (mf.clientID !== null) onRunTool('apply-orientation-all', mf.clientID, toolFrame);
                    },
                },
                { type: 'divider' as const },
                {
                    key: 'apply-rot-delta-all',
                    label: activeRotDelta ?
                        itemLabel(
                            `Rotation Δ (${rotLabel}) · F#${toolFrame} → all`,
                            'turning / offset · add +Δ° to every frame',
                        ) :
                        itemLabel(
                            'Rotation Δ → all',
                            'turning / offset · rotate a box first',
                        ),
                    disabled: !canApplyToAll || !activeRotDelta || !onShowPreview,
                    onClick: () => {
                        if (mf.clientID !== null && activeRotDelta && onShowPreview) {
                            onShowPreview(
                                `Apply rotation Δ (${rotLabel}) to all`,
                                runApplyRotationDelta(mf.clientID, toolFrame, activeRotDelta.steps, 'all'),
                                () => setPendingRotDelta(null),
                            );
                        }
                    },
                },
                {
                    key: 'apply-rot-delta-forward',
                    label: activeRotDelta ?
                        itemLabel(
                            `Rotation Δ (${rotLabel}) · F#${toolFrame} → end`,
                            `add +Δ° from F#${toolFrame} to end`,
                        ) :
                        itemLabel(
                            'Rotation Δ → end',
                            'add +Δ° from F# onward · rotate a box first',
                        ),
                    disabled: !canApplyToAll || !activeRotDelta || !hasForwardFrames || !onShowPreview,
                    onClick: () => {
                        if (mf.clientID !== null && activeRotDelta && onShowPreview) {
                            onShowPreview(
                                `Apply rotation Δ (${rotLabel}) from F#${toolFrame} → end`,
                                runApplyRotationDelta(mf.clientID, toolFrame, activeRotDelta.steps, 'forward'),
                                () => setPendingRotDelta(null),
                            );
                        }
                    },
                },
            ],
        };
    }, [mf.clientID, toolFrame, canApplyToAll, selectedObj, activeRotDelta, onRunTool, onShowPreview]);

    const autoToolsMenu = useMemo((): MenuProps => {
        const sidecarTools = loadedTools();
        const groups: ToolGroup[] = IS_DEV_BUILD ? ['track', 'dev'] : ['track'];
        const items: NonNullable<MenuProps['items']> = groups.map((groupId) => ({
            type: 'group',
            key: `mf-group-${groupId}`,
            label: GROUP_TITLES[groupId],
            children: TOOLS.filter((tool) => tool.group === groupId).map((tool: VfTool) => {
                const available = isToolAvailable(tool, sidecarTools);
                const disabled = mf.clientID === null || !available || objectLocked;
                return {
                    key: `mf-tool-${tool.id}`,
                    label: (
                        <span
                            className='vf-tools-menu-item'
                            title={!available ? 'Not available yet (pending tool implementation)' : (objectLocked ? 'Object is locked' : undefined)}
                        >
                            {tool.title}
                        </span>
                    ),
                    disabled,
                    onClick: () => {
                        if (mf.clientID !== null) {
                            onRunTool(tool.id, mf.clientID, toolFrame);
                        }
                    },
                };
            }),
        }));
        return { items };
    }, [mf.clientID, objectLocked, onRunTool, toolFrame, states]);

    const onKeyDown = (event: React.KeyboardEvent<HTMLDivElement>): void => {
        event.stopPropagation();
        const mod = event.ctrlKey || event.metaKey;
        if (mod && !event.altKey) {
            const k = event.key.toLowerCase();
            if (k === 'z') {
                event.preventDefault();
                if (event.shiftKey) {
                    if (redoLen > 0) dispatch(redoActionAsync() as any);
                } else if (undoLen > 0) {
                    dispatch(undoActionAsync() as any);
                }
                return;
            }
            if (k === 'y') {
                event.preventDefault();
                if (redoLen > 0) dispatch(redoActionAsync() as any);
                return;
            }
        }
        const target = event.target as HTMLElement;
        if (event.key === 'Escape') {
            if (target.closest('.ant-select-open')) return;
            if (expandedFrame !== null) {
                setExpandedFrame(null);
            } else {
                closeMultiFrame();
            }
            return;
        }
        if (target.closest('input, textarea, .ant-select-open')) return;

        // Tab / Shift+Tab switches objects just like CVAT 3D workspace.
        if (event.key === 'Tab' && !pinned && catalog.length > 1) {
            event.preventDefault();
            const curIdx = catalog.findIndex((c) => c.clientID === mf.clientID);
            const step = event.shiftKey ? -1 : 1;
            const nextIdx = ((curIdx < 0 ? 0 : curIdx) + step + catalog.length) % catalog.length;
            setMultiFrameClientID(catalog[nextIdx].clientID);
            return;
        }

        if (target.closest('button, .ant-select, .ant-segmented')) return;

        if (event.key === 'f' || event.key === 'F') {
            event.preventDefault();
            jumpToFrame((expandedFrame ?? currentFrame) + 1, false);
        } else if (event.key === 'd' || event.key === 'D') {
            event.preventDefault();
            jumpToFrame((expandedFrame ?? currentFrame) - 1, false);
        } else if (event.key === 'ArrowRight' || event.key === 'PageDown') {
            event.preventDefault();
            if (expandedFrame !== null) {
                jumpToFrame(expandedFrame + 1, false);
            } else {
                setPage((p) => Math.min(totalPages - 1, p + 1));
            }
        } else if (event.key === 'ArrowLeft' || event.key === 'PageUp') {
            event.preventDefault();
            if (expandedFrame !== null) {
                jumpToFrame(expandedFrame - 1, false);
            } else {
                setPage((p) => Math.max(0, p - 1));
            }
        }
    };

    if (!mf.open || !job || job.dimension !== DimensionType.DIMENSION_3D) {
        return null;
    }

    const firstPageFrame = pageFrames[0] ?? job.startFrame;
    const lastPageFrame = pageFrames[pageFrames.length - 1] ?? job.stopFrame;
    const pageSummary = expandedFrame !== null ?
        `Focus F#${expandedFrame} (${job.startFrame}-${job.stopFrame})` :
        `P${safePage + 1}/${totalPages} · F#${firstPageFrame}-${lastPageFrame} (${pageFrames.length}f)`;

    const renderedFrames = expandedFrame !== null ? [expandedFrame] : pageFrames;

    return createPortal((
        <div
            ref={rootRef}
            className='vf-multiframe'
            style={{ top }}
            role='dialog'
            aria-label='Multi-frame mode'
            tabIndex={-1}
            onKeyDown={onKeyDown}
        >
            <div className='vf-multiframe-toolbar'>
                <div className='vf-multiframe-left'>
                    <Button
                        size='small'
                        icon={<CloseOutlined />}
                        onClick={closeMultiFrame}
                    >
                        Exit multi-frame mode
                    </Button>
                    <Select<number>
                        size='small'
                        showSearch
                        className='vf-multiframe-object-select'
                        popupClassName='vf-multiframe-popup'
                        placeholder='Select object'
                        value={mf.clientID ?? undefined}
                        optionFilterProp='label'
                        onChange={(value) => setMultiFrameClientID(value)}
                        options={catalog.map((obj) => ({
                            value: obj.clientID,
                            label: `#${obj.clientID} ${obj.label} (${obj.frameCount}f)`,
                        }))}
                    />
                    <Button
                        size='small'
                        type={pinned ? 'primary' : 'default'}
                        icon={pinned ? <PushpinFilled /> : <PushpinOutlined />}
                        title={pinned ? 'Pinned to this object' : 'Pin selected object'}
                        onClick={() => setPinned((v) => !v)}
                    >
                        Pin
                    </Button>
                </div>

                <div className='vf-multiframe-center'>
                    {expandedFrame !== null ? (
                        <Button
                            size='small'
                            type='primary'
                            icon={<CompressOutlined />}
                            onClick={() => setExpandedFrame(null)}
                        >
                            Back to grid
                        </Button>
                    ) : (
                        <Segmented
                            size='small'
                            value={layout}
                            onChange={(val) => handleLayoutChange(val as MultiFrameLayoutMode)}
                            options={[
                                { label: 'Grid · 4', value: 'grid4' },
                                { label: 'Grid · 10', value: 'grid10' },
                                { label: 'Grid · 30', value: 'grid30' },
                                { label: 'Row', value: 'row' },
                            ]}
                        />
                    )}
                    <div className='vf-multiframe-pager'>
                        <Button
                            size='small'
                            icon={<LeftOutlined />}
                            disabled={expandedFrame !== null ? expandedFrame <= job.startFrame : safePage <= 0}
                            aria-label='Previous'
                            onClick={() => {
                                if (expandedFrame !== null) {
                                    jumpToFrame(expandedFrame - 1, false);
                                } else {
                                    setPage((p) => Math.max(0, p - 1));
                                }
                            }}
                        />
                        <span className='vf-multiframe-page-label'>{pageSummary}</span>
                        <Button
                            size='small'
                            icon={<RightOutlined />}
                            disabled={expandedFrame !== null ? expandedFrame >= job.stopFrame : safePage >= totalPages - 1}
                            aria-label='Next'
                            onClick={() => {
                                if (expandedFrame !== null) {
                                    jumpToFrame(expandedFrame + 1, false);
                                } else {
                                    setPage((p) => Math.min(totalPages - 1, p + 1));
                                }
                            }}
                        />
                    </div>
                </div>

                <div className='vf-multiframe-right'>
                    <span
                        className='vf-multiframe-hint'
                        title='Red dots: resize · Green dot: rotate (Yaw/Pitch/Roll, Shift=5°) · Inside box: move · Wheel: zoom · Drag empty/right-click: pan · Double-click view: fit'
                    >
                        Wheel zoom · Red resize · Green rotate
                    </span>
                    <Button
                        size='small'
                        type={showAxes ? 'primary' : 'default'}
                        icon={<CompassOutlined />}
                        title='Toggle RGB orientation arrows (+X Red, +Y Green, +Z Blue)'
                        onClick={() => setShowAxes((v) => !v)}
                    >
                        XYZ
                    </Button>
                    <Button
                        size='small'
                        icon={<AimOutlined />}
                        title='Reset Top/Side/Front zoom & pan (or double-click inside a view)'
                        aria-label='Reset zoom'
                        onClick={handleResetViews}
                    />
                    <Button
                        size='small'
                        icon={<UndoOutlined />}
                        disabled={undoLen === 0}
                        title='Undo (Ctrl+Z)'
                        aria-label='Undo'
                        onClick={() => {
                            setPendingRotDelta(null);
                            dispatch(undoActionAsync() as any);
                        }}
                    />
                    <Button
                        size='small'
                        icon={<RedoOutlined />}
                        disabled={redoLen === 0}
                        title='Redo (Ctrl+Shift+Z)'
                        aria-label='Redo'
                        onClick={() => {
                            setPendingRotDelta(null);
                            dispatch(redoActionAsync() as any);
                        }}
                    />
                    <Dropdown.Button
                        size='small'
                        type='primary'
                        icon={<DownOutlined />}
                        trigger={['click']}
                        menu={applyToAllMenu}
                        overlayClassName='vf-multiframe-popup vf-tools-auto-menu'
                        disabled={!canApplyToAll}
                        title={`Propagate F#${toolFrame} to all other frames (F#${toolFrame} itself stays untouched)`}
                        onClick={() => {
                            if (mf.clientID !== null) onRunTool('sync-size-heading', mf.clientID, toolFrame);
                        }}
                    >
                        <ColumnWidthOutlined />
                        {`Apply F#${toolFrame} to all`}
                    </Dropdown.Button>
                    <Dropdown
                        trigger={['click']}
                        menu={autoToolsMenu}
                        overlayClassName='vf-multiframe-popup vf-tools-auto-menu'
                        disabled={mf.clientID === null}
                    >
                        <Button size='small' icon={<ToolOutlined />} disabled={mf.clientID === null}>
                            Auto Tools
                            <DownOutlined />
                        </Button>
                    </Dropdown>
                </div>
            </div>

            <div className={`vf-multiframe-grid layout-${expandedFrame !== null ? 'single' : layout}`}>
                {catalog.length === 0 ? (
                    <div className='vf-multiframe-empty'>No 3D cuboids in this job yet.</div>
                ) : (
                    renderedFrames.map((f) => {
                        const tileState = frameBoxes.get(f) ?? null;
                        const status = mf.clientID !== null && tileState ?
                            getObjectFrameSizeStatus(mf.clientID, f) :
                            { severity: 'ok' as const, reasons: [] };
                        return (
                            <MultiFrameTile
                                key={f}
                                frame={f}
                                state={tileState}
                                cloud={clouds.get(f) ?? null}
                                loadingCloud={loadingFrames.has(f)}
                                isCurrent={f === currentFrame}
                                isEdited={manualEditedSet.has(f)}
                                expanded={expandedFrame === f}
                                sizeStatus={status}
                                zooms={activeZooms}
                                resetNonce={resetNonce}
                                appearance={appearance}
                                onZoomChange={handleZoomChange}
                                onToggleExpand={handleToggleExpand}
                                onSelect={(targetFrame) => jumpToFrame(targetFrame, false)}
                                onOpenFrame={(targetFrame) => jumpToFrame(targetFrame, true)}
                                onEditCommit={(targetFrame, newPoints, meta) => {
                                    void handleEditCommit(targetFrame, newPoints, meta);
                                }}
                            />
                        );
                    })
                )}
            </div>
        </div>
    ), document.body);
}
