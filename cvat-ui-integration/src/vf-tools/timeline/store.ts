// Copyright (C) 2026 cvat-lidar-3d-autolabel contributors
//
// SPDX-License-Identifier: MIT

// Reactive store holding per-frame size limit reports for the open 3D job, recomputed with a
// 300 ms debounce whenever annotations change.

import { useEffect, useState } from 'react';
import { useSelector } from 'react-redux';
import { DimensionType, Job } from 'cvat-core-wrapper';

import { getCVATStore } from 'cvat-store';
import { CombinedState } from 'reducers';
import {
    emptyJobSizeReport,
    evaluateExportedAnnotations,
    ExportedCollectionLike,
    fetchSizeLimitsForJob,
    JobSizeReport,
    labelNamesMap,
    ObjectFrameSizeStatus,
} from '../limits';

export interface TimelineSnapshot {
    report: JobSizeReport;
    error: string | null;
    loading: boolean;
}

const DEBOUNCE_MS = 300;
const OK_STATUS: ObjectFrameSizeStatus = { severity: 'ok', reasons: [] };

let snapshot: TimelineSnapshot = {
    report: emptyJobSizeReport('idle'),
    error: null,
    loading: false,
};

const listeners = new Set<() => void>();
let debounceTimer: number | null = null;
let generation = 0;

function emit(): void {
    listeners.forEach((listener) => listener());
}

export function getTimelineSnapshot(): TimelineSnapshot {
    return snapshot;
}

export function subscribeTimeline(listener: () => void): () => void {
    listeners.add(listener);
    return () => {
        listeners.delete(listener);
    };
}

export function useSizeTimeline(): TimelineSnapshot {
    const [state, setState] = useState<TimelineSnapshot>(() => snapshot);
    useEffect(() => {
        setState(snapshot);
        return subscribeTimeline(() => setState(snapshot));
    }, []);
    return state;
}

export function getObjectFrameSizeStatus(clientID: number, frame: number): ObjectFrameSizeStatus {
    return snapshot.report.byObjectFrame.get(`${clientID}:${frame}`) ?? OK_STATUS;
}

async function computeForJob(job: Job, runId: number): Promise<void> {
    if (job.dimension !== DimensionType.DIMENSION_3D) {
        snapshot = { report: emptyJobSizeReport('2d'), error: null, loading: false };
        emit();
        return;
    }

    snapshot = { ...snapshot, loading: true };
    emit();

    try {
        const [exported, limits] = await Promise.all([
            job.annotations.export() as Promise<ExportedCollectionLike>,
            fetchSizeLimitsForJob(job),
        ]);
        if (runId !== generation) return;
        const labelsById = labelNamesMap(job.labels || []);
        const report = evaluateExportedAnnotations(exported, labelsById, limits);
        snapshot = { report, error: null, loading: false };
    } catch (error) {
        if (runId !== generation) return;
        snapshot = {
            report: emptyJobSizeReport('error'),
            error: error instanceof Error ? error.message : String(error),
            loading: false,
        };
    }
    emit();
}

export function scheduleTimelineRefresh(delayMs = DEBOUNCE_MS): void {
    if (debounceTimer !== null) {
        window.clearTimeout(debounceTimer);
        debounceTimer = null;
    }
    const state = getCVATStore().getState() as CombinedState;
    const job = state.annotation.job.instance;
    const initialized = state.annotation.annotations.initialized;
    if (!job || !initialized || job.dimension !== DimensionType.DIMENSION_3D) {
        generation += 1;
        snapshot = { report: emptyJobSizeReport('inactive'), error: null, loading: false };
        emit();
        return;
    }
    const runId = ++generation;
    if (delayMs <= 0) {
        void computeForJob(job, runId);
        return;
    }
    debounceTimer = window.setTimeout(() => {
        debounceTimer = null;
        void computeForJob(job, runId);
    }, delayMs);
}

export function refreshSizeTimeline(): void {
    scheduleTimelineRefresh(0);
}

// Mounted once in VfToolsHost. Recomputes the size report whenever annotations or history change.
export function useSizeTimelineSync(): void {
    const job = useSelector((state: CombinedState) => state.annotation.job.instance);
    const initialized = useSelector((state: CombinedState) => state.annotation.annotations.initialized);
    const states = useSelector((state: CombinedState) => state.annotation.annotations.states);
    const undoCount = useSelector((state: CombinedState) => state.annotation.annotations.history.undo.length);
    const redoCount = useSelector((state: CombinedState) => state.annotation.annotations.history.redo.length);
    const labels = useSelector((state: CombinedState) => state.annotation.job.labels);

    useEffect(() => {
        scheduleTimelineRefresh(DEBOUNCE_MS);
    }, [job, initialized, states, undoCount, redoCount, labels]);

    useEffect(() => () => {
        if (debounceTimer !== null) {
            window.clearTimeout(debounceTimer);
            debounceTimer = null;
        }
        generation += 1;
    }, []);
}
