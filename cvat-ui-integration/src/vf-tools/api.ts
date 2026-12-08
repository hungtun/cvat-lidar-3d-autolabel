// Copyright (C) 2026 cvat-lidar-3d-autolabel contributors
//
// SPDX-License-Identifier: MIT

// Calls to the auto label sidecar's /api/tools (app/tools_api.py). Tools never write to CVAT: they
// return proposed boxes and a report; the UI previews them and applies what the person keeps.

import { useEffect, useState } from 'react';
import { getAutoLabelDashboardUrl } from 'components/common/auto-label-button';

export interface ToolBox {
    client_id: number;
    label: string;
    frame: number;
    points: number[];
    server_id?: number | null;
}

export interface ToolRequest {
    job_id: number;
    boxes: ToolBox[];
    frame?: number;
    frames?: number[];
    // Boxes the tool reads but does not change (app/tools_api.py).
    context?: ToolBox[];
    frame_range?: [number, number];
    options?: Record<string, unknown>;
}

export interface ToolProposal {
    client_id: number;
    frame: number;
    points: number[];
}

export type ToolReportRow = Record<string, unknown> & { client_id?: number; frame?: number; note?: string };

export interface ToolResponse {
    tool: string;
    job_id: number;
    proposals: ToolProposal[];
    report: ToolReportRow[];
    summary: string;
    elapsed_ms: number;
}

export interface ToolInfo {
    id: string;
    title: string;
    dev_only: boolean;
}

export interface SizeLimits {
    slack: number;
    source: string;
    classes: Record<string, { l: [number, number]; w: [number, number]; h: [number, number] }>;
    labels: Record<string, string | null>;
}

export class ToolError extends Error {}

// The first pass over a long track downloads every frame, so a tool may take a while.
const TOOL_TIMEOUT_MS = 120000;

function describeDetail(detail: unknown): string {
    if (typeof detail === 'string') return detail;
    // FastAPI validation errors: [{loc, msg}, ...]
    if (Array.isArray(detail)) {
        return detail.map((item) => {
            const loc = Array.isArray(item?.loc) ? item.loc.slice(1).join('.') : '';
            return loc ? `${loc}: ${item?.msg}` : String(item?.msg ?? item);
        }).join('; ');
    }
    return JSON.stringify(detail);
}

async function request<T>(path: string, init: RequestInit = {}, timeoutMs = 30000): Promise<T> {
    const controller = new AbortController();
    const timer = window.setTimeout(() => controller.abort(), timeoutMs);
    let response: Response;
    try {
        response = await fetch(`${getAutoLabelDashboardUrl()}${path}`, {
            credentials: 'same-origin',
            ...init,
            headers: { Accept: 'application/json', ...(init.headers ?? {}) },
            signal: controller.signal,
        });
    } catch (error) {
        throw new ToolError(controller.signal.aborted ?
            `The auto label service did not answer within ${Math.round(timeoutMs / 1000)} s.` :
            'The auto label service is not reachable.');
    } finally {
        window.clearTimeout(timer);
    }

    const text = await response.text();
    let body: any = null;
    try {
        body = text ? JSON.parse(text) : null;
    } catch (_error) {
        // While the sidecar restarts, the proxy answers with the CVAT page instead.
        throw new ToolError('The auto label service is not ready (it may be restarting). Try again in a few seconds.');
    }
    if (!response.ok) {
        throw new ToolError(body?.detail !== undefined ? describeDetail(body.detail) : `HTTP ${response.status}`);
    }
    return body as T;
}

let toolsPromise: Promise<ToolInfo[]> | null = null;
let toolsLoaded: ToolInfo[] | null = null;
const toolsListeners = new Set<() => void>();

function notifyToolsListeners(): void {
    toolsListeners.forEach((fn) => fn());
}

// Tools the sidecar offers. Fetched once per page; a failed fetch is retried on the next call.
export function listTools(): Promise<ToolInfo[]> {
    if (!toolsPromise) {
        toolsPromise = request<{ tools: ToolInfo[] }>('/api/tools').then(({ tools }) => {
            toolsLoaded = tools;
            notifyToolsListeners();
            return tools;
        }).catch((error) => {
            toolsPromise = null;
            throw error;
        });
    }
    return toolsPromise;
}

// The list as known now, without waiting (null until the first fetch answers).
export function loadedTools(): ToolInfo[] | null {
    return toolsLoaded;
}

export function useLoadedTools(): ToolInfo[] | null {
    const [tools, setTools] = useState<ToolInfo[] | null>(toolsLoaded);
    useEffect(() => {
        const update = (): void => setTools(toolsLoaded);
        toolsListeners.add(update);
        if (toolsLoaded !== tools) setTools(toolsLoaded);
        return () => { toolsListeners.delete(update); };
    }, []);
    return tools;
}

export function runTool(toolId: string, body: ToolRequest): Promise<ToolResponse> {
    return request<ToolResponse>(`/api/tools/${encodeURIComponent(toolId)}`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
    }, TOOL_TIMEOUT_MS);
}

export function getSizeLimits(labels: string[] = []): Promise<SizeLimits> {
    const query = new URLSearchParams();
    labels.forEach((label) => query.append('labels', label));
    const suffix = query.toString() ? `?${query.toString()}` : '';
    return request<SizeLimits>(`/api/tools/size-limits${suffix}`);
}
