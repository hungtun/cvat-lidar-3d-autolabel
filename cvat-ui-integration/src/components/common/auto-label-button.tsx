// Copyright (C) CVAT.ai Corporation
//
// SPDX-License-Identifier: MIT

import React, { useCallback, useEffect, useState } from 'react';
import Button from 'antd/lib/button';
import Drawer from 'antd/lib/drawer';
import Modal from 'antd/lib/modal';
import Space from 'antd/lib/space';
import {
    ExportOutlined,
    FieldTimeOutlined,
    ReloadOutlined,
    SafetyCertificateOutlined,
    ThunderboltOutlined,
} from '@ant-design/icons';
import { useDispatch } from 'react-redux';
import { Job } from 'cvat-core-wrapper';
import CVATTooltip from 'components/common/cvat-tooltip';
import { activateObject, changeFrameAsync } from 'actions/annotation-actions';
import { getCVATStore } from 'cvat-store';

const DEFAULT_DASHBOARD_URL = '/autolabel';

export function getAutoLabelDashboardUrl(): string {
    let runtimeOverride: string | null = null;
    try {
        runtimeOverride = window.localStorage.getItem('sual_dashboard_url');
    } catch (_error) {
        runtimeOverride = null;
    }

    const envUrl = (
        typeof process !== 'undefined' &&
        process.env &&
        process.env.REACT_APP_AUTOLABEL_DASHBOARD_URL
    ) || DEFAULT_DASHBOARD_URL;

    return String(runtimeOverride || envUrl || DEFAULT_DASHBOARD_URL).trim().replace(/\/+$/, '');
}

// Each CVAT button opens one part of the dashboard (?view=); no view = everything.
export type DashboardView = 'label' | 'qc' | 'timing';

export function buildAutoLabelDashboardUrl(
    taskId?: number | null,
    jobId?: number | null,
    view?: DashboardView,
): string {
    const params = new URLSearchParams();
    if (typeof taskId === 'number' && Number.isFinite(taskId)) {
        params.set('task_id', String(taskId));
    }
    if (typeof jobId === 'number' && Number.isFinite(jobId)) {
        params.set('job_id', String(jobId));
    }
    if (view) {
        params.set('view', view);
    }
    const query = params.toString();
    const baseUrl = getAutoLabelDashboardUrl();
    return query ? `${baseUrl}/?${query}` : `${baseUrl}/`;
}

function hasUnsavedJobChanges(jobInstance?: Job): boolean {
    return Boolean(
        jobInstance &&
        typeof jobInstance.annotations?.hasUnsavedChanges === 'function' &&
        jobInstance.annotations.hasUnsavedChanges(),
    );
}

export function openAutoLabelDashboard(
    taskId?: number | null,
    jobId?: number | null,
    jobInstance?: Job,
): void {
    const url = buildAutoLabelDashboardUrl(taskId, jobId);
    if (hasUnsavedJobChanges(jobInstance)) {
        Modal.confirm({
            title: 'Unsaved annotations in CVAT',
            content: (
                'You have unsaved changes in this job. Save in CVAT (Ctrl+S) before uploading ' +
                'auto-labels so your manual edits are preserved. Open Auto Label Dashboard anyway?'
            ),
            okText: 'Open Auto Label',
            cancelText: 'Cancel',
            onOk: () => {
                window.open(url, 'sual_dashboard');
            },
        });
        return;
    }

    window.open(url, 'sual_dashboard');
}

interface PanelSpec {
    name: string;
    icon: JSX.Element;
    tooltip: string;
    width: string;
    // Ask to save first: the panel reads the job's saved boxes from the server.
    needsSavedJob: boolean;
}

const PANELS: Record<DashboardView, PanelSpec> = {
    label: {
        name: 'Auto Label',
        icon: <ThunderboltOutlined />,
        tooltip: 'Run auto-labeling and upload the boxes to this job',
        width: 'min(92vw, 880px)',
        needsSavedJob: true,
    },
    qc: {
        name: 'Auto QC',
        icon: <SafetyCertificateOutlined />,
        tooltip: 'Check this job\'s boxes: size, floating / sunk, duplicates, flips',
        width: 'min(92vw, 640px)',
        needsSavedJob: true,
    },
    timing: {
        name: 'Timing',
        icon: <FieldTimeOutlined />,
        tooltip: 'Review time per box in this job',
        width: 'min(92vw, 760px)',
        needsSavedJob: false,
    },
};

interface Props {
    taskId: number;
    jobId?: number | null;
    jobInstance?: Job;
    variant: 'annotation' | 'task';
}

function AutoLabelButton(props: Readonly<Props>): JSX.Element {
    const {
        taskId,
        jobId,
        jobInstance,
        variant,
    } = props;

    // Auto QC and Timing work on one job, so they only appear inside a job.
    const views: DashboardView[] = variant === 'annotation' ? ['label', 'qc', 'timing'] : ['label'];

    const [openView, setOpenView] = useState<DashboardView | null>(null);
    // Panels stay mounted once opened so a run or report survives closing the drawer.
    const [mounted, setMounted] = useState<Record<DashboardView, boolean>>({ label: false, qc: false, timing: false });
    const [uploadCompleted, setUploadCompleted] = useState(false);

    const dispatch = useDispatch();

    // Auto QC issue list: jump to the issue's frame and select its box.
    const jumpToObject = useCallback(async (frame: number, serverId: number | null): Promise<void> => {
        setOpenView(null);
        await dispatch(changeFrameAsync(frame) as any);
        if (serverId === null) {
            return;
        }
        const { states } = getCVATStore().getState().annotation.annotations;
        const target = states.find((objectState: any) => objectState.serverID === serverId);
        if (target) {
            dispatch(activateObject(target.clientID, null, null) as any);
        }
    }, [dispatch]);

    useEffect(() => {
        const onMessage = (event: MessageEvent): void => {
            if (event.origin !== window.location.origin) {
                return;
            }
            const { data } = event;
            if (!data || typeof data !== 'object') {
                return;
            }
            if (data.type === 'sual:upload_complete') {
                setUploadCompleted(true);
            } else if (data.type === 'sual:reload_cvat') {
                window.location.reload();
            } else if (data.type === 'sual:goto' && variant === 'annotation' && Number.isInteger(data.frame)) {
                const serverId = Number.isInteger(data.serverId) ? data.serverId : null;
                jumpToObject(data.frame, serverId);
            }
        };
        window.addEventListener('message', onMessage);
        return () => window.removeEventListener('message', onMessage);
    }, [jumpToObject, variant]);

    const showPanel = useCallback((view: DashboardView) => {
        setMounted((prev) => (prev[view] ? prev : { ...prev, [view]: true }));
        setOpenView(view);
    }, []);

    const handleClick = useCallback((view: DashboardView) => {
        const { name, needsSavedJob } = PANELS[view];
        if (needsSavedJob && hasUnsavedJobChanges(jobInstance)) {
            Modal.confirm({
                title: 'Unsaved annotations in CVAT',
                content: view === 'label' ? (
                    'You have unsaved changes in this job. Save in CVAT (Ctrl+S) before uploading ' +
                    'auto-labels so your manual edits are preserved. Open Auto Label anyway?'
                ) : (
                    'You have unsaved changes in this job. Auto QC checks the boxes saved on the server, ' +
                    'so save in CVAT (Ctrl+S) first to include your edits. Open Auto QC anyway?'
                ),
                okText: `Open ${name}`,
                cancelText: 'Cancel',
                onOk: () => showPanel(view),
            });
            return;
        }

        showPanel(view);
    }, [jobInstance, showPanel]);

    const handleReloadCvat = useCallback(() => {
        window.location.reload();
    }, []);

    const jobLabel = jobId ? `Task #${taskId} / Job #${jobId}` : `Task #${taskId}`;

    return (
        <>
            {views.map((view) => {
                const { name, icon, tooltip } = PANELS[view];
                return variant === 'annotation' ? (
                    <CVATTooltip key={view} overlay={tooltip}>
                        <Button
                            type='link'
                            className={
                                `cvat-annotation-header-autolabel-button cvat-annotation-header-button cvat-sual-${view}-button`
                            }
                            aria-label={name}
                            onClick={() => handleClick(view)}
                        >
                            {icon}
                            <span>{name}</span>
                        </Button>
                    </CVATTooltip>
                ) : (
                    <CVATTooltip key={view} overlay={tooltip}>
                        <Button
                            type='primary'
                            size='middle'
                            icon={icon}
                            className='cvat-task-page-autolabel-button'
                            onClick={() => handleClick(view)}
                        >
                            {name}
                        </Button>
                    </CVATTooltip>
                );
            })}
            {views.filter((view) => mounted[view]).map((view) => {
                const { name, width } = PANELS[view];
                const url = buildAutoLabelDashboardUrl(taskId, jobId, view);
                return (
                    <Drawer
                        key={view}
                        title={`${name} — ${jobLabel}`}
                        placement='right'
                        width={width}
                        open={openView === view}
                        onClose={() => setOpenView(null)}
                        destroyOnClose={false}
                        zIndex={1050}
                        styles={{
                            body: {
                                padding: 0,
                                overflow: 'hidden',
                            },
                        }}
                        extra={(
                            <Space size='small'>
                                {view === 'label' && (
                                    <Button
                                        size='small'
                                        type={uploadCompleted ? 'primary' : 'default'}
                                        icon={<ReloadOutlined />}
                                        onClick={handleReloadCvat}
                                    >
                                        {uploadCompleted ? 'Reload to show new labels' : 'Reload CVAT'}
                                    </Button>
                                )}
                                <Button
                                    size='small'
                                    icon={<ExportOutlined />}
                                    onClick={() => window.open(url, `sual_dashboard_${view}`)}
                                >
                                    Open in new tab
                                </Button>
                            </Space>
                        )}
                    >
                        <iframe
                            title={name}
                            src={url}
                            style={{
                                width: '100%',
                                height: '100%',
                                border: 'none',
                                display: 'block',
                            }}
                        />
                    </Drawer>
                );
            })}
        </>
    );
}

export default React.memo(AutoLabelButton);
