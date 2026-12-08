// Copyright (C) CVAT.ai Corporation
//
// SPDX-License-Identifier: MIT

// Auto label many tasks from the task list: select tasks (click, Ctrl/Shift+click or "Select all"), queue them,
// and the sidecar runs them one after another, uploading each task's boxes as soon as its run ends. The queue
// drawer shows every task's state; annotators review the uploaded boxes afterwards.

import React, { useCallback, useEffect, useState } from 'react';
import { useSelector } from 'react-redux';
import { Link } from 'react-router-dom';
import Badge from 'antd/lib/badge';
import Button from 'antd/lib/button';
import Checkbox from 'antd/lib/checkbox';
import Drawer from 'antd/lib/drawer';
import Modal from 'antd/lib/modal';
import notification from 'antd/lib/notification';
import Progress from 'antd/lib/progress';
import Space from 'antd/lib/space';
import Table from 'antd/lib/table';
import Tag from 'antd/lib/tag';
import Text from 'antd/lib/typography/Text';
import { ThunderboltOutlined, UnorderedListOutlined } from '@ant-design/icons';
import CVATTooltip from 'components/common/cvat-tooltip';
import { getAutoLabelDashboardUrl } from 'components/common/auto-label-button';
import { CombinedState } from 'reducers';

type MergeMode = 'replace_auto_only' | 'safe_append';
type ItemState = 'queued' | 'running' | 'uploading' | 'done' | 'failed' | 'cancelled';

export interface QueueItem {
    item_id: string;
    task_id: number;
    task_name: string;
    state: ItemState;
    merge_mode: MergeMode;
    total_frames: number;
    processed_frames: number;
    generated_count: number;
    created_objects: number;
    replaced_objects: number;
    error: string | null;
}

const ACTIVE: ItemState[] = ['queued', 'running', 'uploading'];
const OPEN_EVENT = 'sual:open-autolabel-queue';
const CHANGED_EVENT = 'sual:autolabel-queue-changed';

async function queueApi<T>(path: string, init?: RequestInit): Promise<T> {
    const resp = await fetch(`${getAutoLabelDashboardUrl()}/api/batch${path}`, {
        headers: { 'Content-Type': 'application/json' },
        ...init,
    });
    const text = await resp.text();
    let data: any;
    try {
        data = text ? JSON.parse(text) : {};
    } catch (_error) {
        // While the service restarts, the proxy answers with CVAT's own HTML page instead.
        throw new Error('the auto-label service is not answering (it may be restarting); try again in a minute');
    }
    if (!data || typeof data !== 'object') {
        throw new Error('the auto-label service sent an unexpected reply');
    }
    if (resp.status === 404 && path === '') {
        throw new Error('the auto-label service has no queue yet; restart the cvat_autolabel container');
    }
    if (!resp.ok) {
        const detail = typeof data?.detail === 'string' ? data.detail : `${resp.status} ${resp.statusText}`;
        throw new Error(detail);
    }
    return data as T;
}

export function openAutoLabelQueue(): void {
    window.dispatchEvent(new Event(OPEN_EVENT));
}

// Ask, then queue the tasks in the order given.
export function queueAutoLabel(taskIds: number[]): void {
    const ids = [...new Set(taskIds)];
    if (!ids.length) return;
    let replaceAuto = true;
    const shown = ids.slice(0, 12).map((id) => `#${id}`).join(', ') + (ids.length > 12 ? ` and ${ids.length - 12} more` : '');
    Modal.confirm({
        title: ids.length === 1 ? `Auto label task #${ids[0]}?` : `Auto label ${ids.length} tasks?`,
        className: 'cvat-autolabel-queue-confirm',
        content: (
            // Plain text: a static Modal does not get CVAT's theme, so Typography colours would be off.
            <Space direction='vertical' size='small'>
                <div>{ids.length === 1 ? `Task ${shown} joins the auto-label queue.` : `Tasks ${shown} join the auto-label queue.`}</div>
                <div style={{ opacity: 0.75 }}>
                    They run one after another with the default settings, and each task&apos;s boxes are uploaded
                    to CVAT as soon as its run ends. You can close this page; the queue keeps going.
                </div>
                <Checkbox defaultChecked onChange={(e) => { replaceAuto = e.target.checked; }}>
                    Replace earlier auto-labels (boxes drawn or corrected by hand are always kept)
                </Checkbox>
            </Space>
        ),
        okText: ids.length === 1 ? 'Add to queue' : `Add ${ids.length} tasks to queue`,
        cancelText: 'Cancel',
        onOk: async () => {
            try {
                const mergeMode: MergeMode = replaceAuto ? 'replace_auto_only' : 'safe_append';
                const res = await queueApi<{ added?: QueueItem[]; skipped_task_ids?: number[] }>('', {
                    method: 'POST',
                    body: JSON.stringify({ task_ids: ids, merge_mode: mergeMode }),
                });
                const added = Array.isArray(res.added) ? res.added : [];
                const skippedIds = Array.isArray(res.skipped_task_ids) ? res.skipped_task_ids : [];
                const skipped = skippedIds.length ?
                    ` ${skippedIds.map((id) => `#${id}`).join(', ')} already in the queue.` : '';
                notification.success({
                    message: added.length ?
                        `${added.length} task(s) added to the auto-label queue` :
                        'Nothing added to the auto-label queue',
                    description: (
                        <>
                            {skipped.trim() && <div>{skipped.trim()}</div>}
                            <Button type='link' size='small' style={{ padding: 0 }} onClick={openAutoLabelQueue}>
                                Show queue
                            </Button>
                        </>
                    ),
                });
                window.dispatchEvent(new Event(CHANGED_EVENT));
            } catch (error) {
                notification.error({
                    message: 'Could not queue auto-labeling',
                    description: error instanceof Error ? error.message : String(error),
                });
            }
        },
    });
}

const STATE_TAG: Record<ItemState, { color: string; text: string }> = {
    queued: { color: 'default', text: 'Waiting' },
    running: { color: 'processing', text: 'Running' },
    uploading: { color: 'processing', text: 'Uploading' },
    done: { color: 'success', text: 'Uploaded' },
    failed: { color: 'error', text: 'Failed' },
    cancelled: { color: 'warning', text: 'Cancelled' },
};

function resultText(item: QueueItem): string {
    if (item.state === 'failed') return item.error ?? 'Failed';
    if (item.state === 'done') {
        return `${item.created_objects} object(s) uploaded` +
            (item.replaced_objects ? `, ${item.replaced_objects} earlier auto-label(s) replaced` : '');
    }
    if (item.state === 'running' && item.generated_count) return `${item.generated_count} box(es) so far`;
    return '';
}

// Top bar of the task list: "Auto label N selected" and the queue drawer.
function AutoLabelQueueButton(): JSX.Element {
    const selectedIds = useSelector((state: CombinedState) => state.tasks.selected);
    const [open, setOpen] = useState(false);
    const [items, setItems] = useState<QueueItem[]>([]);
    const [loadError, setLoadError] = useState<string | null>(null);

    const refresh = useCallback(async (): Promise<void> => {
        try {
            const res = await queueApi<{ items?: QueueItem[] }>('');
            if (!Array.isArray(res.items)) throw new Error('the auto-label service sent an unexpected reply');
            setItems(res.items);
            setLoadError(null);
        } catch (error) {
            setLoadError(error instanceof Error ? error.message : String(error));
        }
    }, []);

    const active = items.filter((it) => ACTIVE.includes(it.state)).length;

    useEffect(() => {
        refresh();
        const onOpen = (): void => { setOpen(true); refresh(); };
        const onChanged = (): void => { refresh(); };
        window.addEventListener(OPEN_EVENT, onOpen);
        window.addEventListener(CHANGED_EVENT, onChanged);
        return () => {
            window.removeEventListener(OPEN_EVENT, onOpen);
            window.removeEventListener(CHANGED_EVENT, onChanged);
        };
    }, [refresh]);

    // Poll while the drawer is open or something is still running; otherwise stay quiet.
    useEffect(() => {
        if (!open && !active) return undefined;
        const timer = window.setInterval(refresh, open ? 2000 : 5000);
        return () => window.clearInterval(timer);
    }, [open, active, refresh]);

    const cancel = useCallback(async (item: QueueItem) => {
        try {
            await queueApi(`/${encodeURIComponent(item.item_id)}/cancel`, { method: 'POST' });
        } catch (error) {
            notification.error({ message: 'Could not cancel', description: String(error) });
        }
        refresh();
    }, [refresh]);

    const clearFinished = useCallback(async () => {
        try {
            await queueApi('/clear', { method: 'POST' });
        } catch (error) {
            notification.error({ message: 'Could not clear the list', description: String(error) });
        }
        refresh();
    }, [refresh]);

    const columns = [
        {
            title: 'Task',
            key: 'task',
            render: (_: unknown, it: QueueItem) => (
                <Link to={`/tasks/${it.task_id}`} onClick={() => setOpen(false)}>
                    {`#${it.task_id}${it.task_name ? ` ${it.task_name}` : ''}`}
                </Link>
            ),
        },
        {
            title: 'State',
            key: 'state',
            width: 110,
            render: (_: unknown, it: QueueItem) => <Tag color={STATE_TAG[it.state].color}>{STATE_TAG[it.state].text}</Tag>,
        },
        {
            title: 'Progress',
            key: 'progress',
            width: 150,
            render: (_: unknown, it: QueueItem) => (
                it.total_frames ? (
                    <Progress
                        size='small'
                        percent={Math.round((100 * it.processed_frames) / it.total_frames)}
                        status={it.state === 'failed' ? 'exception' : undefined}
                        format={() => `${it.processed_frames}/${it.total_frames}`}
                    />
                ) : null
            ),
        },
        {
            title: 'Result',
            key: 'result',
            render: (_: unknown, it: QueueItem) => (
                <Text type={it.state === 'failed' ? 'danger' : 'secondary'}>{resultText(it)}</Text>
            ),
        },
        {
            title: '',
            key: 'actions',
            width: 80,
            render: (_: unknown, it: QueueItem) => (
                it.state === 'queued' || it.state === 'running' ? (
                    <Button size='small' type='link' danger onClick={() => cancel(it)}>
                        {it.state === 'queued' ? 'Remove' : 'Stop'}
                    </Button>
                ) : null
            ),
        },
    ];

    return (
        <>
            <CVATTooltip
                overlay={selectedIds.length ?
                    'Queue the selected tasks for auto-labeling; they run one after another' :
                    'Select tasks first: click, Ctrl+click or Shift+click a task, or use "Select all"'}
            >
                {/* The task list clears its selection on any mousedown outside it: keep it for this button. */}
                <span onMouseDown={(event) => event.stopPropagation()}>
                    <Button
                        type='primary'
                        icon={<ThunderboltOutlined />}
                        className='cvat-autolabel-queue-selected-button'
                        disabled={!selectedIds.length}
                        onClick={() => queueAutoLabel(selectedIds)}
                    >
                        {selectedIds.length ? `Auto label ${selectedIds.length} selected` : 'Auto label'}
                    </Button>
                </span>
            </CVATTooltip>
            <CVATTooltip overlay={active ? `Auto-label queue: ${active} waiting or running` : 'Auto-label queue'}>
                {/* The count sits inside the button: the task list's top bar scrolls, so it clips anything outside. */}
                <Button
                    icon={<UnorderedListOutlined />}
                    className='cvat-autolabel-queue-button'
                    aria-label={active ? `Auto-label queue, ${active} waiting or running` : 'Auto-label queue'}
                    onClick={() => { setOpen(true); refresh(); }}
                >
                    {/* White text set here: the app theme's light-solid text token is almost transparent. */}
                    {active ? <Badge count={active} size='small' color='var(--lg-signal, #c93f1a)' style={{ color: '#f4f1ea' }} /> : null}
                </Button>
            </CVATTooltip>
            <Drawer
                title='Auto-label queue'
                placement='right'
                width='min(92vw, 820px)'
                open={open}
                onClose={() => setOpen(false)}
                extra={(
                    <Button
                        size='small'
                        onClick={clearFinished}
                        disabled={!items.some((it) => !ACTIVE.includes(it.state))}
                    >
                        Clear finished
                    </Button>
                )}
            >
                {loadError && <Text type='danger'>{`Could not load the queue: ${loadError}`}</Text>}
                <Table
                    size='small'
                    rowKey='item_id'
                    columns={columns}
                    dataSource={items}
                    pagination={false}
                    locale={{ emptyText: 'Nothing queued. Select tasks in the list, then press "Auto label".' }}
                />
            </Drawer>
        </>
    );
}

// A fault in these buttons must never take the task list down with it: show nothing instead.
class QueueErrorBoundary extends React.Component<{ children: React.ReactNode }, { failed: boolean }> {
    constructor(props: { children: React.ReactNode }) {
        super(props);
        this.state = { failed: false };
    }

    static getDerivedStateFromError(): { failed: boolean } {
        return { failed: true };
    }

    componentDidCatch(error: unknown): void {
        // eslint-disable-next-line no-console
        console.error('Auto-label queue buttons failed', error);
    }

    render(): React.ReactNode {
        const { failed } = this.state;
        const { children } = this.props;
        return failed ? null : children;
    }
}

function SafeAutoLabelQueueButton(): JSX.Element {
    return (
        <QueueErrorBoundary>
            <AutoLabelQueueButton />
        </QueueErrorBoundary>
    );
}

export default React.memo(SafeAutoLabelQueueButton);
