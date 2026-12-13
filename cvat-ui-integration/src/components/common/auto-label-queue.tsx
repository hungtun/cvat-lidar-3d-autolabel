// Copyright (C) CVAT.ai Corporation
//
// SPDX-License-Identifier: MIT

// Auto label many tasks from the task list: select tasks (click, Ctrl/Shift+click or "Select all"), queue them,
// and the sidecar runs them one after another, uploading each task's boxes as soon as its run ends. The queue
// drawer shows every task's state; annotators review the uploaded boxes afterwards. The confirm dialog asks where
// the 2D detection runs (this server's CPU, a GPU on this computer, or a Colab cloud GPU), with the same choices and
// the same saved choice as the Auto Label dashboard.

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
import Radio from 'antd/lib/radio';
import Space from 'antd/lib/space';
import Table from 'antd/lib/table';
import Tag from 'antd/lib/tag';
import Text from 'antd/lib/typography/Text';
import { ThunderboltOutlined, UnorderedListOutlined } from '@ant-design/icons';
import CVATTooltip from 'components/common/cvat-tooltip';
import { getAutoLabelDashboardUrl } from 'components/common/auto-label-button';
import { CombinedState } from 'reducers';

type MergeMode = 'replace_auto_only' | 'safe_append';
type RunOn = 'cpu' | 'gpu' | 'cloud';
type ItemState = 'queued' | 'running' | 'uploading' | 'done' | 'failed' | 'cancelled';

export interface QueueItem {
    item_id: string;
    task_id: number;
    task_name: string;
    state: ItemState;
    merge_mode: MergeMode;
    run_on?: RunOn | null;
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

// ------------------------------------------------------------------------------------------- Where to run
// GET /api/run-modes says which of cpu / gpu / cloud can run now (app/modules/lidar_3d/run_modes.py). The words, the
// seconds per frame and the saved choice (localStorage, same origin) are the dashboard's (app/ui/app.js).

interface RunMode {
    id: RunOn;
    available: boolean;
    reason?: string;
    device_name?: string;
    gpu?: string;
    warm?: boolean;
    state?: 'off' | 'starting' | 'ready' | 'failed';
    error?: string | null;
    auto_stop_s?: number | null;
}

interface RunModes {
    default: RunOn;
    modes: RunMode[];
}

const RUN_ON_KEY = 'autolabel.runOn';
const RUN_ON: Record<RunOn, { title: string; desc: string; secPerFrame: number }> = {
    cpu: {
        title: 'This server (CPU)',
        desc: 'Works anywhere, but slowest, and finds a little less, so expect a few more boxes to add by hand.',
        secPerFrame: 26,
    },
    gpu: {
        title: 'GPU on this computer',
        desc: 'Finds the most objects, at no cost.',
        secPerFrame: 9.5,
    },
    cloud: {
        title: 'Cloud GPU',
        desc: 'Finds the most objects, fastest. Uses the team\'s Google Colab credits while the T4 is on: ' +
            'from when it\'s found until 15 minutes after the last run.',
        secPerFrame: 5.5,
    },
};
const RUN_ON_OFF: Record<string, string | Partial<Record<RunOn, string>>> = {
    not_configured: 'Not set up on this server.',
    helper_not_running: 'Needs the GPU helper, which isn\'t running.',
    no_gpu: 'This computer has no GPU the helper can use.',
    weights_missing: 'The GPU helper is missing the detector weights. Ask whoever runs the server to add them.',
    not_served: {
        gpu: 'The GPU helper here only connects to the cloud.',
        cloud: 'The GPU helper here isn\'t connected to the cloud.',
    },
};
const CLOUD_ERROR: Record<string, string> = {
    no_gpu_free: 'No T4 is free on Colab right now. Try again in a few minutes.',
    sign_in_expired: 'The GPU helper\'s Colab sign-in has expired. Ask whoever runs the helper to sign in again.',
    start_failed: 'Couldn\'t start the T4. Try again, or pick another option.',
};
const RUN_ON_SHORT: Record<RunOn, string> = { cpu: 'CPU', gpu: 'GPU', cloud: 'Cloud GPU' };

// Frames per task, from the task list the queue button sits on; the dialog's time estimate uses it.
const taskFrames = new Map<number, number>();

async function runModesApi(path = '', init?: RequestInit): Promise<RunModes> {
    const resp = await fetch(`${getAutoLabelDashboardUrl()}/api/run-modes${path}`, {
        headers: { 'Content-Type': 'application/json' },
        ...init,
    });
    let data: any = null;
    try {
        data = await resp.json();
    } catch (_error) {
        throw new Error('the auto-label service is not answering (it may be restarting)');
    }
    if (!resp.ok) {
        throw new Error(typeof data?.detail === 'string' ? data.detail : `${resp.status} ${resp.statusText}`);
    }
    if (!data || !Array.isArray(data.modes)) throw new Error('the auto-label service sent an unexpected reply');
    return data as RunModes;
}

function cloudState(mode: RunMode | undefined): RunMode['state'] | null {
    if (!mode || mode.id !== 'cloud' || !mode.available) return null;
    return mode.state || (mode.warm ? 'ready' : 'off');
}

// A cloud GPU can be picked only once a T4 is ready, so a queued task never sits waiting on Colab.
function canPick(mode: RunMode): boolean {
    return mode.available && (mode.id !== 'cloud' || cloudState(mode) === 'ready');
}

function offText(mode: RunMode): string {
    const r = RUN_ON_OFF[mode.reason ?? ''];
    if (!r) return 'Not available right now.';
    return typeof r === 'string' ? r : r[mode.id] ?? 'Not available right now.';
}

function savedRunOn(): string | null {
    try {
        return window.localStorage.getItem(RUN_ON_KEY);
    } catch (_error) {
        return null;
    }
}

function saveRunOn(id: RunOn): void {
    try {
        window.localStorage.setItem(RUN_ON_KEY, id);
    } catch (_error) {
        // storage off: the choice is only for this dialog
    }
}

function estimate(frames: number, id: RunOn): string {
    if (!frames) return '';
    const min = Math.max(1, Math.round((frames * RUN_ON[id].secPerFrame) / 60));
    return min >= 90 ? `About ${Math.round(min / 6) / 10} h for these tasks` : `About ${min} min for these tasks`;
}

interface RunOnPickerProps {
    frames: number;
    onChange: (id: RunOn | null) => void;
}

function RunOnPicker({ frames, onChange }: RunOnPickerProps): JSX.Element {
    const [modes, setModes] = useState<RunModes | null>(null);
    const [error, setError] = useState<string | null>(null);
    const [picked, setPicked] = useState<RunOn | null>(null);
    const [finding, setFinding] = useState(false);

    const choose = useCallback((id: RunOn | null, remember = false) => {
        setPicked(id);
        onChange(id);
        if (id && remember) saveRunOn(id);
    }, [onChange]);

    const load = useCallback(async (): Promise<RunModes | null> => {
        try {
            const next = await runModesApi();
            setModes(next);
            setError(null);
            return next;
        } catch (err) {
            setError(err instanceof Error ? err.message : String(err));
            return null;
        }
    }, []);

    useEffect(() => {
        load();
    }, [load]);

    // Keep the choice on a mode that can run: the saved one, else the server's default, else the first usable.
    useEffect(() => {
        if (!modes) return;
        const usable = modes.modes.filter(canPick).map((m) => m.id);
        if (picked && usable.includes(picked)) return;
        const saved = savedRunOn() as RunOn | null;
        if (saved && usable.includes(saved)) choose(saved);
        else if (usable.includes(modes.default)) choose(modes.default);
        else choose(usable[0] ?? null);
    }, [modes, picked, choose]);

    // While a T4 is being found, ask again every few seconds; pick it once it is ready.
    const cloud = modes?.modes.find((m) => m.id === 'cloud');
    const cloudNow = cloudState(cloud);
    useEffect(() => {
        if (cloudNow !== 'starting') {
            if (finding && cloudNow === 'ready') {
                setFinding(false);
                choose('cloud', true);
            } else if (finding && cloudNow === 'failed') {
                setFinding(false);
            }
            return undefined;
        }
        const timer = window.setTimeout(load, 4000);
        return () => window.clearTimeout(timer);
    }, [cloudNow, finding, load, choose]);

    const findT4 = useCallback(async () => {
        setFinding(true);
        try {
            setModes(await runModesApi('/cloud/start', { method: 'POST' }));
        } catch (err) {
            setFinding(false);
            setError(err instanceof Error ? err.message : String(err));
        }
    }, []);

    if (!modes) {
        return (
            <div style={{ opacity: 0.75 }}>
                {error ?
                    `Could not read where runs can happen (${error}); the server default will be used.` :
                    'Checking where runs can happen…'}
            </div>
        );
    }

    return (
        <fieldset className='cvat-autolabel-queue-run-on' style={{ border: 0, margin: 0, padding: 0 }}>
            <legend style={{ fontSize: 'inherit', fontWeight: 600, marginBottom: 4, border: 0 }}>Where to run</legend>
            {/* antd sets font-size 0 on a radio group (no gaps between button radios): give the text a size. */}
            <Radio.Group
                value={picked ?? undefined}
                onChange={(e) => choose(e.target.value as RunOn, true)}
                style={{ width: '100%', fontSize: 14 }}
            >
                <Space direction='vertical' size={6} style={{ width: '100%' }}>
                    {modes.modes.filter((m) => RUN_ON[m.id]).map((m) => {
                        const cs = cloudState(m);
                        const pickable = canPick(m);
                        const gpuName = m.gpu || 'T4';
                        const searching = cs === 'starting';
                        let desc = RUN_ON[m.id].desc;
                        if (!m.available) desc = offText(m);
                        else if (cs === 'failed') desc = CLOUD_ERROR[m.error ?? ''] ?? CLOUD_ERROR.start_failed;
                        const meta = pickable ? [
                            estimate(frames, m.id),
                            cs === 'ready' && m.auto_stop_s ?
                                `turns off if unused for ${Math.round(m.auto_stop_s / 60)} min` : '',
                        ].filter(Boolean).join(' · ') : '';
                        return (
                            <div key={m.id} style={{ opacity: m.available ? 1 : 0.55 }}>
                                <Radio value={m.id} disabled={!pickable}>
                                    <span style={{ fontWeight: 500 }}>{RUN_ON[m.id].title}</span>
                                    {cs === 'ready' && (
                                        <Tag color='green' style={{ marginLeft: 8 }}>{`${gpuName} ready`}</Tag>
                                    )}
                                </Radio>
                                <div style={{ paddingLeft: 24, opacity: 0.75, fontSize: 13 }}>
                                    <div>{desc}</div>
                                    {meta && <div>{meta}</div>}
                                    {m.available && !pickable && cs && (
                                        <Space size='small' style={{ marginTop: 4 }}>
                                            <Button
                                                size='small'
                                                onClick={findT4}
                                                disabled={searching}
                                                loading={searching}
                                            >
                                                {searching ? `Looking for a ${gpuName}…` : `Find a ${gpuName}`}
                                            </Button>
                                            <span>{`${searching ? 'Usually' : 'Takes'} about 2 minutes`}</span>
                                        </Space>
                                    )}
                                </div>
                            </div>
                        );
                    })}
                </Space>
            </Radio.Group>
            {picked === 'cloud' && (
                <div style={{ opacity: 0.75, marginTop: 6 }}>
                    If the T4 turns off while tasks wait, the next task finds one again first (about 2 minutes).
                </div>
            )}
            {error && <div style={{ color: '#c93f1a', marginTop: 6 }}>{error}</div>}
        </fieldset>
    );
}

export function openAutoLabelQueue(): void {
    window.dispatchEvent(new Event(OPEN_EVENT));
}

// Ask, then queue the tasks in the order given.
export function queueAutoLabel(taskIds: number[]): void {
    const ids = [...new Set(taskIds)];
    if (!ids.length) return;
    let replaceAuto = true;
    let runOn: RunOn | null = null;
    const frames = ids.every((id) => taskFrames.has(id)) ?
        ids.reduce((sum, id) => sum + (taskFrames.get(id) ?? 0), 0) : 0;
    const shown = ids.slice(0, 12).map((id) => `#${id}`).join(', ') + (ids.length > 12 ? ` and ${ids.length - 12} more` : '');
    Modal.confirm({
        title: ids.length === 1 ? `Auto label task #${ids[0]}?` : `Auto label ${ids.length} tasks?`,
        className: 'cvat-autolabel-queue-confirm',
        width: 560,
        content: (
            // Plain text: a static Modal does not get CVAT's theme, so Typography colours would be off.
            <Space direction='vertical' size='small'>
                <div>{ids.length === 1 ? `Task ${shown} joins the auto-label queue.` : `Tasks ${shown} join the auto-label queue.`}</div>
                <div style={{ opacity: 0.75 }}>
                    They run one after another with the default auto-label settings, and each task&apos;s boxes
                    are uploaded to CVAT as soon as its run ends. You can close this page; the queue keeps going.
                </div>
                <RunOnPicker frames={frames} onChange={(id) => { runOn = id; }} />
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
                    body: JSON.stringify({ task_ids: ids, merge_mode: mergeMode, ...(runOn ? { run_on: runOn } : {}) }),
                });
                const added = Array.isArray(res.added) ? res.added : [];
                const skippedIds = Array.isArray(res.skipped_task_ids) ? res.skipped_task_ids : [];
                const skipped = skippedIds.length ?
                    ` ${skippedIds.map((id) => `#${id}`).join(', ')} already in the queue.` : '';
                notification.success({
                    message: added.length ?
                        `${added.length} task(s) added to the auto-label queue` +
                        (runOn ? ` (${RUN_ON_SHORT[runOn]})` : '') :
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
    const currentTasks = useSelector((state: CombinedState) => state.tasks.current);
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
        for (const task of currentTasks ?? []) {
            if (typeof task?.id === 'number' && typeof task?.size === 'number') taskFrames.set(task.id, task.size);
        }
    }, [currentTasks]);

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
            title: 'Runs on',
            key: 'run_on',
            width: 100,
            render: (_: unknown, it: QueueItem) => (
                <Text type='secondary'>{it.run_on ? RUN_ON_SHORT[it.run_on] : 'Server default'}</Text>
            ),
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
