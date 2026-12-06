// Copyright (C) 2026 cvat-lidar-3d-autolabel contributors
//
// SPDX-License-Identifier: MIT

// Shared preview of a tool's result: a summary line, one row per box with a checkbox, and
// "Apply N frame(s)". Nothing is written until Apply; Apply is one undo step.

import React, { useMemo, useState } from 'react';
import Modal from 'antd/lib/modal';
import Table, { ColumnsType } from 'antd/lib/table';
import Button from 'antd/lib/button';
import Typography from 'antd/lib/typography';

import { ToolProposal, ToolReportRow } from './api';

export interface PreviewRow {
    key: string;
    clientID: number;
    frame: number;
    label: string;
    proposal: ToolProposal | null;
    report: ToolReportRow | null;
    defaultSelected?: boolean;
}

export interface PreviewData {
    title: string;
    summary: string;
    rows: PreviewRow[];
    elapsedMs: number;
}

interface Props {
    data: PreviewData;
    applying: boolean;
    onApply(rows: PreviewRow[]): void;
    onCancel(): void;
}

function pointsCell(report: ToolReportRow | null): string {
    if (!report || report.points_before === undefined) return '';
    return report.points_after === undefined ?
        String(report.points_before) : `${report.points_before} → ${report.points_after}`;
}

function pitchRollCell(report: ToolReportRow | null): string {
    if (!report) return '';
    if (typeof report.pitch_roll === 'string') return report.pitch_roll;
    if (typeof report.pitch === 'number' && typeof report.roll === 'number') {
        return `${report.pitch.toFixed(1)}° / ${report.roll.toFixed(1)}°`;
    }
    return '';
}

function has(rows: PreviewRow[], field: string): boolean {
    return rows.some((row) => row.report && row.report[field] !== undefined && row.report[field] !== null);
}

export default function PreviewDialog(props: Props): JSX.Element {
    const {
        data, applying, onApply, onCancel,
    } = props;
    const defaultChecked = useMemo(
        () => data.rows.filter((row) => row.proposal && row.defaultSelected !== false),
        [data],
    );
    const [selected, setSelected] = useState<React.Key[]>(() => defaultChecked.map((row) => row.key));

    const columns: ColumnsType<PreviewRow> = [
        {
            title: 'Object',
            key: 'object',
            render: (_, row) => `#${row.clientID} ${row.label}`,
        },
        { title: 'Frame', dataIndex: 'frame', key: 'frame' },
    ];
    // Optional columns appear when a tool reports the field.
    if (has(data.rows, 'points_before')) {
        columns.push({ title: 'Points in box', key: 'points', render: (_, row) => pointsCell(row.report) });
    }
    if (has(data.rows, 'quality')) {
        columns.push({ title: 'Quality', key: 'quality', render: (_, row) => String(row.report?.quality ?? '') });
    }
    if (has(data.rows, 'issue')) {
        columns.push({ title: 'Issue', key: 'issue', render: (_, row) => String(row.report?.issue ?? '') });
    }
    if (has(data.rows, 'ground')) {
        columns.push({ title: 'Ground', key: 'ground', render: (_, row) => String(row.report?.ground ?? '') });
    }
    if (has(data.rows, 'dz')) {
        columns.push({
            title: 'Δz',
            key: 'dz',
            render: (_, row) => (typeof row.report?.dz === 'number' ? `${row.report.dz >= 0 ? '+' : ''}${row.report.dz.toFixed(2)} m` : ''),
        });
    }
    if (has(data.rows, 'pitch') || has(data.rows, 'pitch_roll')) {
        columns.push({ title: 'Pitch / roll', key: 'pitch-roll', render: (_, row) => pitchRollCell(row.report) });
    }
    if (has(data.rows, 'size')) {
        columns.push({ title: 'Size', key: 'size', render: (_, row) => String(row.report?.size ?? '') });
    }
    if (has(data.rows, 'speed')) {
        columns.push({
            title: 'Speed',
            key: 'speed',
            render: (_, row) => (row.report?.speed !== undefined ? `${row.report.speed} m/s` : ''),
        });
    }
    if (has(data.rows, 'heading_change')) {
        columns.push({
            title: 'Turn',
            key: 'turn',
            render: (_, row) => (row.report?.heading_change !== undefined ? `${row.report.heading_change}°` : ''),
        });
    }
    if (has(data.rows, 'note')) {
        columns.push({ title: 'Note', key: 'note', render: (_, row) => String(row.report?.note ?? '') });
    }

    const chosen = data.rows.filter((row) => row.proposal && selected.includes(row.key));
    const objects = new Set(chosen.map((row) => row.clientID)).size;
    const applyLabel = objects > 1 ? `Apply ${chosen.length} box(es)` : `Apply ${chosen.length} frame(s)`;

    return (
        <Modal
            open
            zIndex={1040}
            width={760}
            className='vf-tools-preview'
            title={data.title}
            onCancel={applying ? undefined : onCancel}
            maskClosable={!applying}
            footer={[
                <Button key='cancel' onClick={onCancel} disabled={applying}>Cancel</Button>,
                <Button
                    key='apply'
                    type='primary'
                    disabled={!chosen.length}
                    loading={applying}
                    onClick={() => onApply(chosen)}
                >
                    {applyLabel}
                </Button>,
            ]}
        >
            <Typography.Paragraph className='vf-tools-preview-summary'>
                {data.summary}
                <Typography.Text type='secondary'>{` (${(data.elapsedMs / 1000).toFixed(1)} s)`}</Typography.Text>
            </Typography.Paragraph>
            <Table<PreviewRow>
                size='small'
                rowKey='key'
                columns={columns}
                dataSource={data.rows}
                pagination={false}
                scroll={{ y: '50vh' }}
                rowSelection={{
                    selectedRowKeys: selected,
                    onChange: setSelected,
                    getCheckboxProps: (row) => ({ disabled: !row.proposal }),
                }}
            />
        </Modal>
    );
}
