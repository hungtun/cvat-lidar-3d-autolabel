// Copyright (C) 2026 cvat-lidar-3d-autolabel contributors
//
// SPDX-License-Identifier: MIT

// CheckID review panel docked inside Global Map + floating inspection bar over the viewport.

import React, { useMemo, useState } from 'react';
import Button from 'antd/lib/button';
import Tabs from 'antd/lib/tabs';
import Tag from 'antd/lib/tag';
import Spin from 'antd/lib/spin';
import {
    CameraOutlined,
    CaretRightOutlined,
    CheckOutlined,
    CloseOutlined,
    EyeOutlined,
    LinkOutlined,
    PauseOutlined,
    ReloadOutlined,
    RollbackOutlined,
} from '@ant-design/icons';

import CVATTooltip from 'components/common/cvat-tooltip';
import {
    CheckIdChain,
    CheckIdDecision,
    CheckIdPair,
    CheckIdResult,
    InspectedPairOverlay,
} from './types';
import './check-id.scss';

interface PanelProps {
    result: CheckIdResult | null;
    loading: boolean;
    error: string | null;
    decisions: Record<string, CheckIdDecision>;
    activePairId: string | null;
    mergingId: string | null;
    onRefresh(): void;
    onClose(): void;
    onCheckPair(pair: CheckIdPair): void;
    onMergePair(pair: CheckIdPair): void;
    onRejectPair(pair: CheckIdPair): void;
    onDismissChain(chain: CheckIdChain): void;
    onRestoreDecision(key: string): void;
}

interface InspectBarProps {
    overlay: InspectedPairOverlay;
    playing: boolean;
    merging: boolean;
    onPlayLink(): void;
    onToggleNearby(): void;
    onMerge(): void;
    onReject(): void;
    onViewCamera(frame: number, clientID: number): void;
    onClose(): void;
}

export function CheckIdPanel(props: PanelProps): JSX.Element {
    const {
        result,
        loading,
        error,
        decisions,
        activePairId,
        mergingId,
        onRefresh,
        onClose,
        onCheckPair,
        onMergePair,
        onRejectPair,
        onDismissChain,
        onRestoreDecision,
    } = props;
    const [tab, setTab] = useState<'review' | 'reviewed'>('review');

    const { openPairs, openChains, reviewedEntries } = useMemo(() => {
        const pairs = result?.pairs ?? [];
        const chains = result?.chains ?? [];

        const chainPairIds = new Set<string>();
        const activeChains = chains.filter((c) => !decisions[c.id]);
        activeChains.forEach((c) => c.pair_ids.forEach((pid) => chainPairIds.add(pid)));

        const unreviewedPairs = pairs.filter((p) => !decisions[p.id]);
        const standalonePairs = unreviewedPairs.filter((p) => !chainPairIds.has(p.id));
        const pairById = new Map(pairs.map((p) => [p.id, p]));

        const chainViews = activeChains
            .map((c) => ({
                chain: c,
                pairs: c.pair_ids
                    .map((pid) => pairById.get(pid))
                    .filter((p): p is CheckIdPair => Boolean(p && !decisions[p.id])),
            }))
            .filter((item) => item.pairs.length > 0);

        const reviewed = Object.entries(decisions).sort((a, b) => b[1].timestamp - a[1].timestamp);

        return {
            openPairs: standalonePairs,
            openChains: chainViews,
            reviewedEntries: reviewed,
            totalToReview: unreviewedPairs.length,
        };
    }, [result, decisions]);

    const toReviewCount = (result?.pairs ?? []).filter((p) => !decisions[p.id]).length;

    const renderPairCard = (pair: CheckIdPair, compact = false): JSX.Element => {
        const isActive = pair.id === activePairId;
        const isMerging = mergingId === pair.id;
        const sublineParts = [
            `F#${pair.from_frame} → F#${pair.to_frame}`,
            pair.occluder_id ? `Hidden behind #${pair.occluder_id}` : pair.reason,
            `Δ${pair.delta_m.toFixed(2)}m`,
        ].filter(Boolean);

        return (
            <div key={pair.id} className={`vf-checkid-card ${isActive ? 'is-active' : ''} ${compact ? 'is-compact' : ''}`}>
                <div className='vf-checkid-card-top'>
                    <span className='vf-checkid-pair-title'>{`#${pair.from_id} → #${pair.to_id}`}</span>
                    {pair.label && <Tag className='vf-checkid-tag'>{pair.label}</Tag>}
                    <span className='vf-checkid-score'>{`${(pair.score * 100).toFixed(1)}%`}</span>
                </div>
                <div className='vf-checkid-card-sub'>{sublineParts.join(' · ')}</div>
                <div className='vf-checkid-actions'>
                    <Button
                        size='small'
                        type={isActive ? 'primary' : 'default'}
                        icon={<EyeOutlined />}
                        onClick={() => onCheckPair(pair)}
                    >
                        Check
                    </Button>
                    <Button
                        size='small'
                        type='primary'
                        icon={<CheckOutlined />}
                        loading={isMerging}
                        onClick={() => onMergePair(pair)}
                    >
                        Merge
                    </Button>
                    <Button
                        size='small'
                        danger
                        icon={<CloseOutlined />}
                        disabled={isMerging}
                        onClick={() => onRejectPair(pair)}
                    >
                        Reject
                    </Button>
                </div>
            </div>
        );
    };

    const reviewContent = (
        <div className='vf-checkid-list'>
            {loading && (
                <div className='vf-checkid-state'>
                    <Spin size='small' />
                    <span>Scanning track gaps…</span>
                </div>
            )}
            {error && !loading && (
                <div className='vf-checkid-error'>
                    <p>{error}</p>
                    <Button size='small' onClick={onRefresh}>Retry</Button>
                </div>
            )}
            {!loading && !error && toReviewCount === 0 && (
                <div className='vf-checkid-empty'>No ID-jump candidates to review.</div>
            )}
            {!loading && !error && (
                <>
                    {openChains.map(({ chain, pairs }) => (
                        <div key={chain.id} className='vf-checkid-chain'>
                            <div className='vf-checkid-chain-head'>
                                <div>
                                    <div className='vf-checkid-chain-title'>
                                        {`Chain · ${chain.track_ids.map((id) => `#${id}`).join(' → ')}`}
                                    </div>
                                    {chain.related_ids.length > 0 && (
                                        <div className='vf-checkid-chain-rel'>
                                            {`Related: ${chain.related_ids.map((id) => `#${id}`).join(', ')}`}
                                        </div>
                                    )}
                                </div>
                                <Button size='small' type='text' onClick={() => onDismissChain(chain)}>
                                    Dismiss
                                </Button>
                            </div>
                            <div className='vf-checkid-chain-pairs'>
                                {pairs.map((p) => renderPairCard(p, true))}
                            </div>
                        </div>
                    ))}
                    {openPairs.map((pair) => renderPairCard(pair))}
                </>
            )}
        </div>
    );

    const reviewedContent = (
        <div className='vf-checkid-list'>
            {reviewedEntries.length === 0 ? (
                <div className='vf-checkid-empty'>Nothing reviewed in this job yet.</div>
            ) : (
                reviewedEntries.map(([key, decision]) => (
                    <div key={key} className='vf-checkid-reviewed-row'>
                        <div className='vf-checkid-reviewed-info'>
                            <span className='vf-checkid-pair-title'>{decision.summary || key}</span>
                            <Tag color={decision.status === 'merged' ? 'green' : 'default'}>
                                {decision.status}
                            </Tag>
                        </div>
                        {decision.status !== 'merged' && (
                            <Button
                                size='small'
                                type='text'
                                icon={<RollbackOutlined />}
                                onClick={() => onRestoreDecision(key)}
                            >
                                Restore
                            </Button>
                        )}
                    </div>
                ))
            )}
        </div>
    );

    return (
        <aside className='vf-checkid-panel' aria-label='CheckID panel'>
            <div className='vf-checkid-panel-header'>
                <div className='vf-checkid-panel-title'>
                    <LinkOutlined />
                    <span>CheckID</span>
                    {result && (
                        <Tag className='vf-checkid-source-tag'>
                            {result.source === 'sidecar' ? 'Sidecar' : 'Local preview'}
                        </Tag>
                    )}
                </div>
                <div className='vf-checkid-panel-header-btns'>
                    <CVATTooltip title='Re-run CheckID on current annotations'>
                        <Button
                            size='small'
                            type='text'
                            icon={<ReloadOutlined />}
                            loading={loading}
                            onClick={onRefresh}
                        />
                    </CVATTooltip>
                    <Button
                        size='small'
                        type='text'
                        icon={<CloseOutlined />}
                        aria-label='Close CheckID panel'
                        onClick={onClose}
                    />
                </div>
            </div>

            {result?.note && <div className='vf-checkid-note'>{result.note}</div>}

            <Tabs
                size='small'
                className='vf-checkid-tabs'
                activeKey={tab}
                onChange={(k) => setTab(k as 'review' | 'reviewed')}
                items={[
                    { key: 'review', label: `To review (${toReviewCount})`, children: reviewContent },
                    { key: 'reviewed', label: `Reviewed (${reviewedEntries.length})`, children: reviewedContent },
                ]}
            />
        </aside>
    );
}

export function CheckIdInspectBar(props: InspectBarProps): JSX.Element {
    const {
        overlay,
        playing,
        merging,
        onPlayLink,
        onToggleNearby,
        onMerge,
        onReject,
        onViewCamera,
        onClose,
    } = props;
    const { pair, showNearby, nearbyIDs } = overlay;

    return (
        <div className='vf-checkid-inspect-bar'>
            <span className='vf-checkid-inspect-title'>
                {`#${pair.from_id}-F${pair.from_frame} ⇆ #${pair.to_id}-F${pair.to_frame}`}
            </span>
            <Button
                size='small'
                type='primary'
                icon={playing ? <PauseOutlined /> : <CaretRightOutlined />}
                onClick={onPlayLink}
            >
                {playing ? 'Pause' : 'Play the link'}
            </Button>
            <Button
                size='small'
                type={showNearby ? 'primary' : 'default'}
                onClick={onToggleNearby}
            >
                {`Nearby (${nearbyIDs.length})`}
            </Button>
            <CVATTooltip title={`Jump CVAT & cameras to frame ${pair.from_frame} on #${pair.from_id}`}>
                <Button
                    size='small'
                    icon={<CameraOutlined />}
                    onClick={() => onViewCamera(pair.from_frame, pair.from_id)}
                >
                    {`Cam F#${pair.from_frame}`}
                </Button>
            </CVATTooltip>
            <CVATTooltip title={`Jump CVAT & cameras to frame ${pair.to_frame} on #${pair.to_id}`}>
                <Button
                    size='small'
                    icon={<CameraOutlined />}
                    onClick={() => onViewCamera(pair.to_frame, pair.to_id)}
                >
                    {`Cam F#${pair.to_frame}`}
                </Button>
            </CVATTooltip>
            <Button
                size='small'
                type='primary'
                icon={<CheckOutlined />}
                loading={merging}
                onClick={onMerge}
            >
                Merge
            </Button>
            <Button
                size='small'
                danger
                icon={<CloseOutlined />}
                disabled={merging}
                onClick={onReject}
            >
                Reject
            </Button>
            <Button
                size='small'
                type='text'
                icon={<CloseOutlined />}
                aria-label='Exit pair check'
                onClick={onClose}
            />
        </div>
    );
}
