// Copyright (C) 2026 cvat-lidar-3d-autolabel contributors
//
// SPDX-License-Identifier: MIT

// Entries added to the ⋮ menu of a 3D cuboid (also shown by right-click on the canvas): Open in
// Multi-frame mode, Set as ground anchor, Sync size to all, and the Auto ▸ submenu with every tool.
// A tool that is not available yet stays in the menu, greyed out.

import React from 'react';
import Button from 'antd/lib/button';
import { MenuProps } from 'antd/lib/menu';
import {
    AimOutlined, AppstoreOutlined, ColumnWidthOutlined, ToolOutlined,
} from '@ant-design/icons';

import CVATTooltip from 'components/common/cvat-tooltip';
import { getCVATStore } from 'cvat-store';
import { loadedTools } from './api';
import { isAnchor, loadAnchors } from './anchors/store';
import { requestTool } from './host';
import { openMultiFrame } from './multi-frame/controller';
import {
    GROUP_TITLES, IS_DEV_BUILD, TOOLS, ToolGroup, VfTool, isToolAvailable, toolById,
} from './tools';

type MenuItems = NonNullable<MenuProps['items']>;

interface Options {
    clientID: number;
    locked: boolean;
    closeMenu(): void;
}

const NOT_YET = 'Not available yet';

// CVAT shows shortcuts as "[Alt+B]"; menus show them bare.
function shortcutOf(action: string): string {
    const normalized = getCVATStore().getState().shortcuts.normalizedKeyMap as Record<string, string>;
    return (normalized[action] ?? '').replace(/^\[|\]$/g, '');
}

// Why a tool is greyed out, or '' when it can run.
function blockedReason(tool: VfTool, options: Options): string {
    const sidecarTools = loadedTools();
    if (!isToolAvailable(tool, sidecarTools)) {
        return sidecarTools === null && tool.runsIn === 'sidecar' ? 'Loading the tool list…' : NOT_YET;
    }
    return options.locked ? 'The object is locked' : '';
}

function run(tool: VfTool, options: Options): void {
    options.closeMenu();
    requestTool(tool.id, options.clientID);
}

// A top-level entry, styled like CVAT's own entries (link button with an icon).
function topItem(
    key: string,
    text: string,
    icon: JSX.Element,
    reason: string,
    onClick?: () => void,
    shortcut = '',
): MenuItems[number] {
    const button = (
        <Button
            type='link'
            icon={icon}
            disabled={Boolean(reason)}
            className={`vf-tools-menu-button vf-tools-menu-${key}`}
            onClick={onClick}
        >
            {text}
            {shortcut ? <span className='vf-tools-menu-shortcut'>{shortcut}</span> : null}
        </Button>
    );
    return { key: `vf-${key}`, label: reason ? <CVATTooltip title={reason}>{button}</CVATTooltip> : button };
}

function toolItem(tool: VfTool, options: Options): MenuItems[number] {
    const reason = blockedReason(tool, options);
    return {
        key: `vf-tool-${tool.id}`,
        label: <span className='vf-tools-menu-item' title={reason || undefined}>{tool.title}</span>,
        disabled: Boolean(reason),
        onClick: ({ domEvent }) => {
            domEvent.stopPropagation();
            run(tool, options);
        },
    };
}

function group(groupId: ToolGroup, options: Options, extra: MenuItems = []): MenuItems[number] {
    return {
        type: 'group',
        key: `vf-group-${groupId}`,
        label: GROUP_TITLES[groupId],
        children: [
            ...extra,
            ...TOOLS.filter((tool) => tool.group === groupId).map((tool) => toolItem(tool, options)),
        ],
    };
}

// The job's ground anchors, listed (read-only) at the top of the Ground anchors group.
function anchorItems(anchorShortcut: string): MenuItems {
    const store = getCVATStore().getState();
    const job = store.annotation.job.instance;
    const anchors = job ? loadAnchors(job.id) : [];
    if (!anchors.length) {
        return [{
            key: 'vf-anchors-none',
            label: (
                <span className='vf-tools-menu-item'>
                    {anchorShortcut ? `None (${anchorShortcut} on a box)` : 'None'}
                </span>
            ),
            disabled: true,
        }];
    }
    return anchors.map((anchor) => ({
        key: `vf-anchor-${anchor.key}`,
        label: <span className='vf-tools-menu-item'>{`⚓ #${anchor.clientID} ${anchor.label}`}</span>,
        disabled: true,
    }));
}

function isAnchorObject(clientID: number): boolean {
    const store = getCVATStore().getState();
    const job = store.annotation.job.instance;
    const state = store.annotation.annotations.states.find((s: any) => s.clientID === clientID);
    return Boolean(job && state && isAnchor(job.id, clientID, state.serverID ?? null));
}

export function vfObjectMenuItems(options: Options): MenuItems {
    const anchorShortcut = shortcutOf('VF_SET_GROUND_ANCHOR');
    const sync = toolById('sync-size') as VfTool;
    const setAnchor = toolById('set-anchor') as VfTool;
    const autoGroups: MenuItems = [
        group('frame', options),
        group('track', options),
        group('anchors', options, anchorItems(anchorShortcut)),
    ];
    if (IS_DEV_BUILD) autoGroups.push(group('dev', options));

    return [
        { type: 'divider', key: 'vf-divider' },
        topItem('multi-frame', 'Open in Multi-frame mode', <AppstoreOutlined />, '', () => {
            options.closeMenu();
            openMultiFrame(options.clientID);
        }),
        topItem(
            'set-anchor',
            isAnchorObject(options.clientID) ? 'Remove ground anchor' : 'Set as ground anchor',
            <AimOutlined />,
            '',
            () => run(setAnchor, options),
            anchorShortcut,
        ),
        topItem('sync-size', sync.title, <ColumnWidthOutlined />, blockedReason(sync, options), () => run(sync, options)),
        {
            key: 'vf-auto',
            label: <span className='vf-tools-auto-title'><ToolOutlined />Auto</span>,
            popupClassName: 'vf-tools-auto-menu',
            children: autoGroups,
        },
    ];
}
