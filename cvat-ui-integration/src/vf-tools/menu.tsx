// Copyright (C) 2026 cvat-lidar-3d-autolabel contributors
//
// SPDX-License-Identifier: MIT

// Entries added to the ⋮ menu of a 3D cuboid (also shown by right-click on the canvas):
// Open in Multi-frame mode and the Auto ▸ submenu (Track tools; single-frame tools live on the left sidebar).

import React from 'react';
import Button from 'antd/lib/button';
import { MenuProps } from 'antd/lib/menu';
import { AppstoreOutlined, ToolOutlined } from '@ant-design/icons';

import CVATTooltip from 'components/common/cvat-tooltip';
import { loadedTools } from './api';
import { requestTool } from './host';
import { openMultiFrame } from './multi-frame/controller';
import {
    GROUP_TITLES, IS_DEV_BUILD, TOOLS, ToolGroup, VfTool, isToolAvailable,
} from './tools';

type MenuItems = NonNullable<MenuProps['items']>;

interface Options {
    clientID: number;
    locked: boolean;
    closeMenu(): void;
}

const NOT_YET = 'Not available yet';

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

function group(groupId: ToolGroup, options: Options): MenuItems[number] {
    return {
        type: 'group',
        key: `vf-group-${groupId}`,
        label: GROUP_TITLES[groupId],
        children: TOOLS.filter((tool) => tool.group === groupId && !tool.multiFrameOnly)
            .map((tool) => toolItem(tool, options)),
    };
}

export function vfObjectMenuItems(options: Options): MenuItems {
    const autoGroups: MenuItems = [group('track', options)];
    if (IS_DEV_BUILD) autoGroups.push(group('dev', options));

    return [
        { type: 'divider', key: 'vf-divider' },
        topItem('multi-frame', 'Open in Multi-frame mode', <AppstoreOutlined />, '', () => {
            options.closeMenu();
            openMultiFrame(options.clientID);
        }),
        {
            key: 'vf-auto',
            label: <span className='vf-tools-auto-title'><ToolOutlined />Auto</span>,
            popupClassName: 'vf-tools-auto-menu',
            children: autoGroups,
        },
    ];
}
