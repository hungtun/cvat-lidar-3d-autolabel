// Header pill that switches Mi - CVAT between Paper (light) and Lab (dark).
// SPDX-License-Identifier: MIT

import React, { useEffect, useState } from 'react';
import Button from 'antd/lib/button';

import CVATTooltip from 'components/common/cvat-tooltip';
import {
    THEME_CHANGE_EVENT, getThemeMode, isThemeEnabled, toggleThemeMode,
} from './theme-state';

function SunIcon(): JSX.Element {
    return (
        <span aria-hidden='true' className='anticon'>
            <svg viewBox='0 0 24 24' width='1em' height='1em' fill='none' stroke='currentColor' strokeWidth='1.8' strokeLinecap='round'>
                <circle cx='12' cy='12' r='4' />
                <path d='M12 2.5v2M12 19.5v2M4.6 4.6l1.4 1.4M18 18l1.4 1.4M2.5 12h2M19.5 12h2M4.6 19.4L6 18M18 6l1.4-1.4' />
            </svg>
        </span>
    );
}

function MoonIcon(): JSX.Element {
    return (
        <span aria-hidden='true' className='anticon'>
            <svg viewBox='0 0 24 24' width='1em' height='1em' fill='none' stroke='currentColor' strokeWidth='1.8' strokeLinejoin='round'>
                <path d='M20 14.5A8 8 0 0 1 9.5 4a8 8 0 1 0 10.5 10.5Z' />
            </svg>
        </span>
    );
}

export default function ThemeToggle(): JSX.Element | null {
    const [mode, setMode] = useState(getThemeMode);

    useEffect(() => {
        const update = (): void => setMode(getThemeMode());
        window.addEventListener(THEME_CHANGE_EVENT, update);
        return () => window.removeEventListener(THEME_CHANGE_EVENT, update);
    }, []);

    if (!isThemeEnabled()) return null;

    const isLab = mode === 'dark';
    const label = isLab ? 'Lab' : 'Paper';
    const nextLabel = isLab ? 'Paper (light)' : 'Lab (dark)';

    return (
        <CVATTooltip overlay={`Switch to ${nextLabel}`}>
            <Button
                icon={isLab ? <MoonIcon /> : <SunIcon />}
                size='middle'
                type='default'
                aria-label={`Switch to ${nextLabel}`}
                className='cvat-theme-toggle-button cvat-header-button'
                onClick={() => setMode(toggleThemeMode())}
            >
                <span className='cvat-theme-toggle-label'>{label}</span>
            </Button>
        </CVATTooltip>
    );
}
