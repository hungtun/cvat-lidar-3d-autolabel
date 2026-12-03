// antd theme that matches the CVAT theme's mode and tone.
// SPDX-License-Identifier: MIT
//
// antd computes its colour palette in JS, so colours have to be real values
// here (not CSS variables). Keep these in sync with the tokens in
// liquid-glass.scss (Ink neutrals, one flat accent per tone).

import theme from 'antd/lib/theme';
import type { ThemeConfig } from 'antd';

const ACCENTS: Record<'light' | 'dark', Record<string, string>> = {
    light: { aurora: '#5b45e0', ocean: '#076f7a', sunset: '#b53b0a' },
    dark: { aurora: '#8b7bff', ocean: '#2bb3bf', sunset: '#f07a4a' },
};

const FONT = 'Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif';

export function getAntdTheme(): ThemeConfig | undefined {
    const root = document.documentElement;
    if (!root.classList.contains('cvat-lg')) return undefined;

    const dark = root.dataset.lgMode !== 'light';
    const accents = ACCENTS[dark ? 'dark' : 'light'];
    const accent = accents[root.dataset.lgTone ?? ''] ?? accents.aurora;

    // antd's own animations (drawer, collapse, notification, select) have no
    // reduced-motion guard; turn them off. The theme's popup and modal
    // keyframes fall back to an opacity fade in liquid-glass.scss.
    const reduceMotion = window.matchMedia?.('(prefers-reduced-motion: reduce)').matches ?? false;

    const shared = {
        motion: !reduceMotion,
        colorPrimary: accent,
        colorInfo: accent,
        colorBgLayout: 'transparent',
        fontFamily: FONT,
        borderRadius: 8,
        borderRadiusSM: 6,
        borderRadiusLG: 12,
        motionEaseOut: 'cubic-bezier(0.22, 1, 0.36, 1)',
        motionDurationMid: '0.15s',
        boxShadow: dark ? 'none' : '0 8px 24px rgba(0, 0, 0, 0.06)',
        boxShadowSecondary: dark ? 'none' : '0 8px 24px rgba(0, 0, 0, 0.06)',
    };

    if (!dark) {
        return {
            algorithm: theme.defaultAlgorithm,
            token: {
                ...shared,
                colorBgContainer: '#ffffff',
                colorBgElevated: '#ffffff',
                colorBorder: 'rgba(17, 24, 39, 0.48)',
                colorBorderSecondary: 'rgba(17, 24, 39, 0.08)',
                colorText: '#111827',
                colorTextSecondary: '#4b5565',
                colorTextTertiary: '#596275',
                colorSuccess: '#146c34',
                colorError: '#b91c1c',
            },
        };
    }

    return {
        algorithm: theme.darkAlgorithm,
        token: {
            ...shared,
            colorBgContainer: 'rgba(238, 240, 245, 0.04)',
            colorBgElevated: '#1a1e28',
            colorBorder: 'rgba(238, 240, 245, 0.38)',
            colorBorderSecondary: 'rgba(238, 240, 245, 0.08)',
            colorText: '#eef0f5',
            colorTextSecondary: '#a3a9b8',
            colorTextTertiary: '#8a93a8',
            colorSuccess: '#4cc38a',
            colorError: '#f26468',
        },
    };
}
