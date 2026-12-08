// antd theme synchronized with the Mi - CVAT Paper (light) / Lab (dark) design system.
// SPDX-License-Identifier: MIT
//
// antd computes its colour palette in JS, so colours have to be real values
// here (not CSS variables). Keep these in sync with liquid-glass.scss.

import theme from 'antd/lib/theme';
import type { ThemeConfig } from 'antd';

const ACCENTS: Record<'light' | 'dark', Record<string, string>> = {
    light: {
        signal: '#c93f1a',
        sunset: '#c93f1a',
        cobalt: '#16407a',
        ocean: '#16407a',
        sage: '#1e5948',
        aurora: '#c93f1a',
    },
    dark: {
        signal: '#f06e48',
        sunset: '#f06e48',
        cobalt: '#7baaf0',
        ocean: '#7baaf0',
        sage: '#64b89e',
        aurora: '#f06e48',
    },
};

const FONT = '"Be Vietnam Pro", "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif';
const FONT_MONO = '"JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, monospace';

export function getAntdTheme(): ThemeConfig | undefined {
    const root = document.documentElement;
    if (!root.classList.contains('cvat-lg')) return undefined;

    const dark = root.dataset.lgMode === 'dark';
    const accents = ACCENTS[dark ? 'dark' : 'light'];
    const accent = accents[root.dataset.lgTone ?? ''] ?? accents.signal;

    const reduceMotion = window.matchMedia?.('(prefers-reduced-motion: reduce)').matches ?? false;

    const shared = {
        motion: !reduceMotion,
        colorPrimary: accent,
        colorInfo: dark ? '#7baaf0' : '#16407a',
        colorWarning: dark ? '#e8ac4e' : '#8c5508',
        colorBgLayout: 'transparent',
        fontFamily: FONT,
        fontFamilyCode: FONT_MONO,
        borderRadius: 8,
        borderRadiusSM: 6,
        borderRadiusLG: 12,
        motionEaseOut: 'cubic-bezier(0.22, 1, 0.36, 1)',
        motionDurationMid: '0.15s',
        boxShadow: dark
            ? '0 14px 36px -10px rgba(0, 0, 0, 0.52), 0 1px 2px rgba(0, 0, 0, 0.32)'
            : '0 10px 30px -10px rgba(17, 17, 15, 0.12), 0 1px 2px rgba(17, 17, 15, 0.05)',
        boxShadowSecondary: dark
            ? '0 14px 36px -10px rgba(0, 0, 0, 0.52)'
            : '0 10px 28px -10px rgba(17, 17, 15, 0.10)',
    };

    if (!dark) {
        return {
            algorithm: theme.defaultAlgorithm,
            token: {
                ...shared,
                colorBgBase: '#f4f1ea',
                colorBgContainer: '#f9f7f2',
                colorBgElevated: '#fbf9f4',
                colorBgSpotlight: '#161513',
                colorBorder: 'rgba(17, 17, 15, 0.24)',
                colorBorderSecondary: 'rgba(17, 17, 15, 0.12)',
                colorText: '#11110f',
                colorTextSecondary: '#2b2925',
                colorTextTertiary: '#4e4b43',
                colorTextQuaternary: '#6d6960',
                colorFillSecondary: '#ebe6dc',
                colorFillTertiary: 'rgba(17, 17, 15, 0.05)',
                colorSuccess: '#1e5948',
                colorError: '#b92b1c',
                colorLink: '#c93f1a',
                colorLinkHover: '#a43012',
            },
            components: {
                Button: {
                    primaryColor: '#f4f1ea',
                    fontWeight: 500,
                    controlOutline: 'rgba(201, 63, 26, 0.16)',
                },
                Table: {
                    headerBg: '#ebe6dc',
                    headerColor: '#11110f',
                    rowHoverBg: 'rgba(17, 17, 15, 0.035)',
                    borderColor: 'rgba(17, 17, 15, 0.12)',
                },
                Card: {
                    colorBgContainer: '#f9f7f2',
                    colorBorderSecondary: 'rgba(17, 17, 15, 0.12)',
                },
                Tabs: {
                    inkBarColor: accent,
                    itemActiveColor: '#11110f',
                    itemSelectedColor: '#11110f',
                    itemColor: '#4e4b43',
                },
                Tag: {
                    defaultBg: '#ebe6dc',
                    defaultColor: '#2b2925',
                },
                Slider: {
                    trackBg: accent,
                    trackHoverBg: accent,
                    handleColor: accent,
                    handleActiveColor: accent,
                    railBg: 'rgba(17, 17, 15, 0.14)',
                },
            },
        };
    }

    return {
        algorithm: theme.darkAlgorithm,
        token: {
            ...shared,
            colorBgBase: '#161513',
            colorBgContainer: '#1e1c19',
            colorBgElevated: '#272420',
            colorBgSpotlight: '#2e2a25',
            colorBorder: 'rgba(247, 244, 236, 0.24)',
            colorBorderSecondary: 'rgba(247, 244, 236, 0.12)',
            colorText: '#f7f4ec',
            colorTextSecondary: '#d6d1c6',
            colorTextTertiary: '#a6a094',
            colorTextQuaternary: '#847e73',
            colorFillSecondary: '#272420',
            colorFillTertiary: 'rgba(247, 244, 236, 0.06)',
            colorSuccess: '#64b89e',
            colorError: '#f06e48',
            colorLink: '#f06e48',
            colorLinkHover: '#f58c6c',
        },
        components: {
            Button: {
                primaryColor: '#161513',
                fontWeight: 500,
                controlOutline: 'rgba(240, 110, 72, 0.22)',
            },
            Table: {
                headerBg: '#272420',
                headerColor: '#f7f4ec',
                rowHoverBg: 'rgba(247, 244, 236, 0.045)',
                borderColor: 'rgba(247, 244, 236, 0.11)',
            },
            Card: {
                colorBgContainer: '#1e1c19',
                colorBorderSecondary: 'rgba(247, 244, 236, 0.12)',
            },
            Tabs: {
                inkBarColor: accent,
                itemActiveColor: '#f7f4ec',
                itemSelectedColor: '#f7f4ec',
                itemColor: '#a6a094',
            },
            Tag: {
                defaultBg: '#272420',
                defaultColor: '#d6d1c6',
            },
            Slider: {
                trackBg: accent,
                trackHoverBg: accent,
                handleColor: accent,
                handleActiveColor: accent,
                railBg: 'rgba(247, 244, 236, 0.16)',
            },
        },
    };
}
