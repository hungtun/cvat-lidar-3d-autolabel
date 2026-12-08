// Theme & brand bootstrap for Mi - CVAT ("Paper" / "Lab" architectural system).
// SPDX-License-Identifier: MIT
//
// URL options (each is remembered in this browser):
//   ?glass=off | on                                turn the whole theme off / on
//   ?mode=light | dark                             Paper (default light) or Lab (dark)
//   ?tone=signal | cobalt | sage | sunset | ocean  accent colour (default signal vermilion)
//
// The Auto Label dashboard (app/ui/index.html) reads the same keys.

import './liquid-glass.scss';
import { initThemeState } from './theme-state';
import { enableSegmented } from './segmented';
import { enableA11yControls } from './a11y-controls';

const MICVAT_FAVICON_URI =
    "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'%3E" +
    "%3Crect width='32' height='32' rx='6' fill='%23F4F1EA'/%3E" +
    "%3Ccircle cx='16' cy='16' r='10' fill='none' stroke='%23181816' stroke-width='1.6' stroke-dasharray='3 2.5'/%3E" +
    "%3Ccircle cx='16' cy='16' r='3.6' fill='%23C93F1A'/%3E%3C/svg%3E";

const GOOGLE_FONTS_HREF =
    'https://fonts.googleapis.com/css2?family=Be+Vietnam+Pro:wght@400;500;600;700' +
    '&family=JetBrains+Mono:wght@400;500;600' +
    '&family=Newsreader:ital,opsz,wght@0,6..72,400;0,6..72,500;1,6..72,400&display=swap';

function syncBrowserBranding(): void {
    if (typeof document === 'undefined' || !document.head) return;

    // 1. Browser tab favicon matching the Mi - CVAT landing page 1-to-1
    const existingIcons = document.head.querySelectorAll("link[rel*='icon']");
    existingIcons.forEach((node) => node.remove());

    const iconLink = document.createElement('link');
    iconLink.rel = 'icon';
    iconLink.type = 'image/svg+xml';
    iconLink.href = MICVAT_FAVICON_URI;
    document.head.appendChild(iconLink);

    const shortcutLink = document.createElement('link');
    shortcutLink.rel = 'shortcut icon';
    shortcutLink.type = 'image/svg+xml';
    shortcutLink.href = MICVAT_FAVICON_URI;
    document.head.appendChild(shortcutLink);

    // 2. Editorial & Vietnamese-ready typography (gracefully falls back if offline)
    if (!document.head.querySelector('link[data-micvat-fonts]')) {
        const fontLink = document.createElement('link');
        fontLink.rel = 'stylesheet';
        fontLink.href = GOOGLE_FONTS_HREF;
        fontLink.dataset.micvatFonts = 'true';
        document.head.appendChild(fontLink);
    }

    // 3. Synchronize browser tab title suffix to "Mi - CVAT"
    const normalizeTitle = (): void => {
        const raw = document.title || '';
        if (raw === 'Computer Vision Annotation Tool' || raw.trim() === '' || raw === 'CVAT') {
            document.title = 'Mi - CVAT';
        } else if (raw.endsWith(' - CVAT') && !raw.endsWith('Mi - CVAT')) {
            document.title = raw.replace(/ - CVAT$/, ' · Mi - CVAT');
        } else if (raw.endsWith(' | CVAT')) {
            document.title = raw.replace(/ \| CVAT$/, ' · Mi - CVAT');
        }
    };
    normalizeTitle();

    const titleEl = document.head.querySelector('title');
    if (titleEl && typeof MutationObserver !== 'undefined') {
        const obs = new MutationObserver(normalizeTitle);
        obs.observe(titleEl, { childList: true, characterData: true, subtree: true });
    }
}

syncBrowserBranding();

if (initThemeState()) {
    enableSegmented();
}

// Keyboard access and names for CVAT's icon controls, with or without the theme.
enableA11yControls();
