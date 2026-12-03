// Theme mode / tone state shared by the theme switch, the antd provider and the
// header toggle.
// SPDX-License-Identifier: MIT
//
// The choice lives on <html> (class cvat-lg, data-lg-mode, data-lg-tone), so CSS
// follows it at once, and in localStorage, so it survives reloads and the Auto
// Label dashboard (same origin, in the drawer iframe) follows it through the
// `storage` event.

export type ThemeMode = 'dark' | 'light';

export const THEME_CHANGE_EVENT = 'cvat-lg-change';
export const TONES = ['aurora', 'ocean', 'sunset'];

const KEY_ON = 'cvat.liquidGlass';
const KEY_MODE = 'cvat.liquidGlass.mode';
const KEY_TONE = 'cvat.liquidGlass.tone';

function readOption(param: string, storageKey: string, allowed: string[], fallback: string): string {
    try {
        const fromUrl = new URLSearchParams(window.location.search).get(param);
        if (fromUrl && allowed.includes(fromUrl)) {
            window.localStorage.setItem(storageKey, fromUrl);
        }
        const stored = window.localStorage.getItem(storageKey);
        return stored && allowed.includes(stored) ? stored : fallback;
    } catch (_error) {
        return fallback;
    }
}

/** Read ?glass= / ?mode= / ?tone= (remembered) and apply them to <html>. Returns whether the theme is on. */
export function initThemeState(): boolean {
    const root = document.documentElement;
    const enabled = readOption('glass', KEY_ON, ['on', 'off'], 'on') === 'on';
    root.classList.toggle('cvat-lg', enabled);
    if (enabled) {
        root.dataset.lgMode = readOption('mode', KEY_MODE, ['dark', 'light'], 'dark');
        root.dataset.lgTone = readOption('tone', KEY_TONE, TONES, 'aurora');
    }
    return enabled;
}

export function isThemeEnabled(): boolean {
    return document.documentElement.classList.contains('cvat-lg');
}

export function getThemeMode(): ThemeMode {
    return document.documentElement.dataset.lgMode === 'light' ? 'light' : 'dark';
}

type ViewTransitionDocument = Document & {
    startViewTransition?: (update: () => Promise<void> | void) => unknown;
};

/**
 * Switch dark / light. With View Transitions (and motion allowed) the whole page
 * crossfades over 200ms instead of jumping in brightness; otherwise it switches at once.
 */
export function setThemeMode(mode: ThemeMode): void {
    const doc = document as ViewTransitionDocument;
    const reduceMotion = window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;
    if (typeof doc.startViewTransition !== 'function' || reduceMotion) {
        applyThemeMode(mode);
        return;
    }
    doc.startViewTransition(() => {
        applyThemeMode(mode);
        // The antd provider re-renders on the change event; give React a frame
        // to commit before the new snapshot is taken.
        return new Promise<void>((resolve) => { window.setTimeout(resolve, 32); });
    });
}

function applyThemeMode(mode: ThemeMode): void {
    const root = document.documentElement;
    root.classList.add('cvat-lg-switching');
    root.dataset.lgMode = mode;
    void root.offsetWidth;
    try {
        window.localStorage.setItem(KEY_MODE, mode);
    } catch (_error) {
        // Private mode: the switch still works for this page.
    }
    window.dispatchEvent(new CustomEvent(THEME_CHANGE_EVENT, { detail: { mode } }));
    window.requestAnimationFrame(() => {
        window.requestAnimationFrame(() => {
            root.classList.remove('cvat-lg-switching');
        });
    });
}

export function toggleThemeMode(): ThemeMode {
    const next: ThemeMode = getThemeMode() === 'dark' ? 'light' : 'dark';
    setThemeMode(next);
    return next;
}
