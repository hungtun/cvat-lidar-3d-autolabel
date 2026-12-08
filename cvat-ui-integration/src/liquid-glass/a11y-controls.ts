// Keyboard access and names for CVAT's icon controls.
// SPDX-License-Identifier: MIT
//
// CVAT draws many controls as clickable icons (<span class="anticon" onClick>):
// the player, the toolbar, the lock / hide / pin buttons of every object. They
// cannot be focused and are named after their glyph ("lock"). This script gives
// them role="button", tabindex="0", a name for the action, aria-pressed for
// toggles, and Enter / Space. It also names the icon-only buttons and inputs
// that have no name, and adds F6 / Shift+F6 to move between page regions.
//
// The ui-rebuild patch makes CVAT's shortcuts let Tab / Space / Enter through
// while a control has keyboard focus (mousetrap-react stopCallback).

type Name = string | ((el: HTMLElement) => string);

interface ButtonSpec {
    sel: string;
    name: Name;
    // Toggle buttons: CVAT marks the "on" state with a class.
    pressedClass?: string;
    popup?: boolean;
}

function objectId(el: HTMLElement): string {
    const item = el.closest<HTMLElement>('[id^="cvat-objects-sidebar-state-item-"]');
    const id = item?.id.replace('cvat-objects-sidebar-state-item-', '');
    return id ? ` ${id}` : '';
}

function labelName(el: HTMLElement): string {
    const item = el.closest<HTMLElement>('.cvat-objects-sidebar-label-item');
    const text = item?.querySelector('.ant-typography')?.textContent?.trim();
    return text ? ` ${text}` : '';
}

const BUTTONS: ButtonSpec[] = [
    // Player.
    { sel: '.cvat-player-first-button', name: 'First frame' },
    { sel: '.cvat-player-backward-button', name: 'Back several frames' },
    { sel: '.cvat-player-previous-button', name: 'Previous frame' },
    { sel: '.cvat-player-play-button', name: 'Play' },
    { sel: '.cvat-player-pause-button', name: 'Pause' },
    { sel: '.cvat-player-next-button', name: 'Next frame' },
    { sel: '.cvat-player-forward-button', name: 'Forward several frames' },
    { sel: '.cvat-player-last-button', name: 'Last frame' },
    { sel: '.cvat-player-copy-frame-name-icon', name: 'Copy frame name' },
    { sel: '.cvat-player-frame-url-icon', name: 'Copy link to this frame' },
    { sel: '.cvat-player-search-frame-name-icon', name: 'Find a frame by name' },
    { sel: '.cvat-player-delete-frame', name: 'Delete frame' },
    { sel: '.cvat-player-restore-frame', name: 'Restore frame' },
    // Toolbar.
    { sel: '.cvat-cursor-control', name: 'Cursor', pressedClass: 'cvat-active-canvas-control' },
    { sel: '.cvat-move-control', name: 'Move the view', pressedClass: 'cvat-active-canvas-control' },
    { sel: '.cvat-draw-cuboid-control', name: 'Draw a cuboid', pressedClass: 'cvat-active-canvas-control' },
    { sel: '.cvat-merge-control', name: 'Merge shapes into a track', pressedClass: 'cvat-active-canvas-control' },
    { sel: '.cvat-group-control', name: 'Group objects', pressedClass: 'cvat-active-canvas-control' },
    { sel: '.cvat-split-track-control', name: 'Split a track', pressedClass: 'cvat-active-canvas-control' },
    // Object list rows.
    {
        sel: '.cvat-object-item-button-lock',
        name: (el) => `Lock object${objectId(el)}`,
        pressedClass: 'cvat-object-item-button-lock-enabled',
    },
    {
        sel: '.cvat-object-item-button-occluded',
        name: (el) => `Occluded: object${objectId(el)}`,
        pressedClass: 'cvat-object-item-button-occluded-enabled',
    },
    {
        sel: '.cvat-object-item-button-hidden',
        name: (el) => `Hide object${objectId(el)}`,
        pressedClass: 'cvat-object-item-button-hidden-enabled',
    },
    {
        sel: '.cvat-object-item-button-pinned',
        name: (el) => `Pin object${objectId(el)}`,
        pressedClass: 'cvat-object-item-button-pinned-enabled',
    },
    { sel: '.cvat-object-item-menu-button', name: (el) => `Actions for object${objectId(el)}`, popup: true },
    // Label list rows.
    { sel: '.cvat-label-item-button-lock', name: (el) => `Lock objects of label${labelName(el)}` },
    { sel: '.cvat-label-item-button-hidden', name: (el) => `Hide objects of label${labelName(el)}` },
    // Canvas views and camera images.
    { sel: '.cvat-grid-item-fullscreen-handler', name: 'Expand this view' },
    { sel: '.cvat-grid-item-close-button', name: 'Close this view' },
    { sel: '.cvat-context-image-setup-button', name: 'Choose the camera for this view', popup: true },
];

// Header buttons that lack a hover tooltip when their text label is hidden below 1440px.
const HEADER_TITLES: { sel: string; title: string }[] = [
    { sel: '.cvat-annotation-header-menu-button', title: 'Menu' },
    { sel: '.cvat-annotation-header-multiframe-button', title: 'Multi-frame view' },
    { sel: '.cvat-annotation-header-global-map-button', title: 'Global map' },
    { sel: '.cvat-annotation-header-fullscreen-button', title: 'Fullscreen' },
    { sel: '.cvat-annotation-header-info-button', title: 'Job info' },
    { sel: '.cvat-annotation-header-filters-button', title: 'Filters' },
];

// Real buttons and inputs that only lack a name.
const NAMES: { sel: string; name: string }[] = [
    { sel: '.cvat-canvas3d-perspective-arrow-directions-icons-up', name: 'Tilt camera up' },
    { sel: '.cvat-canvas3d-perspective-arrow-directions-icons-bottom', name: 'Tilt camera down' },
    { sel: '.cvat-canvas3d-perspective-arrow-directions-icons-left', name: 'Turn camera left' },
    { sel: '.cvat-canvas3d-perspective-arrow-directions-icons-right', name: 'Turn camera right' },
    { sel: '.cvat-appearance-outlined-borders-button', name: 'Outline colour' },
    { sel: '.cvat-appearance-range-rings-edit-btn', name: 'Edit range rings' },
    { sel: '.cvat-player-frame-selector input', name: 'Frame number' },
    { sel: '.cvat-workspace-selector input', name: 'Workspace' },
    { sel: '.cvat-objects-sidebar-ordering-selector input', name: 'Sort objects by' },
    { sel: '.cvat-objects-sidebar-state-item-label-selector input', name: 'Object label' },
];

const MARK = 'data-lg-button';

function resolve(name: Name, el: HTMLElement): string {
    return typeof name === 'function' ? name(el) : name;
}

function apply(): void {
    for (const spec of BUTTONS) {
        document.querySelectorAll<HTMLElement>(spec.sel).forEach((el) => {
            const name = resolve(spec.name, el);
            if (spec.pressedClass) {
                const pressed = String(el.classList.contains(spec.pressedClass));
                if (el.getAttribute('aria-pressed') !== pressed) el.setAttribute('aria-pressed', pressed);
            }
            if (el.getAttribute(MARK) === name) return;
            el.setAttribute(MARK, name);
            el.setAttribute('role', 'button');
            el.setAttribute('tabindex', '0');
            el.setAttribute('aria-label', name);
            if (spec.popup) el.setAttribute('aria-haspopup', 'menu');
            // The glyph inside is decoration once the button has a name.
            el.querySelectorAll('svg').forEach((svg) => svg.setAttribute('aria-hidden', 'true'));
        });
    }
    for (const { sel, name } of NAMES) {
        document.querySelectorAll<HTMLElement>(sel).forEach((el) => {
            if (!el.getAttribute('aria-label')) el.setAttribute('aria-label', name);
        });
    }
    for (const { sel, title } of HEADER_TITLES) {
        document.querySelectorAll<HTMLElement>(sel).forEach((el) => {
            if (!el.getAttribute('title')) el.setAttribute('title', title);
            if (!el.getAttribute('aria-label')) el.setAttribute('aria-label', title);
        });
    }
}

// F6 / Shift+F6: move between the regions of the page, as in desktop apps.
const REGIONS = [
    '.cvat-header',
    '.cvat-annotation-header',
    '.cvat-canvas-controls-sidebar',
    '.cvat-objects-sidebar',
    // The page body on other pages (on the annotation page it holds the regions above).
    '.ant-layout-content:not(:has(.cvat-annotation-page)):not(.cvat-annotation-layout-content)',
];
const FOCUSABLE = 'button:not([disabled]), a[href], input:not([disabled]), [tabindex="0"]';

function visible(el: HTMLElement): boolean {
    const rect = el.getBoundingClientRect();
    return rect.width > 0 && rect.height > 0 && getComputedStyle(el).visibility !== 'hidden';
}

function cycleRegion(backward: boolean): void {
    const regions = REGIONS
        .map((sel) => document.querySelector<HTMLElement>(sel))
        .filter((el): el is HTMLElement => !!el && visible(el));
    if (!regions.length) return;
    const current = regions.findIndex((region) => region.contains(document.activeElement));
    for (let step = 1; step <= regions.length; step += 1) {
        const index = (current + (backward ? -step : step) + regions.length * 2) % regions.length;
        const target = Array.from(regions[index].querySelectorAll<HTMLElement>(FOCUSABLE)).find(visible);
        if (target) {
            target.focus({ focusVisible: true } as FocusOptions);
            return;
        }
    }
}

function onKeyDown(event: KeyboardEvent): void {
    if (event.key === 'F6' && !event.ctrlKey && !event.altKey && !event.metaKey) {
        event.preventDefault();
        cycleRegion(event.shiftKey);
        return;
    }
    const target = event.target as HTMLElement | null;
    if (!target?.hasAttribute?.(MARK)) return;
    if (event.key === 'Enter' || event.key === ' ') {
        // Captured before CVAT's shortcuts (Space plays, Enter finishes drawing).
        event.preventDefault();
        event.stopPropagation();
        if (!event.repeat) target.click();
    }
}

let started = false;

export function enableA11yControls(): void {
    if (started) return;
    started = true;
    let queued = false;
    const schedule = (): void => {
        if (queued) return;
        queued = true;
        // A timer, not requestAnimationFrame: rAF does not run in a hidden tab,
        // and the controls must have their names before anyone looks.
        window.setTimeout(() => {
            queued = false;
            apply();
        }, 50);
    };
    // New rows on every frame change, toggles change a class: re-apply, batched.
    const observer = new MutationObserver(schedule);
    const start = (): void => {
        observer.observe(document.body, {
            subtree: true, childList: true, attributes: true, attributeFilter: ['class'],
        });
        apply();
    };
    if (document.body) start(); else document.addEventListener('DOMContentLoaded', start, { once: true });
    document.addEventListener('keydown', onKeyDown, true);
}
