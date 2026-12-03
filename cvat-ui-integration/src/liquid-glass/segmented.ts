// Sliding thumb for segmented controls (Objects/Labels tabs and the radio
// groups in the sidebar).
// SPDX-License-Identifier: MIT
//
// One thumb element per group, moved with `transform` (150 ms, no overshoot;
// the width is set without animation). It is only (re)placed on a click inside a group or when the
// pointer first enters one, so there is no observer running in the background.

const GROUPS = [
    '.cvat-objects-sidebar-tabs .ant-tabs-nav-list',
    '.cvat-objects-sidebar .ant-radio-group-outline',
].join(', ');
const ACTIVE = '.ant-tabs-tab-active, .ant-radio-button-wrapper-checked';

function place(group: HTMLElement, animate: boolean): void {
    const active = Array.from(group.children).find(
        (child): child is HTMLElement => child instanceof HTMLElement && child.matches(ACTIVE),
    );
    let thumb = group.querySelector<HTMLElement>(':scope > .lg-seg-thumb');
    if (!active) {
        if (thumb) thumb.style.opacity = '0';
        return;
    }
    if (!thumb) {
        thumb = document.createElement('span');
        thumb.className = 'lg-seg-thumb';
        thumb.setAttribute('aria-hidden', 'true');
        group.appendChild(thumb);
        group.classList.add('lg-seg');
        animate = false;
    }

    const x = active.offsetLeft;
    const width = active.offsetWidth;
    if (!animate) {
        thumb.style.transition = 'none';
    }
    thumb.style.opacity = '1';
    thumb.style.width = `${width}px`;
    thumb.style.transform = `translateX(${x}px)`;
    if (!animate) {
        // Commit the jump, then give the spring back.
        void thumb.offsetWidth;
        thumb.style.removeProperty('transition');
    }
}

function groupOf(target: EventTarget | null): HTMLElement | null {
    return target instanceof Element ? target.closest<HTMLElement>(GROUPS) : null;
}

function syncSidebarGroups(animate: boolean): void {
    document.querySelectorAll<HTMLElement>('.cvat-objects-sidebar .lg-seg').forEach((group) => {
        if (group.offsetWidth > 0) {
            place(group, animate);
        }
    });
}

export function enableSegmented(): void {
    document.addEventListener('pointerover', (event) => {
        const group = groupOf(event.target);
        if (group && !group.classList.contains('lg-seg')) place(group, false);
    }, { passive: true });

    document.addEventListener('click', (event) => {
        const group = groupOf(event.target);
        if (group) {
            // Wait for React/antd to move the active class, then slide.
            window.requestAnimationFrame(() => window.requestAnimationFrame(() => place(group, true)));
            return;
        }
        if (event.target instanceof Element && event.target.closest('.cvat-objects-sidebar-sider')) {
            window.setTimeout(() => syncSidebarGroups(false), 260);
            return;
        }
        // Programmatic updates (e.g. Reset point cloud button) can move radio state outside the group.
        if (event.target instanceof Element && event.target.closest('.cvat-objects-sidebar')) {
            window.requestAnimationFrame(() => window.requestAnimationFrame(() => syncSidebarGroups(true)));
        }
    }, { passive: true, capture: true });

    document.addEventListener('pointerup', (event) => {
        // Dragging sliders (e.g. Distance range) can activate/deactivate preset pills.
        if (event.target instanceof Element && event.target.closest('.cvat-objects-appearance-content')) {
            window.requestAnimationFrame(() => window.requestAnimationFrame(() => syncSidebarGroups(true)));
        }
    }, { passive: true, capture: true });

    window.addEventListener('resize', () => {
        window.requestAnimationFrame(() => syncSidebarGroups(false));
    }, { passive: true });
}
