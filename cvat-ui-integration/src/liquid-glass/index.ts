// Theme switch for the T019 CVAT build.
// SPDX-License-Identifier: MIT
//
// URL options (each is remembered in this browser):
//   ?glass=off | on                turn the whole theme off / on (name kept for old links)
//   ?mode=dark | light             dark (default) or light; also the header toggle
//   ?tone=aurora | ocean | sunset  accent colour (default aurora)
//
// The Auto Label dashboard (app/ui/index.html) reads the same keys.

import './liquid-glass.scss';
import { initThemeState } from './theme-state';
import { enableSegmented } from './segmented';
import { enableA11yControls } from './a11y-controls';

if (initThemeState()) {
    enableSegmented();
}

// Keyboard access and names for CVAT's icon controls, with or without the theme.
enableA11yControls();
