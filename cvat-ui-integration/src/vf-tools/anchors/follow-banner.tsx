// Copyright (C) 2026 cvat-lidar-3d-autolabel contributors
//
// SPDX-License-Identifier: MIT

// The guide shown at the top of the workspace while Follow mode is on (Alt+F on a ground anchor).

import React from 'react';
import { followState, useAnchorsVersion } from './store';

export default function FollowBanner(): JSX.Element | null {
    useAnchorsVersion();
    const follow = followState();
    if (!follow) return null;
    const n = follow.followers.length;
    return (
        <div className='vf-follow-banner' role='status'>
            <strong>{`Follow anchor #${follow.anchor.clientID}`}</strong>
            {` · Click boxes to add or remove them (${n} picked). `}
            {n ? 'Alt+F fits them on the anchor' : 'Alt+F with none picked leaves'}
            {', Esc leaves.'}
        </div>
    );
}
