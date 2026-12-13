// Copyright (C) 2026 cvat-lidar-3d-autolabel contributors
//
// SPDX-License-Identifier: MIT

// "Flip the whole track 180°": turns the front of the selected object around on every frame where it is
// visible. For a track that faces the wrong way from start to end (most often a parked vehicle), which
// "Fix 180° flips" leaves alone: that tool only turns the frames that disagree with the rest of the track.
// The box keeps its place and size; the turn is about its own up axis, so a tilted box keeps its tilt.

import { Job, ObjectState, ObjectType } from 'cvat-core-wrapper';
import { ToolProposal } from './api';
import { fromPoints, toPoints } from './cuboid';
import { isVisibleCuboid } from './run';

// rz is the last turn of CVAT's 'XYZ' order, i.e. about the box's own up axis.
export function flippedPoints(points: number[]): number[] {
    const box = fromPoints(points);
    const yaw = box.yaw > 0 ? box.yaw - Math.PI : box.yaw + Math.PI;
    return toPoints({ ...box, yaw }, points);
}

export async function flipTrackProposals(job: Job, clientID: number, frame: number): Promise<ToolProposal[]> {
    const proposals: ToolProposal[] = [];
    const onFrame: ObjectState[] = await job.annotations.get(frame, false, []);
    const selected = onFrame.find((state) => state.clientID === clientID);
    const single = Boolean(selected) && selected?.objectType !== ObjectType.TRACK;
    for (let f = single ? frame : job.startFrame; f <= (single ? frame : job.stopFrame); f++) {
        const states: ObjectState[] = f === frame ? onFrame : await job.annotations.get(f, false, []);
        const state = states.find((item) => item.clientID === clientID);
        if (isVisibleCuboid(state)) {
            proposals.push({ client_id: clientID, frame: f, points: flippedPoints(state.points as number[]) });
        }
    }
    if (!proposals.length) throw new Error(`Object #${clientID} is not visible on any frame.`);
    return proposals;
}
