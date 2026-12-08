"""Keep only block barriers (concrete and plastic); drop fences, mesh panels and railings labelled as barrier.

The 2D detectors (YOLO-World, the nuImages model) follow nuScenes' ``barrier``, which takes in temporary metal fences
too, so fences, mesh panels and railings come out as barrier boxes. Only concrete blocks (jersey barriers) and plastic
blocks (water-filled barriers) are wanted. Each barrier track is checked on its camera crops with CLIP ViT-B/32
(zero-shot, the offline weights YOLO-World already uses) against prompt groups "block", "fence" and "other". A group's
score is the mean CLIP logit (100 x cosine) over its prompts. A track is dropped when, averaged over its crops, the
"fence" score is more than ``fence_margin`` above the "block" score (docs/TRACKING.md, section 19). Summing the
probabilities of a group instead favoured the bigger group: each of the ten fence prompts took a little from every
plastic block, and close-up blocks came out as fences.
"""

from __future__ import annotations

import logging
from functools import lru_cache
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from app.modules.lidar_3d.heading_camera import best_view
from app.modules.lidar_3d.pose_frustum_runner import CuboidPrediction3D
from app.modules.lidar_3d.qc_rules import cvat_cuboid_to_box7

logger = logging.getLogger(__name__)

PROMPT_GROUPS: Dict[str, Tuple[str, ...]] = {
    "block": (
        "a photo of a plastic water-filled road barrier",
        "a photo of a concrete jersey barrier",
        "a photo of an orange and white plastic traffic barrier block",
        "a photo of a concrete road barrier block",
        "a photo of a row of plastic road barriers",
        "a photo of a red and white plastic barrier on the road",
    ),
    "fence": (
        "a photo of a chain-link fence",
        "a photo of a metal mesh fence",
        "a photo of a metal railing",
        "a photo of a wire fence",
        "a photo of a construction site fence",
        "a photo of a metal guardrail",
        "a photo of a corrugated metal construction hoarding",
        "a photo of a temporary metal fence panel",
        "a photo of a steel crowd control barricade",
        "a photo of a pedestrian guard railing",
    ),
    "other": (
        "a photo of a car",
        "a photo of a bicycle",
        "a photo of a person",
        "a photo of a wall",
        "a photo of a bush",
        "a photo of a road sign",
        "a dark photo at night",
        "a photo of a tree trunk",
    ),
}
GROUPS = tuple(PROMPT_GROUPS)  # column order of the scores: block, fence, other


class BarrierKindClassifier:
    """CLIP zero-shot scores of crops: (n, 3) mean logits of the block, fence and other prompts."""

    def __init__(self, clip_weights: str, device: Optional[str] = None, batch: int = 64) -> None:
        import clip
        import torch

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model, self.preprocess = clip.load(str(clip_weights), device=self.device, jit=False)
        self.model.eval()
        prompts = [p for g in GROUPS for p in PROMPT_GROUPS[g]]
        self.group_of = np.array([g for g in GROUPS for _ in PROMPT_GROUPS[g]])
        with torch.no_grad():
            tf = self.model.encode_text(clip.tokenize(prompts).to(self.device)).float()
        self.text = tf / tf.norm(dim=-1, keepdim=True)
        self.batch = batch

    def __call__(self, crops_rgb: List[np.ndarray]) -> np.ndarray:
        import torch
        from PIL import Image

        if not crops_rgb:
            return np.zeros((0, len(GROUPS)), dtype=np.float32)
        out = []
        with torch.no_grad():
            for j in range(0, len(crops_rgb), self.batch):
                px = torch.stack([self.preprocess(Image.fromarray(c)) for c in crops_rgb[j:j + self.batch]])
                f = self.model.encode_image(px.to(self.device)).float()
                f = f / f.norm(dim=-1, keepdim=True)
                logits = (100.0 * f @ self.text.T).cpu().numpy()
                out.append(np.stack([logits[:, self.group_of == g].mean(1) for g in GROUPS], axis=1))
        return np.concatenate(out)


@lru_cache(maxsize=2)
def get_classifier(clip_weights: str, device: Optional[str] = None) -> BarrierKindClassifier:
    logger.info("Loading CLIP for the barrier kind check from %s", clip_weights)
    return BarrierKindClassifier(clip_weights, device)


def drop_fence_barriers(
    preds_by_frame: Dict[int, List[CuboidPrediction3D]],
    calibs: Dict[int, object],
    get_image: Callable[[int, str], Optional[np.ndarray]],
    score_crops: Callable[[List[np.ndarray]], np.ndarray],
    *,
    fence_margin: float = 0.5,
    crops_per_track: int = 32,
    min_px: float = 12.0,
    cls_type: str = "barrier",
    scores_out: Optional[Dict[object, float]] = None,
) -> Tuple[Dict[int, List[CuboidPrediction3D]], int]:
    """Drop barrier tracks that the camera shows as a fence or railing. Returns the new lists and tracks dropped.

    ``score_crops`` maps RGB crops to (n, 3) scores of block, fence, other (``BarrierKindClassifier``). Each track is
    scored on up to ``crops_per_track`` of its crops, spread evenly over its frames; a box without a track id is its
    own track. Tracks without a usable crop are kept. ``fence_margin`` <= 0 turns it off. ``scores_out``, when given,
    receives each scored track's mean fence - block score.
    """
    if fence_margin <= 0.0:
        return preds_by_frame, 0
    groups: Dict[object, List[Tuple[float, int, str, Tuple[float, float, float, float]]]] = {}
    for f, preds in preds_by_frame.items():
        calib = calibs.get(f)
        if calib is None:
            continue
        for i, p in enumerate(preds):
            if p.cls_type != cls_type:
                continue
            v = best_view(cvat_cuboid_to_box7(p.cuboid_points), calib)
            if v is None or v[2] < 0.5:
                continue
            name, (x0, y0, x1, y1), _vis, _alloc = v
            if min(x1 - x0, y1 - y0) < min_px:
                continue
            key = p.track_id if p.track_id > 0 else ("box", f, i)
            groups.setdefault(key, []).append(((x1 - x0) * (y1 - y0), f, name, (x0, y0, x1, y1)))
    crops: List[np.ndarray] = []
    owner: List[object] = []
    jobs = []
    for key, items in groups.items():
        items = sorted(items, key=lambda t: t[1])
        if len(items) > crops_per_track:
            items = [items[int(k)] for k in np.linspace(0, len(items) - 1, crops_per_track).round()]
        for _area, f, name, bb in items:
            jobs.append((f, name, bb, key))
    for f, name, (x0, y0, x1, y1), key in sorted(jobs, key=lambda j: (j[0], j[1])):
        img = get_image(f, name)
        if img is None:
            continue
        mx, my = 0.1 * (x1 - x0), 0.1 * (y1 - y0)
        xa, ya = int(max(0, x0 - mx)), int(max(0, y0 - my))
        xb, yb = int(min(img.shape[1], x1 + mx)), int(min(img.shape[0], y1 + my))
        if xb - xa < 4 or yb - ya < 4:
            continue
        crops.append(cv2.cvtColor(img[ya:yb, xa:xb], cv2.COLOR_BGR2RGB))
        owner.append(key)
    if not crops:
        return preds_by_frame, 0
    scores = np.asarray(score_crops(crops), dtype=np.float64)
    per: Dict[object, List[np.ndarray]] = {}
    for key, s in zip(owner, scores):
        per.setdefault(key, []).append(s)
    fences = set()
    for key, ss in per.items():
        score = float(np.mean([s[1] - s[0] for s in ss]))
        if scores_out is not None:
            scores_out[key] = score
        if score > fence_margin:
            fences.add(key)
    if not fences:
        return preds_by_frame, 0
    out = {
        f: [p for i, p in enumerate(preds)
            if not (p.cls_type == cls_type and (p.track_id if p.track_id > 0 else ("box", f, i)) in fences)]
        for f, preds in preds_by_frame.items()
    }
    return out, len(fences)
