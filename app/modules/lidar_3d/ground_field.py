"""Shared LiDAR ground segmentation and continuous terrain elevation field.

Combines three complementary ideas in pure NumPy (no C++ bindings or ring-index requirement):

1. **Patchwork / Patchwork++** (Concentric Zone Model, Region-wise Ground Plane Fitting via PCA,
   Region-wise Vertical Plane Fitting, ring-free Reflected Noise Removal, and Ground Likelihood
   Estimation with inner-to-outer elevation propagation).
2. **GroundGrid** (variance-weighted 2D elevation rasterization and confidence-decayed outward
   spiral interpolation across occluded or sparse areas).
3. **TRAVEL** (kerb-step edge guard during interpolation so road and pavement elevations do not
   blur into each other across a 10-35 cm step).

A single ``GroundField`` per frame serves Auto-label, ``Fit ground``, and Auto QC.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from app.modules.lidar_3d.track_math import weighted_median

Plane = Tuple[float, float, float]  # z = a*x + b*y + c


@dataclass(frozen=True)
class CZMZone:
    r_min: float
    r_max: float
    n_rings: int
    n_sectors: int
    th_dist_m: float
    max_flatness_m: float


def default_czm_zones() -> Tuple[CZMZone, ...]:
    """Four concentric zones tuned for 32-beam sparse LiDAR (strict close-in, looser at range)."""
    return (
        CZMZone(0.0, 12.0, 3, 12, th_dist_m=0.12, max_flatness_m=0.07),
        CZMZone(12.0, 28.0, 3, 16, th_dist_m=0.15, max_flatness_m=0.09),
        CZMZone(28.0, 52.0, 2, 16, th_dist_m=0.20, max_flatness_m=0.11),
        CZMZone(52.0, 80.0, 1, 12, th_dist_m=0.25, max_flatness_m=0.13),
    )


@dataclass
class GroundFieldConfig:
    zones: Tuple[CZMZone, ...] = field(default_factory=default_czm_zones)
    sensor_height: Optional[float] = None
    ego_min_range_m: float = 1.8
    max_range_m: float = 80.0
    min_bin_pts: int = 6
    r_gpf_iters: int = 3
    r_vpf_iters: int = 2
    r_vpf_max_nz: float = 0.707
    r_vpf_dist_m: float = 0.15
    th_seeds_m: float = 0.35
    th_dist_below_m: float = 0.18
    rnr_drop_below_lpr_m: float = 0.30
    rnr_max_below_ref_m: float = 1.50
    max_above_ref_m: float = 2.50
    max_slope_deg: float = 15.0
    min_bin_spread_m: float = 0.25
    cell_size_m: float = 1.0
    max_cell_std_m: float = 0.12
    conf_std_scale_m: float = 0.04
    max_fill_steps: int = 16
    fill_decay: float = 0.78
    kerb_step_min_m: float = 0.10
    kerb_step_max_m: float = 0.35
    kerb_edge_weight: float = 0.15
    min_query_conf: float = 0.02
    local_plane_radius_m: float = 6.0
    local_plane_expand_m: float = 12.0
    local_plane_min_cells: int = 6
    local_plane_max_dev_deg: float = 8.0


def _plane_z_arr(plane: Plane, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    a, b, c = plane
    return a * x + b * y + c


def _plane_z_scalar(plane: Plane, x: float, y: float) -> float:
    return float(plane[0] * x + plane[1] * y + plane[2])


def _plane_normal(plane: Plane) -> np.ndarray:
    n = np.array([-plane[0], -plane[1], 1.0], dtype=np.float64)
    return n / np.linalg.norm(n)


def _plane_from_point_normal(mu: np.ndarray, normal: np.ndarray) -> Optional[Plane]:
    n = np.asarray(normal, dtype=np.float64)
    if n[2] < 0.0:
        n = -n
    if n[2] < 1e-6:
        return None
    a = -float(n[0] / n[2])
    b = -float(n[1] / n[2])
    c = float(np.dot(n, mu) / n[2])
    return (a, b, c)


def _lsq_plane(pts: np.ndarray) -> Optional[Plane]:
    if len(pts) < 3:
        return None
    A = np.column_stack([pts[:, 0], pts[:, 1], np.ones(len(pts), dtype=np.float64)])
    sol, *_ = np.linalg.lstsq(A, pts[:, 2], rcond=None)
    return float(sol[0]), float(sol[1]), float(sol[2])


def _pca_plane(pts: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(mean, normal_up, eigvals_ascending)`` for an ``(M, 3)`` array."""
    mu = np.mean(pts, axis=0)
    centered = pts - mu
    cov = (centered.T @ centered) / max(1, len(pts))
    eigvals, eigvecs = np.linalg.eigh(cov)
    n = eigvecs[:, 0].copy()
    if n[2] < 0.0:
        n = -n
    return mu, n, np.maximum(0.0, eigvals)


def _deterministic_ransac_plane(
    pts: np.ndarray,
    inlier_m: float,
    min_nz: float,
    iterations: int = 80,
) -> Optional[Plane]:
    n_pts = len(pts)
    if n_pts < 3:
        return None
    rng = np.random.default_rng(0)
    best_mask: Optional[np.ndarray] = None
    best_count = 0
    for _ in range(iterations):
        p0, p1, p2 = pts[rng.choice(n_pts, 3, replace=False)]
        nrm = np.cross(p1 - p0, p2 - p0)
        norm = float(np.linalg.norm(nrm))
        if norm < 1e-9:
            continue
        nrm /= norm
        if nrm[2] < 0.0:
            nrm = -nrm
        if float(nrm[2]) < min_nz:
            continue
        mask = np.abs((pts - p0) @ nrm) <= inlier_m
        cnt = int(np.count_nonzero(mask))
        if cnt > best_count:
            best_count = cnt
            best_mask = mask
    if best_mask is None or best_count < 3:
        return None
    plane = _lsq_plane(pts[best_mask])
    if plane is None or _plane_normal(plane)[2] < min_nz:
        return None
    return plane


def _fit_reference_plane(xyz: np.ndarray, cfg: GroundFieldConfig) -> Optional[Plane]:
    """Fit a robust upright reference road plane under/near the ego vehicle."""
    if len(xyz) < 3:
        return None
    r = np.hypot(xyz[:, 0], xyz[:, 1])
    pool = xyz[r <= 30.0]
    if len(pool) < 30:
        pool = xyz
    else:
        r_pool = r[r <= 30.0]
        outer = pool[r_pool >= cfg.ego_min_range_m]
        if len(outer) >= 30:
            pool = outer
    if cfg.sensor_height is not None:
        h = float(cfg.sensor_height)
        band = pool[(pool[:, 2] >= -h - 1.0) & (pool[:, 2] <= -h + 0.8)]
        if len(band) >= 30:
            pool = band

    if len(pool) < 6:
        z_med = float(np.median(pool[:, 2]))
        return (0.0, 0.0, z_med)

    min_nz = math.cos(math.radians(cfg.max_slope_deg))
    q25 = float(np.percentile(pool[:, 2], 25))
    bottom = pool[pool[:, 2] <= q25]
    if len(bottom) < 6:
        idx = np.argsort(pool[:, 2])[: min(len(pool), max(6, len(pool) // 4))]
        bottom = pool[idx]

    med_bot = float(np.median(bottom[:, 2]))
    seeds = bottom[bottom[:, 2] >= med_bot - 0.45]
    if len(seeds) < 6:
        seeds = bottom

    work = seeds
    best_plane: Optional[Plane] = None
    for _ in range(4):
        if len(work) < 6:
            break
        mu, n, eigvals = _pca_plane(work)
        if float(n[2]) < min_nz or math.sqrt(float(eigvals[1])) < cfg.min_bin_spread_m:
            break
        cand = _plane_from_point_normal(mu, n)
        if cand is None:
            break
        signed = (pool - mu) @ n
        inl = pool[(signed >= -0.18) & (signed <= 0.18)]
        if len(inl) < 6:
            break
        best_plane = cand
        work = inl

    if best_plane is not None:
        return best_plane

    sample = pool if len(pool) <= 6000 else pool[np.random.default_rng(0).choice(len(pool), 6000, replace=False)]
    ransac_fit = _deterministic_ransac_plane(sample, inlier_m=0.15, min_nz=min_nz)
    if ransac_fit is not None:
        return ransac_fit

    return (0.0, 0.0, med_bot)


def _fit_bin_rgpf(
    bin_pts: np.ndarray,
    zone: CZMZone,
    ref_normal: np.ndarray,
    cfg: GroundFieldConfig,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, float, np.ndarray]]:
    """Run R-VPF + ring-free RNR + iterative R-GPF on one CZM bin.

    Returns ``(inlier_local_indices, mu, normal, flatness, work_indices)`` or ``None``.
    """
    n_bin = len(bin_pts)
    if n_bin < cfg.min_bin_pts:
        return None

    work_idx = np.arange(n_bin, dtype=np.int64)
    # R-VPF: peel dominant vertical planes (walls, building facades) before ground fitting
    for _ in range(cfg.r_vpf_iters):
        if len(work_idx) < cfg.min_bin_pts:
            break
        w_pts = bin_pts[work_idx]
        mu, n, _eig = _pca_plane(w_pts)
        if float(n[2]) >= cfg.r_vpf_max_nz:
            break
        keep = np.abs((w_pts - mu) @ n) > cfg.r_vpf_dist_m
        if int(np.count_nonzero(keep)) < cfg.min_bin_pts:
            break
        work_idx = work_idx[keep]

    if len(work_idx) < cfg.min_bin_pts:
        return None

    # Ring-free RNR: find lowest-point representative and discard downward reflection spikes
    w_pts = bin_pts[work_idx]
    z_sorted = np.sort(w_pts[:, 2])
    num_lpr = max(4, min(20, len(z_sorted) // 4 + 2))
    lpr_z = float(np.median(z_sorted[:num_lpr]))
    keep_rnr = w_pts[:, 2] >= (lpr_z - cfg.rnr_drop_below_lpr_m)
    if int(np.count_nonzero(keep_rnr)) < cfg.min_bin_pts:
        return None
    work_idx = work_idx[keep_rnr]
    w_pts = bin_pts[work_idx]

    # Recompute LPR after RNR cleaning
    z_sorted = np.sort(w_pts[:, 2])
    num_lpr = max(4, min(20, len(z_sorted) // 4 + 2))
    lpr_z = float(np.median(z_sorted[:num_lpr]))

    seed_mask = w_pts[:, 2] <= (lpr_z + cfg.th_seeds_m)
    if int(np.count_nonzero(seed_mask)) < 3:
        order = np.argsort(w_pts[:, 2])
        seed_mask = np.zeros(len(w_pts), dtype=bool)
        seed_mask[order[: min(3, len(w_pts))]] = True

    inl_mask = seed_mask
    mu = np.mean(w_pts[inl_mask], axis=0)
    n = ref_normal.copy()
    flatness = float("inf")

    for _ in range(cfg.r_gpf_iters):
        cur_pts = w_pts[inl_mask]
        if len(cur_pts) < 3:
            return None
        mu_p, n_p, eigvals = _pca_plane(cur_pts)
        spread = math.sqrt(float(eigvals[1]))
        if spread < cfg.min_bin_spread_m:
            # Degenerate single-ring arc at far range: lock normal to reference plane
            n = ref_normal.copy()
            mu = np.median(cur_pts, axis=0)
            flatness = float(np.std((cur_pts - mu) @ n))
        else:
            n = n_p
            mu = mu_p
            flatness = math.sqrt(float(eigvals[0]))
        signed = (w_pts - mu) @ n
        next_mask = (signed >= -cfg.th_dist_below_m) & (signed <= zone.th_dist_m)
        if int(np.count_nonzero(next_mask)) < cfg.min_bin_pts:
            break
        inl_mask = next_mask

    inliers_work = w_pts[inl_mask]
    if len(inliers_work) < cfg.min_bin_pts:
        return None
    # Final flatness on accepted inliers
    _, _, eig_final = _pca_plane(inliers_work)
    if math.sqrt(float(eig_final[1])) < cfg.min_bin_spread_m:
        flatness = float(np.std((inliers_work - mu) @ n))
    else:
        flatness = math.sqrt(float(eig_final[0]))
    return work_idx[inl_mask], mu, n, flatness, work_idx


def segment_ground_czm(
    points: np.ndarray,
    cfg: Optional[GroundFieldConfig] = None,
) -> Tuple[np.ndarray, Optional[Plane]]:
    """Segment ground points from an ``(N, 3+)`` array without requiring ring indices.

    Returns ``(ground_mask, ref_plane)``.
    """
    cfg = cfg or GroundFieldConfig()
    pts = np.asarray(points)
    n_total = len(pts)
    ground_mask = np.zeros(n_total, dtype=bool)
    if n_total == 0:
        return ground_mask, None

    xyz_all = np.asarray(pts[:, :3], dtype=np.float64)
    finite_mask = np.all(np.isfinite(xyz_all), axis=1)
    finite_idx = np.flatnonzero(finite_mask)
    if len(finite_idx) < 3:
        return ground_mask, None

    xyz = xyz_all[finite_idx]
    ref_plane = _fit_reference_plane(xyz, cfg)
    if ref_plane is None:
        return ground_mask, None
    ref_normal = _plane_normal(ref_plane)

    if len(xyz) < cfg.min_bin_pts:
        dz = np.abs(xyz[:, 2] - _plane_z_arr(ref_plane, xyz[:, 0], xyz[:, 1]))
        ground_mask[finite_idx[dz <= 0.15]] = True
        return ground_mask, ref_plane

    r = np.hypot(xyz[:, 0], xyz[:, 1])
    ref_z = _plane_z_arr(ref_plane, xyz[:, 0], xyz[:, 1])
    cand_mask = (
        (r <= cfg.max_range_m)
        & (xyz[:, 2] >= ref_z - (cfg.rnr_max_below_ref_m + 0.08 * r))
        & (xyz[:, 2] <= ref_z + (cfg.max_above_ref_m + 0.08 * r))
    )
    cand_local = np.flatnonzero(cand_mask)
    if len(cand_local) < cfg.min_bin_pts:
        dz = np.abs(xyz[:, 2] - ref_z)
        ground_mask[finite_idx[dz <= 0.15]] = True
        return ground_mask, ref_plane

    c_xyz = xyz[cand_local]
    c_r = r[cand_local]
    c_theta = np.arctan2(c_xyz[:, 1], c_xyz[:, 0]) + math.pi  # [0, 2*pi]

    # Build flat ring table across all CZM zones
    ring_meta: List[Tuple[int, CZMZone, float, float]] = []
    zone_ring_offsets: List[int] = []
    total_rings = 0
    for zi, zone in enumerate(cfg.zones):
        zone_ring_offsets.append(total_rings)
        dr = (zone.r_max - zone.r_min) / max(1, zone.n_rings)
        for ri in range(zone.n_rings):
            ring_meta.append((zi, zone, zone.r_min + ri * dr, zone.r_min + (ri + 1) * dr))
        total_rings += zone.n_rings

    # Assign each candidate point to (global_ring, sector) in vectorized fashion
    ring_ids = np.full(len(c_xyz), -1, dtype=np.int32)
    sector_ids = np.full(len(c_xyz), -1, dtype=np.int32)
    for zi, zone in enumerate(cfg.zones):
        in_z = (c_r >= zone.r_min) & (c_r < zone.r_max if zi + 1 < len(cfg.zones) else c_r <= zone.r_max)
        if not np.any(in_z):
            continue
        dr = (zone.r_max - zone.r_min) / max(1, zone.n_rings)
        loc_r = np.clip(np.floor((c_r[in_z] - zone.r_min) / max(1e-6, dr)).astype(np.int32), 0, zone.n_rings - 1)
        loc_s = np.clip(
            np.floor(c_theta[in_z] / (2.0 * math.pi / zone.n_sectors)).astype(np.int32),
            0,
            zone.n_sectors - 1,
        )
        ring_ids[in_z] = zone_ring_offsets[zi] + loc_r
        sector_ids[in_z] = loc_s

    valid_bin = ring_ids >= 0
    if not np.any(valid_bin):
        dz = np.abs(xyz[:, 2] - ref_z)
        ground_mask[finite_idx[dz <= 0.15]] = True
        return ground_mask, ref_plane

    max_sectors = max(z.n_sectors for z in cfg.zones)
    flat_ids = ring_ids[valid_bin].astype(np.int64) * max_sectors + sector_ids[valid_bin].astype(np.int64)
    valid_cand = cand_local[valid_bin]

    order = np.argsort(flat_ids, kind="mergesort")
    sorted_ids = flat_ids[order]
    sorted_cand = valid_cand[order]
    breaks = np.flatnonzero(np.concatenate([[True], sorted_ids[1:] != sorted_ids[:-1]]))
    ends = np.append(breaks[1:], len(sorted_ids))

    # Index slices by (global_ring, sector)
    bins_by_ring: List[Dict[int, np.ndarray]] = [{} for _ in range(total_rings)]
    for s0, e0 in zip(breaks.tolist(), ends.tolist()):
        fid = int(sorted_ids[s0])
        gr = fid // max_sectors
        sec = fid % max_sectors
        bins_by_ring[gr][sec] = sorted_cand[s0:e0]

    min_nz_global = math.cos(math.radians(cfg.max_slope_deg))
    min_n_ref_sparse = math.cos(math.radians(10.0))
    accepted: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray]] = {}
    selected_xyz_idx: List[np.ndarray] = []

    for gr in range(total_rings):
        zi, zone, r_lo, r_hi = ring_meta[gr]
        r_bin = 0.5 * (r_lo + r_hi)
        n_sec = zone.n_sectors
        ring_bins = bins_by_ring[gr]
        if not ring_bins:
            continue

        # Sort sectors by point count descending so well-supported road sectors seed neighbors first
        for sec in sorted(ring_bins, key=lambda s: -len(ring_bins[s])):
            pt_idx = ring_bins[sec]
            bin_pts = xyz[pt_idx]
            fit = _fit_bin_rgpf(bin_pts, zone, ref_normal, cfg)
            mu_est = np.mean(bin_pts, axis=0) if fit is None else fit[1]

            # Gather already-accepted neighbor bins (previous ring by angle + adjacent sectors in this ring)
            nb_planes: List[Tuple[np.ndarray, np.ndarray]] = []
            if gr > 0:
                prev_n_sec = ring_meta[gr - 1][1].n_sectors
                theta_c = ((sec + 0.5) / n_sec) * (2.0 * math.pi)
                prev_sec = int(math.floor(theta_c / (2.0 * math.pi / prev_n_sec))) % prev_n_sec
                for d_sec in (-1, 0, 1):
                    key = (gr - 1, (prev_sec + d_sec) % prev_n_sec)
                    if key in accepted:
                        nb_planes.append(accepted[key])
            for d_sec in (-1, 1):
                key = (gr, (sec + d_sec) % n_sec)
                if key in accepted:
                    nb_planes.append(accepted[key])

            if nb_planes:
                z_preds = []
                dists = []
                for nb_mu, nb_n in nb_planes:
                    nb_plane = _plane_from_point_normal(nb_mu, nb_n)
                    if nb_plane is not None:
                        z_preds.append(_plane_z_scalar(nb_plane, float(mu_est[0]), float(mu_est[1])))
                    else:
                        z_preds.append(float(nb_mu[2]))
                    dists.append(math.hypot(float(mu_est[0] - nb_mu[0]), float(mu_est[1] - nb_mu[1])))
                z_exp = float(np.median(z_preds))
                elev_tol = max(0.35, 0.12 * min(dists))
            else:
                z_exp = _plane_z_scalar(ref_plane, float(mu_est[0]), float(mu_est[1]))
                elev_tol = 0.50 if zi == 0 else min(1.8, 0.45 + 0.02 * r_bin)

            if fit is not None:
                inl_loc, mu, n, flatness, work_loc = fit
                upright_ok = float(n[2]) >= min_nz_global and (
                    len(inl_loc) >= 20 or float(np.dot(n, ref_normal)) >= min_n_ref_sparse
                )
                flat_ok = flatness <= zone.max_flatness_m
                elev_ok = abs(float(mu[2]) - z_exp) <= elev_tol
                if upright_ok and flat_ok and elev_ok:
                    accepted[(gr, sec)] = (mu, n)
                    selected_xyz_idx.append(pt_idx[inl_loc])
                    continue
                work_pts_idx = pt_idx[work_loc]
            else:
                work_pts_idx = pt_idx

            # Spatial revert: recover valid road points near z_exp with reference normal when clutter skews PCA
            if len(work_pts_idx) >= cfg.min_bin_pts:
                w_pts = xyz[work_pts_idx]
                anchor = np.array([float(mu_est[0]), float(mu_est[1]), z_exp], dtype=np.float64)
                signed = (w_pts - anchor) @ ref_normal
                rev = (signed >= -cfg.th_dist_below_m) & (signed <= zone.th_dist_m)
                if int(np.count_nonzero(rev)) >= cfg.min_bin_pts:
                    rev_pts = w_pts[rev]
                    rev_std = float(np.std((rev_pts - np.mean(rev_pts, axis=0)) @ ref_normal))
                    if rev_std <= zone.max_flatness_m:
                        rev_mu = np.mean(rev_pts, axis=0)
                        accepted[(gr, sec)] = (rev_mu, ref_normal)
                        selected_xyz_idx.append(work_pts_idx[rev])

    if selected_xyz_idx:
        chosen = np.concatenate(selected_xyz_idx)
        ground_mask[finite_idx[chosen]] = True

    if int(np.count_nonzero(ground_mask)) < 10:
        dz = np.abs(xyz[:, 2] - ref_z)
        ground_mask[finite_idx[dz <= 0.15]] = True

    return ground_mask, ref_plane


def _solve_huber_plane(
    dx: np.ndarray,
    dy: np.ndarray,
    dz: np.ndarray,
    weights: np.ndarray,
    delta: float = 0.06,
    iters: int = 3,
) -> Optional[Tuple[float, float, float]]:
    """Weighted Huber IRLS solving ``dz ~ a*dx + b*dy + c`` around local origin ``(0, 0)``."""
    A = np.column_stack([dx, dy, np.ones(len(dx), dtype=np.float64)])
    w = weights.astype(np.float64).copy()
    sol: Optional[np.ndarray] = None
    for _ in range(iters):
        sw = np.sqrt(np.maximum(1e-9, w))
        Aw = A * sw[:, None]
        bw = dz * sw
        try:
            sol, *_ = np.linalg.lstsq(Aw, bw, rcond=None)
        except np.linalg.LinAlgError:
            return None
        resid = np.abs(dz - (A @ sol))
        huber = np.where(resid <= delta, 1.0, delta / np.maximum(1e-9, resid))
        w = weights * huber
    if sol is None:
        return None
    return float(sol[0]), float(sol[1]), float(sol[2])


class GroundField:
    """Continuous 2D ground elevation field rasterized from segmented ground points."""

    def __init__(
        self,
        *,
        cfg: GroundFieldConfig,
        ref_plane: Optional[Plane],
        ground_mask: np.ndarray,
        origin_x: float,
        origin_y: float,
        cell_size_m: float,
        z_grid: np.ndarray,
        conf_grid: np.ndarray,
        obs_z: np.ndarray,
        obs_var: np.ndarray,
        obs_conf: np.ndarray,
        obs_count: np.ndarray,
    ) -> None:
        self.cfg = cfg
        self.ref_plane = ref_plane
        self.ground_mask = ground_mask
        self.origin_x = float(origin_x)
        self.origin_y = float(origin_y)
        self.cell_size_m = float(cell_size_m)
        self.z_grid = z_grid
        self.conf_grid = conf_grid
        self.obs_z = obs_z
        self.obs_var = obs_var
        self.obs_conf = obs_conf
        self.obs_count = obs_count
        self.nx, self.ny = z_grid.shape

        if ref_plane is not None:
            n = _plane_normal(ref_plane)
            d = -float(n[2] * ref_plane[2])
            self.plane_model = np.array([n[0], n[1], n[2], d], dtype=np.float64)
        else:
            h = float(cfg.sensor_height) if cfg.sensor_height is not None else 1.84
            self.plane_model = np.array([0.0, 0.0, 1.0, h], dtype=np.float64)

        # Precompute observed cell centres for fast local_plane queries
        if self.nx > 0 and self.ny > 0:
            ox_idx, oy_idx = np.nonzero(self.obs_conf >= 0.08)
            self._obs_cx = self.origin_x + (ox_idx.astype(np.float64) + 0.5) * self.cell_size_m
            self._obs_cy = self.origin_y + (oy_idx.astype(np.float64) + 0.5) * self.cell_size_m
            self._obs_cz = self.obs_z[ox_idx, oy_idx]
            self._obs_cw = self.obs_conf[ox_idx, oy_idx]
        else:
            self._obs_cx = np.zeros(0, dtype=np.float64)
            self._obs_cy = np.zeros(0, dtype=np.float64)
            self._obs_cz = np.zeros(0, dtype=np.float64)
            self._obs_cw = np.zeros(0, dtype=np.float64)

    def plane_z(self, x: float, y: float) -> float:
        if self.ref_plane is not None:
            return _plane_z_scalar(self.ref_plane, float(x), float(y))
        a, b, c, d = self.plane_model
        if abs(c) < 1e-3:
            return -1.84
        return float(-(a * x + b * y + d) / c)

    def _query_batch_xy(self, x: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        n = len(x)
        if self.ref_plane is not None:
            base_z = _plane_z_arr(self.ref_plane, x, y)
        else:
            base_z = np.full(n, -1.84, dtype=np.float64)

        if self.nx == 0 or self.ny == 0:
            return base_z, np.zeros(n, dtype=np.float64)

        fx = (x - self.origin_x) / self.cell_size_m - 0.5
        fy = (y - self.origin_y) / self.cell_size_m - 0.5
        i0 = np.floor(fx).astype(np.int64)
        j0 = np.floor(fy).astype(np.int64)
        tx = fx - i0
        ty = fy - j0

        w_sum = np.zeros(n, dtype=np.float64)
        wz_sum = np.zeros(n, dtype=np.float64)
        conf_sum = np.zeros(n, dtype=np.float64)
        bilin_sum = np.zeros(n, dtype=np.float64)

        for di, wx in ((0, 1.0 - tx), (1, tx)):
            ii = i0 + di
            vx = (ii >= 0) & (ii < self.nx)
            ii_c = np.clip(ii, 0, self.nx - 1)
            for dj, wy in ((0, 1.0 - ty), (1, ty)):
                jj = j0 + dj
                valid = vx & (jj >= 0) & (jj < self.ny)
                jj_c = np.clip(jj, 0, self.ny - 1)
                bw = np.where(valid, wx * wy, 0.0)
                c_val = self.conf_grid[ii_c, jj_c]
                z_val = self.z_grid[ii_c, jj_c]
                has = valid & (c_val > 0.0)
                w = np.where(has, bw * c_val, 0.0)
                w_sum += w
                wz_sum += w * np.where(has, z_val, 0.0)
                conf_sum += np.where(has, bw * c_val, 0.0)
                bilin_sum += np.where(has, bw, 0.0)

        out_conf = np.where(bilin_sum > 1e-6, conf_sum / np.maximum(1e-6, bilin_sum), 0.0)
        z_interp = np.where(w_sum > 1e-9, wz_sum / np.maximum(1e-9, w_sum), base_z)

        # Blend smoothly down to reference plane when confidence falls below 0.08
        min_c = self.cfg.min_query_conf
        alpha = np.clip((out_conf - min_c) / max(1e-6, 0.08 - min_c), 0.0, 1.0)
        out_z = np.where(out_conf >= 0.08, z_interp, np.where(out_conf >= min_c, alpha * z_interp + (1.0 - alpha) * base_z, base_z))
        return out_z, out_conf

    def ground_z(self, x: float, y: float) -> float:
        z_arr, _ = self._query_batch_xy(np.array([float(x)]), np.array([float(y)]))
        return float(z_arr[0])

    def ground_z_batch(self, xy: np.ndarray) -> np.ndarray:
        arr = np.asarray(xy, dtype=np.float64)
        if len(arr) == 0:
            return np.zeros(0, dtype=np.float64)
        z_arr, _ = self._query_batch_xy(arr[:, 0], arr[:, 1])
        return z_arr

    def confidence(self, x: float, y: float) -> float:
        _, c_arr = self._query_batch_xy(np.array([float(x)]), np.array([float(y)]))
        return float(c_arr[0])

    def local_plane(
        self,
        x: float,
        y: float,
        *,
        radius_m: Optional[float] = None,
        expand_m: Optional[float] = None,
        min_cells: Optional[int] = None,
        ref_plane: Optional[Plane] = None,
        exclude_box: Optional[Sequence[float]] = None,
    ) -> Optional[Tuple[Plane, float, int, float]]:
        """Fit a local road plane around ``(x, y)`` from observed ground cells.

        Returns ``(plane, rms, n_cells, decayed_conf)`` or ``None`` if no observed cells exist nearby.
        """
        if len(self._obs_cx) == 0:
            return None

        r0 = self.cfg.local_plane_radius_m if radius_m is None else float(radius_m)
        r1 = self.cfg.local_plane_expand_m if expand_m is None else float(expand_m)
        need = self.cfg.local_plane_min_cells if min_cells is None else int(min_cells)
        ref = ref_plane if ref_plane is not None else self.ref_plane
        ref_ab = (ref[0], ref[1]) if ref is not None else (0.0, 0.0)
        ref_n = _plane_normal((ref_ab[0], ref_ab[1], 0.0))

        dx_all = self._obs_cx - float(x)
        dy_all = self._obs_cy - float(y)
        dist_all = np.hypot(dx_all, dy_all)

        allowed = np.ones(len(self._obs_cx), dtype=bool)
        if exclude_box is not None and len(exclude_box) >= 7:
            bx, by = float(exclude_box[0]), float(exclude_box[1])
            hl = 0.5 * float(exclude_box[3]) + 0.25
            hw = 0.5 * float(exclude_box[4]) + 0.25
            yaw = float(exclude_box[6])
            c, s = math.cos(yaw), math.sin(yaw)
            ox = self._obs_cx - bx
            oy = self._obs_cy - by
            u = ox * c + oy * s
            v = -ox * s + oy * c
            allowed = (np.abs(u) > hl) | (np.abs(v) > hw)

        used_r = r0
        sel = allowed & (dist_all <= r0)
        if int(np.count_nonzero(sel)) < need and r1 > r0:
            sel = allowed & (dist_all <= r1)
            used_r = r1
        n_cells = int(np.count_nonzero(sel))
        if n_cells == 0:
            return None

        dx = dx_all[sel]
        dy = dy_all[sel]
        cz = self._obs_cz[sel]
        cw = self._obs_cw[sel]
        d = dist_all[sel]

        min_dist = float(np.min(d))
        decayed_conf = float(np.mean(cw)) * (self.cfg.fill_decay ** (min_dist / max(0.25, self.cell_size_m)))

        sigma = max(1.0, 0.6 * used_r)
        w = cw * np.exp(-0.5 * (d / sigma) ** 2)
        w_sum = float(np.sum(w))
        if w_sum <= 1e-9:
            return None

        x_bar = float(np.sum(w * dx) / w_sum)
        y_bar = float(np.sum(w * dy) / w_sum)
        ux = dx - x_bar
        uy = dy - y_bar
        cov_xy = np.array(
            [
                [float(np.sum(w * ux * ux) / w_sum), float(np.sum(w * ux * uy) / w_sum)],
                [float(np.sum(w * ux * uy) / w_sum), float(np.sum(w * uy * uy) / w_sum)],
            ],
            dtype=np.float64,
        )
        min_eig = float(np.linalg.eigvalsh(cov_xy)[0])
        centroid_off = math.hypot(x_bar, y_bar)

        plane: Optional[Plane] = None
        min_nz = math.cos(math.radians(self.cfg.max_slope_deg))
        max_dev_cos = math.cos(math.radians(self.cfg.local_plane_max_dev_deg))

        if n_cells >= need and min_eig >= 1.5:
            sol = _solve_huber_plane(dx, dy, cz, w)
            if sol is not None:
                a, b, c_local = sol
                cand_n = _plane_normal((a, b, 0.0))
                dev_cos = float(np.dot(cand_n, ref_n))
                slope_ok = float(cand_n[2]) >= min_nz and dev_cos >= max_dev_cos
                # Guard against extrapolating a tilted plane from an off-centre cluster of cells
                off_ok = centroid_off <= 0.75 * used_r or dev_cos >= math.cos(math.radians(3.0))
                if slope_ok and off_ok:
                    c_global = c_local - a * float(x) - b * float(y)
                    plane = (a, b, c_global)

        if plane is None:
            a, b = ref_ab
            resid_z = cz - (a * self._obs_cx[sel] + b * self._obs_cy[sel])
            c_global = weighted_median(resid_z, w)
            plane = (float(a), float(b), float(c_global))

        resid = cz - _plane_z_arr(plane, self._obs_cx[sel], self._obs_cy[sel])
        rms = float(math.sqrt(float(np.sum(w * resid * resid) / w_sum)))
        return plane, rms, n_cells, decayed_conf


_NEIGHBOUR_SHIFTS: Tuple[Tuple[int, int, float, float], ...] = (
    (-1, 0, 1.0, 1.0),
    (1, 0, 1.0, 1.0),
    (0, -1, 1.0, 1.0),
    (0, 1, 1.0, 1.0),
    (-1, -1, 0.70710678, 0.92),
    (-1, 1, 0.70710678, 0.92),
    (1, -1, 0.70710678, 0.92),
    (1, 1, 0.70710678, 0.92),
)


def _propagate_terrain(
    obs_z: np.ndarray,
    obs_var: np.ndarray,
    obs_conf: np.ndarray,
    cfg: GroundFieldConfig,
) -> Tuple[np.ndarray, np.ndarray]:
    """Outward confidence-weighted 3x3 terrain interpolation with kerb-step edge guard."""
    nx, ny = obs_z.shape
    z_grid = obs_z.copy()
    conf_grid = obs_conf.copy()
    if nx == 0 or ny == 0 or not np.any(obs_conf > 0.0):
        return z_grid, conf_grid

    flat_mask = (obs_conf > 0.0) & (obs_var < 0.0025)

    for _ in range(cfg.max_fill_steps):
        unfilled = conf_grid <= 0.0
        if not np.any(unfilled):
            break

        # 1. Find highest-confidence neighbor per unfilled cell to anchor kerb-step comparison
        anchor_z = np.zeros((nx, ny), dtype=np.float64)
        best_score = np.zeros((nx, ny), dtype=np.float64)
        for dx, dy, spatial_w, _ in _NEIGHBOUR_SHIFTS:
            sx0, sx1 = max(0, -dx), min(nx, nx - dx)
            tx0, tx1 = max(0, dx), min(nx, nx + dx)
            sy0, sy1 = max(0, -dy), min(ny, ny - dy)
            ty0, ty1 = max(0, dy), min(ny, ny + dy)
            nb_c = conf_grid[sx0:sx1, sy0:sy1]
            nb_z = z_grid[sx0:sx1, sy0:sy1]
            score = spatial_w * nb_c
            better = unfilled[tx0:tx1, ty0:ty1] & (nb_c > 0.0) & (score > best_score[tx0:tx1, ty0:ty1])
            cur_bs = best_score[tx0:tx1, ty0:ty1]
            cur_az = anchor_z[tx0:tx1, ty0:ty1]
            cur_bs[better] = score[better]
            cur_az[better] = nb_z[better]

        has_nb = unfilled & (best_score > 0.0)
        if not np.any(has_nb):
            break

        # 2. Confidence-weighted 3x3 blend with TRAVEL kerb-step edge attenuation
        w_sum = np.zeros((nx, ny), dtype=np.float64)
        wz_sum = np.zeros((nx, ny), dtype=np.float64)
        new_conf = np.zeros((nx, ny), dtype=np.float64)

        for dx, dy, spatial_w, diag_decay in _NEIGHBOUR_SHIFTS:
            sx0, sx1 = max(0, -dx), min(nx, nx - dx)
            tx0, tx1 = max(0, dx), min(nx, nx + dx)
            sy0, sy1 = max(0, -dy), min(ny, ny - dy)
            ty0, ty1 = max(0, dy), min(ny, ny + dy)

            nb_c = conf_grid[sx0:sx1, sy0:sy1]
            nb_z = z_grid[sx0:sx1, sy0:sy1]
            nb_flat = flat_mask[sx0:sx1, sy0:sy1]
            tgt_mask = has_nb[tx0:tx1, ty0:ty1] & (nb_c > 0.0)
            if not np.any(tgt_mask):
                continue

            dz_step = np.abs(nb_z - anchor_z[tx0:tx1, ty0:ty1])
            is_kerb = nb_flat & (dz_step >= cfg.kerb_step_min_m) & (dz_step <= cfg.kerb_step_max_m)
            edge_w = np.where(is_kerb, cfg.kerb_edge_weight, 1.0)
            w = np.where(tgt_mask, spatial_w * nb_c * edge_w, 0.0)

            w_sum[tx0:tx1, ty0:ty1] += w
            wz_sum[tx0:tx1, ty0:ty1] += w * nb_z
            prop_c = np.where(tgt_mask, nb_c * cfg.fill_decay * diag_decay, 0.0)
            new_conf[tx0:tx1, ty0:ty1] = np.maximum(new_conf[tx0:tx1, ty0:ty1], prop_c)

        fill_now = has_nb & (w_sum > 1e-12) & (new_conf >= cfg.min_query_conf * 0.5)
        if not np.any(fill_now):
            break
        z_grid[fill_now] = wz_sum[fill_now] / w_sum[fill_now]
        conf_grid[fill_now] = new_conf[fill_now]

    return z_grid, conf_grid


def build_ground_field(
    points: np.ndarray,
    cfg: Optional[GroundFieldConfig] = None,
    *,
    sensor_height: Optional[float] = None,
) -> GroundField:
    """Segment ground points and construct a continuous 2D ``GroundField`` for one scan."""
    cfg = cfg or GroundFieldConfig()
    if sensor_height is not None and cfg.sensor_height is None:
        cfg = replace(cfg, sensor_height=float(sensor_height))

    pts = np.asarray(points)
    ground_mask, ref_plane = segment_ground_czm(pts, cfg)
    g_pts = np.asarray(pts[ground_mask, :3], dtype=np.float64) if int(np.count_nonzero(ground_mask)) > 0 else np.zeros((0, 3), dtype=np.float64)

    cell = max(0.25, float(cfg.cell_size_m))
    if len(g_pts) == 0:
        empty_f = np.zeros((0, 0), dtype=np.float64)
        empty_i = np.zeros((0, 0), dtype=np.int64)
        return GroundField(
            cfg=cfg,
            ref_plane=ref_plane,
            ground_mask=ground_mask,
            origin_x=0.0,
            origin_y=0.0,
            cell_size_m=cell,
            z_grid=empty_f,
            conf_grid=empty_f,
            obs_z=empty_f,
            obs_var=empty_f,
            obs_conf=empty_f,
            obs_count=empty_i,
        )

    pad = cfg.max_fill_steps * cell
    min_x = max(-cfg.max_range_m, float(np.min(g_pts[:, 0])) - pad)
    max_x = min(cfg.max_range_m, float(np.max(g_pts[:, 0])) + pad)
    min_y = max(-cfg.max_range_m, float(np.min(g_pts[:, 1])) - pad)
    max_y = min(cfg.max_range_m, float(np.max(g_pts[:, 1])) + pad)

    origin_x = math.floor(min_x / cell) * cell
    origin_y = math.floor(min_y / cell) * cell
    nx = max(1, int(math.ceil((max_x - origin_x) / cell)) + 1)
    ny = max(1, int(math.ceil((max_y - origin_y) / cell)) + 1)

    ix = np.floor((g_pts[:, 0] - origin_x) / cell).astype(np.int64)
    iy = np.floor((g_pts[:, 1] - origin_y) / cell).astype(np.int64)
    in_bounds = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
    ix = ix[in_bounds]
    iy = iy[in_bounds]
    gz = g_pts[in_bounds, 2]

    flat = ix * ny + iy
    size = nx * ny
    cnt_flat = np.bincount(flat, minlength=size)
    sum_z_flat = np.bincount(flat, weights=gz, minlength=size)
    sum_z2_flat = np.bincount(flat, weights=gz * gz, minlength=size)

    obs_count = cnt_flat.reshape(nx, ny)
    valid = obs_count > 0
    obs_z = np.zeros((nx, ny), dtype=np.float64)
    obs_var = np.zeros((nx, ny), dtype=np.float64)
    obs_conf = np.zeros((nx, ny), dtype=np.float64)

    obs_z[valid] = sum_z_flat.reshape(nx, ny)[valid] / obs_count[valid]
    raw_var = sum_z2_flat.reshape(nx, ny)[valid] / obs_count[valid] - obs_z[valid] ** 2
    obs_var[valid] = np.maximum(0.0, raw_var)

    cnt_v = obs_count[valid].astype(np.float64)
    var_v = obs_var[valid]
    conf_v = (cnt_v / (cnt_v + 3.0)) / (1.0 + var_v / max(1e-6, cfg.conf_std_scale_m ** 2))

    max_var = cfg.max_cell_std_m ** 2
    hard_var = (2.0 * cfg.max_cell_std_m) ** 2
    noisy = (cnt_v >= 3.0) & (var_v > max_var)
    conf_v = np.where(noisy, conf_v * 0.1, conf_v)
    conf_v = np.where((cnt_v >= 3.0) & (var_v > hard_var), 0.0, conf_v)
    obs_conf[valid] = conf_v

    z_grid, conf_grid = _propagate_terrain(obs_z, obs_var, obs_conf, cfg)

    return GroundField(
        cfg=cfg,
        ref_plane=ref_plane,
        ground_mask=ground_mask,
        origin_x=origin_x,
        origin_y=origin_y,
        cell_size_m=cell,
        z_grid=z_grid,
        conf_grid=conf_grid,
        obs_z=obs_z,
        obs_var=obs_var,
        obs_conf=obs_conf,
        obs_count=obs_count,
    )
