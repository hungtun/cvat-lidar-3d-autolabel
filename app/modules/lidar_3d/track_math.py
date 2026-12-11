"""Track maths on plain numpy arrays, shared by the auto label tracker (``nuscenes_tracker``,
``track_anchor_refiner``) and the CVAT tools (``tools/track.py``, ``tools/ground_tools.py``).

Headings are compared as axes (mod pi) where the front of an object is not known; ``rts_smooth`` has one
measurement noise for every frame, ``rts_weighted`` one per frame (a snapped frame is trusted more than a
frame that was only interpolated).
"""

from __future__ import annotations

import math
from typing import Optional, Sequence, Tuple

import numpy as np

from app.modules.lidar_3d.nuscenes_profile import wrap_angle


def axis_yaw(yaws: Sequence[float], weights: Sequence[float]) -> float:
    """Weighted mean heading axis (mod pi) of `yaws`."""
    w = np.asarray(weights, dtype=np.float64)
    y = np.asarray(yaws, dtype=np.float64)
    c2 = float(np.sum(w * np.cos(2.0 * y)))
    s2 = float(np.sum(w * np.sin(2.0 * y)))
    if abs(c2) + abs(s2) <= 1e-9:
        return float(y[-1]) if len(y) else 0.0
    return 0.5 * math.atan2(s2, c2)


def axis_offsets(dxy: np.ndarray, axis: float) -> Tuple[float, float]:
    """|along|, |across| components of `dxy` relative to the axis yaw."""
    c, s = math.cos(axis), math.sin(axis)
    return abs(c * float(dxy[0]) + s * float(dxy[1])), abs(-s * float(dxy[0]) + c * float(dxy[1]))


def axis_angle_diff(a: float, b: float) -> float:
    """Angle between two axes (mod pi), in [0, pi/2]."""
    d = abs(wrap_angle(float(a) - float(b))) % math.pi
    return min(d, math.pi - d)


def interp_angle(a0: float, a1: float, alpha: float) -> float:
    diff = wrap_angle(float(a1) - float(a0))
    return wrap_angle(float(a0) + float(alpha) * diff)


def cubic_hermite_xy_yaw(
    p0: Sequence[float],
    v0: Optional[Sequence[float]],
    yaw0: float,
    p1: Sequence[float],
    v1: Optional[Sequence[float]],
    yaw1: float,
    dt_gap: float,
    alphas: Sequence[float],
    *,
    min_curve_speed_mps: float = 0.8,
    max_tangent_ratio: float = 1.6,
    heading_tangent_blend: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray]:
    """C1 curved trajectory interpolation across an occlusion gap using endpoint world velocities.

    Uses cubic Hermite basis on ``u in (0, 1)``:
      ``p(u) = (2u^3 - 3u^2 + 1) p0 + (u^3 - 2u^2 + u) m0 + (-2u^3 + 3u^2) p1 + (u^3 - u^2) m1``
    where ``m0 = v0 * dt_gap``, ``m1 = v1 * dt_gap`` (clamped to ``<= max_tangent_ratio * ||p1 - p0||``
    so noisy endpoint velocities never create loops or overshoot). Falls back cleanly to linear
    interpolation when velocities are missing or the object is moving slower than ``min_curve_speed_mps``.

    Returns ``(xy_array (K, 2), yaw_array (K,))``.
    """
    a_arr = np.asarray(alphas, dtype=np.float64)
    k_len = len(a_arr)
    p0_v = np.asarray(p0[:2], dtype=np.float64)
    p1_v = np.asarray(p1[:2], dtype=np.float64)
    chord = p1_v - p0_v
    chord_len = float(np.linalg.norm(chord))
    dt = max(1e-3, float(dt_gap))

    # Default linear fallback
    lin_xy = (1.0 - a_arr[:, None]) * p0_v[None, :] + a_arr[:, None] * p1_v[None, :]
    lin_yaw = np.array([interp_angle(yaw0, yaw1, float(u)) for u in a_arr], dtype=np.float64)

    if k_len == 0 or chord_len < 0.25 or (v0 is None and v1 is None):
        return lin_xy, lin_yaw

    avg_speed = chord_len / dt
    if avg_speed < float(min_curve_speed_mps):
        return lin_xy, lin_yaw

    chord_dir = chord / chord_len
    m0 = np.asarray(v0[:2], dtype=np.float64) * dt if v0 is not None else chord.copy()
    m1 = np.asarray(v1[:2], dtype=np.float64) * dt if v1 is not None else chord.copy()

    # Safety: if an endpoint velocity points opposite the chord (> 90 deg) or is wildly large, clamp/blend
    max_m = float(max_tangent_ratio) * chord_len
    for idx_m, m in enumerate((m0, m1)):
        mn = float(np.linalg.norm(m))
        if mn < 1e-4 or float(np.dot(m / max(mn, 1e-9), chord_dir)) < 0.15:
            m_clean = chord.copy()
        elif mn > max_m:
            m_clean = m * (max_m / mn)
        else:
            m_clean = m
        if idx_m == 0:
            m0 = m_clean
        else:
            m1 = m_clean

    u = a_arr
    u2 = u * u
    u3 = u2 * u
    h00 = 2.0 * u3 - 3.0 * u2 + 1.0
    h10 = u3 - 2.0 * u2 + u
    h01 = -2.0 * u3 + 3.0 * u2
    h11 = u3 - u2
    xy = (
        h00[:, None] * p0_v[None, :]
        + h10[:, None] * m0[None, :]
        + h01[:, None] * p1_v[None, :]
        + h11[:, None] * m1[None, :]
    )

    # Analytical curve tangent dp/du for smooth turn-following heading
    dh00 = 6.0 * u2 - 6.0 * u
    dh10 = 3.0 * u2 - 4.0 * u + 1.0
    dh01 = -6.0 * u2 + 6.0 * u
    dh11 = 3.0 * u2 - 2.0 * u
    tang = (
        dh00[:, None] * p0_v[None, :]
        + dh10[:, None] * m0[None, :]
        + dh01[:, None] * p1_v[None, :]
        + dh11[:, None] * m1[None, :]
    )
    blend = float(np.clip(heading_tangent_blend, 0.0, 1.0))
    yaws = lin_yaw.copy()
    if blend > 0.0:
        for i in range(k_len):
            tn = float(np.linalg.norm(tang[i]))
            if tn >= 0.2:
                ty = math.atan2(float(tang[i, 1]), float(tang[i, 0]))
                # Only blend if tangent is in the same hemisphere as SLERP yaw (never introduce 180 flip!)
                if math.cos(ty - float(lin_yaw[i])) > 0.5:
                    yaws[i] = interp_angle(float(lin_yaw[i]), ty, blend)
    return xy, yaws


def weighted_quantile(values: Sequence[float], weights: Sequence[float], q: float = 0.5) -> float:
    """Return weighted quantile `q` (in [0, 1]) of `values`."""
    arr_v = np.asarray(values, dtype=np.float64)
    arr_w = np.asarray(weights, dtype=np.float64)
    if len(arr_v) == 0:
        return 0.0
    q_clamped = float(np.clip(q, 0.0, 1.0))
    if len(arr_v) == 1 or float(np.sum(arr_w)) <= 1e-9:
        return float(np.quantile(arr_v, q_clamped))
    order = np.argsort(arr_v)
    v_s = arr_v[order]
    w_s = np.maximum(1e-6, arr_w[order])
    cum = np.cumsum(w_s)
    idx = int(np.searchsorted(cum, q_clamped * float(cum[-1])))
    idx = min(max(0, idx), len(v_s) - 1)
    return float(v_s[idx])


def weighted_median(values: Sequence[float], weights: Sequence[float]) -> float:
    return weighted_quantile(values, weights, q=0.5)


def rts_smooth(
    obs_xy: np.ndarray,
    dt_list: Sequence[float],
    meas_std: float = 0.35,
    accel_std: float = 1.8,
) -> Tuple[np.ndarray, np.ndarray]:
    """2D constant-velocity Kalman Filter + Rauch-Tung-Striebel backward smoother."""
    n = len(obs_xy)
    if n == 0:
        return np.empty((0, 2), dtype=np.float64), np.empty((0, 2), dtype=np.float64)
    if n == 1:
        return obs_xy.astype(np.float64).copy(), np.zeros((1, 2), dtype=np.float64)

    H = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
    R = np.diag([meas_std ** 2, meas_std ** 2])
    I4 = np.eye(4, dtype=np.float64)

    dt1 = float(np.clip(dt_list[1], 0.1, 2.5))
    vx0 = float(obs_xy[1, 0] - obs_xy[0, 0]) / dt1
    vy0 = float(obs_xy[1, 1] - obs_xy[0, 1]) / dt1
    x = np.array([float(obs_xy[0, 0]), float(obs_xy[0, 1]), vx0, vy0], dtype=np.float64)
    P = np.diag([0.5, 0.5, 2.5, 2.5]).astype(np.float64)

    x_filt = np.zeros((n, 4), dtype=np.float64)
    P_filt = np.zeros((n, 4, 4), dtype=np.float64)
    x_pred = np.zeros((n, 4), dtype=np.float64)
    P_pred = np.zeros((n, 4, 4), dtype=np.float64)
    F_list = np.zeros((n, 4, 4), dtype=np.float64)

    x_filt[0] = x
    P_filt[0] = P

    sigma2 = accel_std ** 2
    for k in range(1, n):
        dt = float(np.clip(dt_list[k], 0.1, 2.5))
        F = np.array(
            [
                [1.0, 0.0, dt, 0.0],
                [0.0, 1.0, 0.0, dt],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        G = np.array(
            [
                [0.5 * dt * dt, 0.0],
                [0.0, 0.5 * dt * dt],
                [dt, 0.0],
                [0.0, dt],
            ],
            dtype=np.float64,
        )
        Q = G @ (sigma2 * np.eye(2, dtype=np.float64)) @ G.T

        xp = F @ x
        Pp = F @ P @ F.T + Q
        x_pred[k] = xp
        P_pred[k] = Pp
        F_list[k] = F

        z = obs_xy[k].astype(np.float64)
        y_res = z - (H @ xp)
        S = H @ Pp @ H.T + R
        K = Pp @ H.T @ np.linalg.inv(S)
        x = xp + K @ y_res
        I_KH = I4 - K @ H
        P = I_KH @ Pp @ I_KH.T + K @ R @ K.T

        x_filt[k] = x
        P_filt[k] = P

    x_sm = x_filt.copy()
    P_sm = P_filt.copy()
    for k in range(n - 2, -1, -1):
        F_next = F_list[k + 1]
        C = P_filt[k] @ F_next.T @ np.linalg.inv(P_pred[k + 1])
        x_sm[k] = x_filt[k] + C @ (x_sm[k + 1] - x_pred[k + 1])
        P_sm[k] = P_filt[k] + C @ (P_sm[k + 1] - P_pred[k + 1]) @ C.T

    return x_sm[:, :2], x_sm[:, 2:4]


def rts_weighted(
    times: np.ndarray, xy: np.ndarray, std: np.ndarray, accel_std: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Constant-velocity Kalman filter and RTS smoother over 2D positions, each with its own noise ``std``.
    Returns smoothed positions and velocities."""
    n = len(times)
    if n == 1:
        return xy.astype(np.float64).copy(), np.zeros((1, 2))
    H = np.hstack([np.eye(2), np.zeros((2, 2))])
    x = np.array([xy[0, 0], xy[0, 1], 0.0, 0.0])
    P = np.diag([std[0] ** 2, std[0] ** 2, 25.0, 25.0])
    xf, Pf, xp, Pp, Fs = [x], [P], [x], [P], [np.eye(4)]
    for k in range(1, n):
        dt = max(float(times[k] - times[k - 1]), 1e-3)
        F = np.eye(4)
        F[0, 2] = F[1, 3] = dt
        G = np.array([[0.5 * dt * dt, 0], [0, 0.5 * dt * dt], [dt, 0], [0, dt]])
        Q = (accel_std ** 2) * G @ G.T
        x_pred = F @ x
        P_pred = F @ P @ F.T + Q
        R = np.eye(2) * std[k] ** 2
        S = H @ P_pred @ H.T + R
        K = P_pred @ H.T @ np.linalg.inv(S)
        x = x_pred + K @ (xy[k] - H @ x_pred)
        P = (np.eye(4) - K @ H) @ P_pred
        xf.append(x)
        Pf.append(P)
        xp.append(x_pred)
        Pp.append(P_pred)
        Fs.append(F)
    xs = [None] * n
    xs[-1] = xf[-1]
    Ps = Pf[-1]
    for k in range(n - 2, -1, -1):
        C = Pf[k] @ Fs[k + 1].T @ np.linalg.inv(Pp[k + 1])
        xs[k] = xf[k] + C @ (xs[k + 1] - xp[k + 1])
        Ps = Pf[k] + C @ (Ps - Pp[k + 1]) @ C.T
    out = np.array(xs)
    return out[:, :2], out[:, 2:]
