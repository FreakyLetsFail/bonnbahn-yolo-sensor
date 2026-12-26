"""Experimental barrier proposals for a calibrated frame.

Each arm has a different pivot, stripe spacing and range of visibility.
Angles are apparent image angles above horizontal, never physical telemetry.
The heuristic score measures visual support, not a calibrated probability.
"""

from functools import lru_cache
import math

import cv2
import numpy as np


@lru_cache(maxsize=2)
def _rays(near):
    # Near pivot is outside the crop. Above 50° too little of that arm remains.
    # Above 84.5° the far search would include a fixed vertical pole.
    x, y = (-68, 278) if near else (40, 206)
    degrees = np.arange(0, 51 if near else 85, 0.5, dtype=np.float32)[:, None]
    radius = np.arange(142 if near else 63, 575 if near else 508, 3, dtype=np.float32)[
        None, :
    ]
    c, s = np.cos(np.deg2rad(degrees)), np.sin(np.deg2rad(degrees))
    xx, yy = x + radius * c, y - radius * s
    valid = (xx > 8) & (yy > 10)
    maps = [
        cv2.convertMaps(xx + s * offset, yy + c * offset, cv2.CV_16SC2)
        for offset in (-9, -2, 0, 1, 9)
    ]
    return valid, maps


def _arm(gray, near):
    valid, maps = _rays(near)
    above, top, mid, stripe, below = [
        cv2.remap(gray, *m, cv2.INTER_LINEAR).astype(np.int16) for m in maps
    ]
    # A bright ridge alone also matches road paint. Look for an alternating
    # pattern at the spacing of the near stripes or the far pairs of dots.
    white = np.maximum(top, mid)
    ridge = (white > 145) & (white - np.maximum(above, below) > 35) & valid
    step = 5 if near else 2
    texture = (
        (np.abs(stripe[:, step:] - stripe[:, :-step]) > 70)
        & valid[:, step:]
        & valid[:, :-step]
    )
    support = np.maximum(valid.sum(axis=1), 32)
    score = (0.6 * ridge.sum(axis=1) + 0.4 * texture.sum(axis=1)) / support
    i = int(score.argmax())
    if score[i] < (0.46 if near else 0.42) or texture[i].sum() / support[i] < (
        0.4 if near else 0.25
    ):
        return None
    return i * 0.5, float(score[i])


def _night_closed(gray):
    """Look for two independent physical features in the same aligned crop.

    At night the far boom is silhouetted against the road. The near one
    still has bright rectangular reflectors, spaced about 31 pixels apart.
    No light or colour from a traffic signal enters either measurement.
    """
    smooth = cv2.blur(gray, (7, 5)).astype(np.int16)
    x = np.arange(250, 510, 31)
    y = 276 - (x > 340)
    best = 0.0
    for dy in range(-3, 4):
        # A long dark band with brighter pavement on BOTH sides.
        center = 204 + dy
        road = smooth[center - 7 : center + 8, 275:525]
        silhouette = (road[7] < 85) & (np.minimum(road[0], road[-1]) - road[7] > 22)
        coverage = float(silhouette.mean())
        if coverage < 0.78:
            continue
        # The same vertical shift must also fit the foreground arm. Require
        # the stripe pattern across most of its length even in headlights.
        rows = y + dy
        contrast = smooth[rows, x] - (smooth[rows, x - 15] + smooth[rows, x + 15]) / 2
        stripes = float((contrast > 24).mean())
        if stripes >= 7 / 9:
            best = max(best, 0.65 * min(stripes, coverage))
    return best


class Barrier:
    """One instance per ordered camera stream. Never carry a state across gaps."""

    def __init__(self):
        self._previous = None

    def update(self, frame_bgr, t_unix_seconds):
        unknown = {"state": "unknown", "score": 0.0}
        prev, self._previous = self._previous, None
        if (
            frame_bgr is None
            or frame_bgr.shape != (358, 680, 3)
            or frame_bgr.dtype != np.uint8
            or not math.isfinite(t_unix_seconds)
        ):
            return unknown
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        near, far = _arm(gray, True), _arm(gray, False)
        # A clearly raised far arm and a visible near arm can disagree.
        if near and far and far[0] >= 82:
            return unknown
        self._previous = (t_unix_seconds, near, far)
        if prev is not None:
            dt = t_unix_seconds - prev[0]
            if dt <= 0:
                self._previous = None
                return unknown
            if dt <= 1.5:
                moves = []
                for before, now, limit in ((prev[1], near, 50), (prev[2], far, 82)):
                    if before and now and 1.5 < now[0] < limit:
                        delta = now[0] - before[0]
                        if max(2, 1.5 * dt) <= abs(delta) <= 40 * dt + 1:
                            moves.append(
                                (
                                    "opening" if delta > 0 else "closing",
                                    min(before[1], now[1]),
                                    now[0],
                                )
                            )
                if moves:
                    if len({m[0] for m in moves}) > 1:
                        return unknown
                    state, score, angle = max(moves, key=lambda m: m[1])
                    return {"state": state, "score": round(score, 3), "angle": angle}
        # Only the far arm is visible when raised. A train may hide the far
        # arm when lowered. A stationary diagonal arm is always ambiguous.
        if near and near[0] <= 1.5 and (not far or far[0] <= 1.5):
            return {"state": "closed", "score": round(near[1], 3), "angle": near[0]}
        if far and far[0] >= 82 and not near:
            return {"state": "open", "score": round(far[1], 3), "angle": far[0]}
        if near is None and far is None:
            score = _night_closed(gray)
            if score:
                return {"state": "closed", "score": round(score, 3)}
        if (near and near[0] > 1.5) or (far and 1.5 < far[0] < 82):
            return dict(unknown, diagonal=True)
        return unknown


@lru_cache(maxsize=1)
def _upper_maps():
    # The upper arm and pole are only a few pixels apart. Sample across the
    # arm at each image row, instead of following the bright edge of the pole.
    y = np.arange(10, 149, dtype=np.float32)[None, :]
    slopes = np.arange(6, 41, dtype=np.float32)[:, None] / 100
    x = 40 + slopes * (206 - y)
    maps = [
        cv2.convertMaps(x + dx, np.broadcast_to(y, x.shape), cv2.CV_16SC2)
        for dx in (-9, -3, 0, 3, 9)
    ]
    return maps, np.rad2deg(np.arctan2(1, slopes[:, 0]))


def upper_far(gray):
    """Daylight evidence for the dotted far boom near its upright stop."""
    maps, angles = _upper_maps()
    left, a, center, b, right = [
        cv2.remap(gray, *m, cv2.INTER_LINEAR).astype(np.int16) for m in maps
    ]
    white = np.maximum(a, b)
    ridge = ((white > 145) & (white - np.maximum(left, right) > 35)).mean(1)
    texture = (np.abs(center[:, 6:] - center[:, :-6]) > 70).mean(1)
    dots = (white - center > 75).mean(1)
    support = 0.45 * ridge + 0.35 * texture + 0.2 * dots
    i = int(support.argmax())
    if ridge[i] < 0.52 or texture[i] < 0.45 or dots[i] < 0.22:
        return None
    return float(angles[i]), float(support[i])
