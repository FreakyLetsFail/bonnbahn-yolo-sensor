"""Image-space direction from sparse horizontal block flow, fixed camera only."""

import math

import cv2
import numpy as np


def _stationary(a, b, old_box, new_box):
    """Require motionless reference features outside both train boxes."""
    mask = np.full(a.shape, 255, np.uint8)
    for x, y, r, s in (old_box, new_box):
        mask[max(0, y - 6) : s + 6, max(0, x - 6) : r + 6] = 0
    corners = cv2.goodFeaturesToTrack(a, 100, 0.02, 8, mask=mask)
    if corners is None or len(corners) < 8:
        return False
    dest, valid, err = cv2.calcOpticalFlowPyrLK(a, b, corners, None, maxLevel=2)
    if dest is None or valid is None or err is None:
        return False
    stable = (valid != 0) & (err < 18) & (np.linalg.norm(dest - corners, axis=2) < 1.6)
    return stable.sum() >= max(8, len(corners) * 0.60)


def _votes(a, b, old_box, new_box):
    # At two frames per second a car can travel hundreds of pixels.
    # Search the entire next box horizontally, rejecting ambiguous patterns.
    x, y, r, s = old_box
    left, top, right, bottom = new_box
    size = max(16, round(a.shape[1] / 22))
    margin = max(4, size // 3)
    if right - left < size:
        return
    for j in range(y, s - size + 1, size):
        start, stop = max(top, j - margin), min(bottom, j + size + margin)
        if stop - start < size:
            continue
        band = b[start:stop, left:right]
        for i in range(x, r - size + 1, size):
            tile = a[j : j + size, i : i + size]
            if cv2.meanStdDev(tile)[1][0, 0] < 9:
                continue
            corr = cv2.matchTemplate(band, tile, cv2.TM_CCOEFF_NORMED)
            _, best, _, (u, v) = cv2.minMaxLoc(corr)
            dx, dy = left + u - i, start + v - j
            if best < 0.76 or abs(dx) < 4 or abs(dy) > 0.3 * abs(dx) + 1:
                continue
            corr[:, max(0, u - 8) : u + 9] = -1
            if best - corr.max() > 0.045:
                yield dx, i, j, best


class Direction:
    """Pass one chronological stream and a single unambiguous train per instance."""

    def __init__(self, max_gap=1.0):
        self.previous = None
        self.max_gap = max_gap

    def update(self, frame_bgr, t_unix_seconds, box):
        """box is xyxy pixels. The score is a consistency heuristic, not a probability."""
        unknown = {"direction": "unknown", "score": 0.0}
        prev, self.previous = self.previous, None
        if (
            box is None
            or len(box) != 4
            or not np.isfinite(box).all()
            or not math.isfinite(t_unix_seconds)
        ):
            return unknown
        h, w = frame_bgr.shape[:2]
        bounds = tuple(np.clip(np.rint(box), 0, [w, h, w, h]).astype(int))
        if bounds[2] - bounds[0] < 24 or bounds[3] - bounds[1] < 24:
            return unknown
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        self.previous = gray, t_unix_seconds, bounds
        if (
            not prev
            or not 0 < t_unix_seconds - prev[1] <= self.max_gap
            or prev[0].shape != gray.shape
        ):
            return unknown
        if not _stationary(prev[0], gray, prev[2], bounds):
            return unknown
        votes = np.array(list(_votes(prev[0], gray, prev[2], bounds)))
        if len(votes) < 4:
            return unknown
        dx = np.median(votes[:, 0])
        cluster = votes[
            (votes[:, 0] * dx > 0) & (abs(votes[:, 0] - dx) <= max(3.0, abs(dx) * 0.06))
        ]
        if len(cluster) < max(4, 0.65 * len(votes)) or np.ptp(cluster[:, 1]) < w * 0.07:
            return unknown
        score = (
            len(cluster)
            / len(votes)
            * cluster[:, 3].mean()
            * min(1.0, len(cluster) / 8.0)
        )
        return {
            "direction": "right" if dx > 0 else "left",
            "score": round(float(score), 3),
            "dx": round(float(np.median(cluster[:, 0])), 1),
        }


def _clipped_edge(a, b, prev, box):
    """Observe a leading/trailing edge entering or leaving a fixed field of view."""
    h, w = a.shape
    x, y, r, s = prev
    left, t, u, v = box
    top, bottom = max(y, t), min(s, v)
    if bottom - top < 0.65 * max(s - y, v - t) or min(r - x, u - left) < 0.27 * w:
        return None
    if max(x, left) < 0.04 * w and abs(u - r) > 0.12 * w and max(r, u) > 0.89 * w:
        dx = u - r
        lo, hi = sorted((u, r))
    elif min(r, u) > 0.96 * w and abs(left - x) > 0.12 * w and min(x, left) < 0.11 * w:
        dx = left - x
        lo, hi = sorted((left, x))
    else:
        return None
    change = cv2.absdiff(a[top:bottom, lo:hi], b[top:bottom, lo:hi])
    if np.mean(change > 25) < 0.28 or not _stationary(a, b, prev, box):
        return None
    return ("right" if dx > 0 else "left", round(float(abs(dx) / w), 3), "edge")


class Tracker:
    """One stationary camera. Feed one unambiguous train box per frame, or None.

    Passage IDs are local tracklets. They start as tentative and only become
    confirmed on the second detection. IDs are not globally unique train IDs.
    """

    def __init__(self, max_gap=2.0):
        if not math.isfinite(max_gap) or not 0 < max_gap <= 5:
            raise ValueError("max_gap")
        self.max_gap = max_gap
        self.serial = 0
        self._clear()

    def _clear(self):
        self.prev = None
        self.flow = Direction(max_gap=min(1.0, self.max_gap))
        self.n = 0
        self.votes = {}
        self.edges = 0
        self.optical = False

    def update(self, frame_bgr, t_seconds, box_xyxy_pixel_or_None):
        im, t, box = frame_bgr, t_seconds, box_xyxy_pixel_or_None
        old = self.serial if self.n >= 2 else None
        empty = dict(
            direction="unknown",
            candidate_direction="unknown",
            score=0.0,
            source=None,
            passage_id=None,
            confirmed=False,
            ended_id=None,
        )
        try:
            t = float(t)
            coords = np.asarray(box, dtype=float)
            valid = (
                isinstance(im, np.ndarray)
                and im.ndim == 3
                and im.shape[2] == 3
                and im.dtype == np.uint8
                and math.isfinite(t)
                and coords.shape == (4,)
                and np.isfinite(coords).all()
            )
        except (ValueError, TypeError, OverflowError):
            valid = False
        if valid:
            h, w = im.shape[:2]
            b = tuple(np.rint(np.clip(coords, 0, [w, h, w, h])).astype(int))
            valid = b[2] - b[0] >= 24 and b[3] - b[1] >= 24
        if not valid:
            self._clear()
            return dict(empty, ended_id=old)
        if self.prev is not None:
            a, pt, prev = self.prev
            if t <= pt:
                self._clear()
                return dict(empty, ended_id=old)
            if (
                t - pt > self.max_gap
                or a.shape != (h, w)
                or min(b[3], prev[3]) - max(b[1], prev[1])
                < 0.4 * min(b[3] - b[1], prev[3] - prev[1])
            ):
                self._clear()
        if not self.n:
            self.serial += 1
            empty["ended_id"] = old
        gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        if self.prev is not None and np.array_equal(gray, self.prev[0]):
            return dict(empty, passage_id=self.serial, confirmed=False)
        optical = self.flow.update(im, t, b)
        evidence = []
        if optical["direction"] != "unknown":
            evidence.append((optical["direction"], optical["score"], "flow"))
        if self.prev is not None:
            edge = _clipped_edge(self.prev[0], gray, self.prev[2], b)
            if edge:
                evidence.append(edge)
        self.n += 1
        self.prev = gray, t, b
        for direction, score, method in evidence:
            self.edges += int(method == "edge")
            self.optical |= method == "flow"
            if score > self.votes.get(direction, (0, None))[0]:
                self.votes[direction] = (score, method)
        if len(self.votes) == 1:
            heading, (score, method) = next(iter(self.votes.items()))
            # A single truncated box can be a coupler between units.
            empty.update(candidate_direction=heading, source=method)
            if self.optical or self.edges >= 2:
                empty.update(direction=heading, score=score)
        return dict(empty, passage_id=self.serial, confirmed=self.n >= 2)
