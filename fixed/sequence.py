"""Bounded in-memory evidence for calibrated train and barrier observations."""

from collections import deque
import cv2
import numpy as np


def features(a, b):
    # Compare stationary background patches along the train, outside of the light signals.
    x = (
        a[14:114, 10:660]
        .reshape(4, 25, 26, 25)
        .transpose((2, 0, 1, 3))
        .reshape(26, 4, -1)
        .astype("f")
    )
    y = (
        b[14:114, 10:660]
        .reshape(4, 25, 26, 25)
        .transpose((2, 0, 1, 3))
        .reshape(26, 4, -1)
        .astype("f")
    )
    sx = x.std(2)
    sy = y.std(2)
    corr = ((x - x.mean(2, keepdims=True)) * (y - y.mean(2, keepdims=True))).mean(2) / (
        sx * sy + 1
    )
    loss = np.clip((0.85 - corr) / 0.65, 0, 1) * np.clip(sx / 10, 0, 1)
    ad = np.abs(x - y).mean(2)
    score = np.maximum(loss, np.clip((ad - 8) / 40, 0, 1))
    return np.rint(score.mean(1) * 100).astype(int).tolist()


def valid(obs, start, end):
    return (
        0 <= start < end < len(obs)
        and all(obs[i][4] for i in range(start, end + 1))
        and all(0 < obs[i][0] - obs[i - 1][0] <= 1.8 for i in range(start + 1, end + 1))
    )


def flank(obs, read, begin, h):
    votes = set()
    # Train approaches from the side that first loses its stationary background.
    # A departing train is supported by the reverse transition at the tail.
    for sign, edge in ((1, begin), (-1, h)):
        ref = edge - 4 * sign
        if not valid(obs, min(ref, edge + sign), max(ref, edge + sign)):
            continue
        bg = read(ref)
        if np.mean(features(bg, read(edge - 2 * sign))) > 24:
            continue
        for i in (edge - sign, edge):
            v = features(bg, read(i))
            a, b = np.mean(v[:5]), np.mean(v[-5:])
            if max(a, b) < 52 or min(a, b) > 19 or abs(a - b) < 40:
                continue
            u = features(bg, read(i + sign))
            if np.mean(u[9:20]) < 45 or np.mean(u[-5:] if a > b else u[:5]) < 32:
                continue
            votes.add("right" if (a - b) * sign > 0 else "left")
    return votes


def bridge(a, b, obs, read, lo, hi):
    if not all(
        e["countable"]
        and not e["ambiguous"]
        and e["train_type"] == "freight"
        and e["reason"] == "clear"
        for e in [a, b]
    ):
        return False
    if (
        a["visible_seconds"] < 8
        or b["visible_seconds"] > 3
        or not 0 < b["start"] - a["last_seen"] <= 5.2
    ):
        return False
    if len({e["direction_image"] for e in (a, b)} - {"unknown"}) > 1:
        return False
    if not valid(obs, lo, hi) or hi - lo < 2:
        return False
    # Compare against a background sampled well before the first sighting.
    before = next(i for i, f in enumerate(obs) if f[0] == a["start"]) - 4
    if before < 0 or not valid(obs, before, lo):
        return False
    bg = read(before)
    # A single clear view between freight cars is possible. Require evidence
    # of continued occupancy throughout the gap, otherwise preserve events.
    for i in range(lo + 1, hi):
        change = features(bg, read(i))
        if np.mean(change[10:22]) < 40 or np.mean(change) < 32:
            return False
    return True


def arm_sequence(obs, read):
    from fixed.barrier import _arm

    flags = {}
    # Offline smoothing only. Require visible motion before and after the gap.
    for i in range(2, len(obs) - 2):
        s = obs[i][1]
        if s == "open" and obs[i][2] in ("on", "blinking"):
            flags[str(i)] = "warning_while_upright"
        if s == "unknown" and obs[i - 1][1] == obs[i - 2][1] == "closing":
            j = i
            while j < len(obs) and obs[j][1] == "unknown":
                j += 1
            if (
                j + 1 >= len(obs)
                or obs[j][1] != "closing"
                or obs[j + 1][1] != "closing"
            ):
                continue
            if not valid(obs, i - 2, j + 1) or obs[j][0] - obs[i - 1][0] > 8.5:
                continue
            earlier = _arm(read(i - 1), False)
            later = _arm(read(j), True)
            if not earlier or earlier[0] > 4 or not later or not 2 < later[0] < 50:
                continue
            far = [_arm(read(k), False) for k in range(i, j)]
            if sum(bool(r and r[0] <= 2 and r[1] > 0.48) for r in far) < max(
                1, (j - i) * 0.6
            ):
                continue
            if any(r and r[0] > 4 for r in far):
                continue
            for k in range(i, j):
                obs[k][1] = "closing"
                flags[str(k)] = "staggered_descent"
        if (
            s == "unknown"
            and obs[i - 1][1] == obs[i + 1][1] == "opening"
            and valid(obs, i - 1, i + 1)
        ):
            a, c = [_arm(read(k), False) for k in (i - 1, i + 1)]
            if a and c and 5 < a[0] < c[0] < 82 and c[0] - a[0] < 40:
                obs[i][1] = "opening"
                flags[str(i)] = "continuous_ascent"
    return flags


class Sequence:
    """Live barrier states pass through immediately. Only video can look ahead."""

    def __init__(self, video=False):
        self.video = video
        self.images = deque(maxlen=192)
        self.rows = deque(maxlen=192)
        self.pending = deque()
        self.statuses = deque()

    def update(self, image, t, event, status):
        valid_image = status is None or status.get("valid", False)
        if self.rows and t <= self.rows[-1][0]:
            yield from self.flush()
            self.images.clear()
            self.rows.clear()
        self.images.append(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
        state = status or {}
        self.rows.append(
            [
                t,
                state.get("barrier", "unknown"),
                state.get("warning", "unknown"),
                state.get("road", "unknown"),
                valid_image,
            ]
        )
        if self.video and status is not None:
            self.statuses.append((t, status))
        if event and event["countable"] and not event["ambiguous"]:
            self._append(dict(event))
        if self.video and status is not None:
            if len(self.statuses) >= 96 or t - self.statuses[0][0] >= 16:
                yield from self._video_states(t - 12)
        else:
            yield t, None, status
        yield from self._ready(t, False)

    def _append(self, event):
        if self.pending:
            a = self.pending[-1]
            idx = {r[0]: i for i, r in enumerate(self.rows)}
            if (
                a["start"] in idx
                and a["last_seen"] in idx
                and event["start"] in idx
                and bridge(
                    a,
                    event,
                    self.rows,
                    self.images.__getitem__,
                    idx[a["last_seen"]],
                    idx[event["start"]],
                )
            ):
                a.update(
                    last_seen=event["last_seen"],
                    visible_seconds=round(event["last_seen"] - a["start"], 3),
                    observations=a["observations"] + event["observations"],
                )
                if a["direction_image"] == "unknown":
                    a["direction_image"] = event["direction_image"]
                return
        self.pending.append(event)

    def _ready(self, t, force):
        while self.pending:
            e = self.pending[0]
            idx = {r[0]: i for i, r in enumerate(self.rows)}
            lo = idx.get(e["start"])
            hi = idx.get(e["last_seen"])
            long_freight = e["train_type"] == "freight" and e["visible_seconds"] >= 8
            if not force and hi is not None:
                if long_freight and t - e["last_seen"] < 12:
                    break
                if len(self.rows) - 1 - hi < 4 and t - e["last_seen"] < 7.2:
                    break
            self.pending.popleft()
            if lo is not None and hi is not None:
                votes = flank(self.rows, self.images.__getitem__, lo, hi)
                if e["direction_image"] != "unknown":
                    votes.add(e["direction_image"])
                e["direction_image"] = (
                    next(iter(votes)) if len(votes) == 1 else "unknown"
                )
            yield t, e, None

    def _video_states(self, limit):
        if not self.statuses:
            return
        rows = [list(r) for r in self.rows]
        arm_sequence(rows, self.images.__getitem__)
        states = {r[0]: r[1] for r in rows}
        while self.statuses and (
            len(self.statuses) >= 96 or self.statuses[0][0] <= limit
        ):
            t, status = self.statuses.popleft()
            yield t, None, dict(status, barrier=states[t])

    def flush(self):
        if not self.rows:
            return
        yield from self._video_states(float("inf"))
        yield from self._ready(self.rows[-1][0], True)
