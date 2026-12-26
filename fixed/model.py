"""Camera-specific visual position classifier. No sensor or calendar inputs."""

import cv2
import numpy as np
import math

SHA = "9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef"
CLASSES = ("closed", "diagonal", "open")


class Encoder:
    def __init__(self, layers):
        self.layers = layers[:9]

    def __call__(self, frames):
        import torch

        batch = []
        for im in frames:
            if im.shape == (358, 680, 3):
                im = im[:308, :560].copy()
                # Hide both signal lamps. Keep the two moving arms.
                im[111:183, 143:240] = 85
                im[111:183, :33] = 85
            gray = cv2.resize(
                cv2.cvtColor(im, cv2.COLOR_BGR2GRAY),
                (320, 192),
                interpolation=cv2.INTER_AREA,
            )
            batch.append(gray)
        with torch.inference_mode():
            x = (
                torch.from_numpy(np.stack(batch))[:, None].repeat(1, 3, 1, 1).float()
                / 255
            )
            features = []
            for j, m in enumerate(self.layers):
                x = m(x)
                if j in (4, 6, 8):
                    v = torch.nn.functional.adaptive_avg_pool2d(x, (4, 5)).flatten(1)
                    features.append(torch.nn.functional.normalize(v, dim=1))
            return torch.cat(features, dim=1).numpy()


def scores(head, x):
    if str(head["sha"]) != SHA:
        raise ValueError("weights")
    logits = (x - head["center"]) @ head["weights"] + head["bias"]
    prob = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return prob / prob.sum(axis=-1, keepdims=True)


class Tracker:
    """One calibrated stream. Sloped is never a direction without motion evidence."""

    def __init__(self):
        from fixed.barrier import Barrier

        self.physical = Barrier()
        self.last = None
        self.falling = None
        self.staggered = False
        self.far_down = False
        self.raised = False
        self.angles = {}

    def update(self, frame, t, p, day=True, age=0):
        from fixed.barrier import _arm, upper_far

        if (
            not isinstance(frame, np.ndarray)
            or frame.shape != (358, 680, 3)
            or frame.dtype != np.uint8
            or not math.isfinite(t)
            or age is None
            or not 0 <= age < 1.5
            or not np.isfinite(p).all()
            or self.last is not None
            and t <= self.last
        ):
            self.__init__()
            return "unknown"
        if self.last is not None and t - self.last > 3.6:
            self.__init__()
        elif self.last is not None and day and t - self.last > 2.5:
            # Drop motion across a gap. A stationary raised arm still needs
            # independent fresh evidence in both images, as in version 0.2.0.
            self.falling = None
            self.angles = {}
        self.staggered = False
        self.far_down = False
        self.last = t
        visual = self.physical.update(frame, t)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if not day or gray.mean() < 55:
            self.falling = None
            self.angles = {}
            self.raised = False
            return "closed" if visual["state"] == "closed" else "unknown"
        near, far = _arm(gray, True), _arm(gray, False)
        if not near and (far is None or far[0] >= 70):
            far = upper_far(gray) or far
        if near and far and far[0] >= 82:
            self.raised = False
            self.falling = None
            self.angles = {}
            return "unknown"
        self.far_down = bool(far and far[0] <= 1.5 and far[1] >= 0.55)
        before = self.raised
        self.raised = bool(p[2] >= 0.68 and not near and (not far or far[0] >= 81.5))
        previous_near = self.angles.get("near")
        moves = set()
        for k, r, limit in [("near", near, 50), ("far", far, 82)]:
            if not r:
                continue
            old = self.angles.get(k)
            self.angles[k] = (t, r[0])
            if not old or not 1.5 < r[0] < limit:
                continue
            dt = t - old[0]
            delta = r[0] - old[1]
            if dt <= 3.5 and max(2, 1.5 * dt) <= abs(delta) <= 40 * dt + 1:
                moves.add("opening" if delta > 0 else "closing")
                if k == "far" and delta < 0 and r[0] <= 20 and p[1] > 0.5:
                    self.falling = t
        # The far boom drops first. The second boom starts several seconds
        # later. Track the closing cycle only with fresh evidence each frame.
        if (
            not far
            or far[0] > 20
            or (far[0] <= 1.5 and not self.far_down)
            or "opening" in moves
            or p[1] < 0.5
            or (near and near[0] <= 1.5)
            or (self.falling is not None and t - self.falling > 8.5)
        ):
            self.falling = None
        if len(moves) > 1:
            return "unknown"
        if moves and (p[1] > 0.22 or visual["state"] in moves):
            return moves.pop()
        if self.falling is not None and self.far_down:
            self.staggered = True
            return "closing"
        if (near and near[0] > 1.5) or (far and 1.5 < far[0] < 81.5):
            return "unknown"
        # At 1.5 degrees the tip can still be visibly descending. Do not
        # report the lower stop one frame early in that case.
        if (
            near
            and 1 < near[0] <= 1.5
            and self.far_down
            and previous_near
            and t - previous_near[0] <= 2.5
            and 2 <= previous_near[1] - near[0] <= 40 * (t - previous_near[0]) + 1
        ):
            return "closing"
        if near and near[0] <= 1.5 and p[0] > 0.4:
            return "closed"
        if (
            self.raised
            and before
            and ((far and far[0] >= 82) or (not far and p[2] >= 0.86))
        ):
            return "open"
        return "unknown"
