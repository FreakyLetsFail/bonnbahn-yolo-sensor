from functools import lru_cache
import cv2
import numpy as np


@lru_cache(maxsize=2)
def maps(near):
    x, y = (-68.0, 278) if near else (40.0, 206)
    a = np.deg2rad(np.arange(0.0, 51 if near else 88, 0.5, dtype=np.float32))[:, None]
    r = np.arange(138 if near else 68, 610 if near else 510, 2, dtype=np.float32)[
        None, :
    ]
    u, v = np.cos(a), np.sin(a)
    xx, yy = x + r * u, y - r * v
    mask = (
        (xx > 23)
        & (xx < 545)
        & (yy > 13)
        & ~((xx > 136) & (xx < 254) & (yy > 92) & (yy < 220))
    )
    return (
        mask,
        [cv2.convertMaps(xx + j * v, yy + j * u, cv2.CV_16SC2) for j in [-10, 0, 10]],
        np.exp(2j * np.pi * r / 31),
    )


def probes(gray, near):
    mask, coords, wave = maps(near)
    a, b, c = [cv2.remap(gray, *m, cv2.INTER_LINEAR).astype("f") for m in coords]
    n = mask.sum(1).clip(38)
    peak = np.minimum(a, c) - b
    dark = (np.clip(peak - 8, 0, 58) * mask).sum(1) / n
    contrast = np.clip((a + c) / 2 - b, -70, 70)
    texture = np.abs((contrast * mask * wave).sum(1)) / n
    return dark, texture


# Fixed 680 x 358 frame. This branch takes no lamp states or sensor data.


def upright_features(g):
    # Vertical rail-side pivot, well above the two light clusters.
    a = g[6:100, 26:112].astype("f")
    z = cv2.resize(a, (17, 19), interpolation=cv2.INTER_AREA)
    dx = np.diff(z, axis=1)

    def norm(x):
        return x.ravel() / max(np.linalg.norm(x), 1.0)

    return np.concatenate(
        [norm(z - z.mean(axis=1, keepdims=True)), norm(dx), norm(dx.mean(axis=0))]
    )


def light_features(im):
    x = cv2.resize(im, (16, 16), interpolation=cv2.INTER_LINEAR).astype("f") / 255.0
    b, g, r = x.transpose(2, 0, 1)
    parts = []
    for f in [r, g, b, r - g, r - b, np.minimum(np.minimum(b, g), r)]:
        parts.extend([f.mean(), np.quantile(f, 0.95), f[4:12, 4:12].mean(), f.std()])
    parts.extend(
        [(r - g > 0.12).mean(), (r > 0.8).mean(), (b > 0.8).mean(), (g > 0.8).mean()]
    )
    return np.array(parts)


def light_regions(im):
    return [im[134:175, 170:211], im[137:178, 0:26]]


def signal(im, warning, road, model):
    # Only for the dark mode of the calibrated view. Never derive mechanics from lights.
    pair = np.stack([light_features(x) for x in light_regions(im)])
    values = (pair - model["light_center"]) @ model["light_coeff"]

    def spot(x, y):
        return im[y - 6 : y + 7, max(0, x - 6) : x + 7].mean((0, 1))

    main, other = spot(190, 154), spot(5, 157)
    r, _amber, g = spot(226, 146), spot(226, 171), spot(226, 196)
    # A saturated green street light has a cyan halo, even when its centre clips.
    area = im[179:214, 209:244].astype("f")
    green = (area[:, :, 1] - area[:, :, 2] > 45).mean()
    if road == "unknown" and green > 0.22 and g[1] > 200 and r[2] < 160:
        road = "green"
    if warning == "unknown":
        if max(values) < -0.23 and other.max() < 48 and main.max() < 154:
            warning = "off"
        elif min(values) > 0.5 and main.min() > 200 and other.min() > 200:
            # Exclude achromatic headlights/glare. Require red halos at both heads.
            if all(
                np.mean((x[:, :, 2].astype(float) - x[:, :, 1]) > 35) > 0.09
                for x in light_regions(im)
            ):
                warning = "on"
    return warning, road


class NightGate:
    def __init__(self, head):
        self.model = head
        self.reset()

    def reset(self):
        self.last = None
        self.prev_open = False
        self.raised = None
        self.lowered = None
        self.far = None
        self.near = None
        self.previous = None
        self.lifting = None

    def update(self, gray, t, baseline):
        if self.last is not None and not 0 < t - self.last <= 3.6:
            self.reset()
        self.last = t
        g = cv2.blur(gray, (3, 3))
        f, _ = probes(g, False)
        _, n = probes(g, True)
        diff = cv2.absdiff(g, self.previous) if self.previous is not None else None
        self.previous = g
        a, b = f.argmax() / 2, n.argmax() / 2
        up = float(
            (upright_features(g) - self.model["up_center"]) @ self.model["up_coeff"]
        )
        far_down = f[:3].max() > 12
        near_down = n[:3].max() > 10 and b <= 1
        oldnear, oldfar = self.near, self.far
        close = baseline == "closed" or (near_down and far_down)
        # Examine movement only when a previous stable position is known.
        if self.lowered is not None and t - self.lowered > 12:
            self.lowered = None
        if self.raised is not None and t - self.raised > 36:
            self.raised = None
        if self.lifting is not None and t - self.lifting > 2.3:
            self.lifting = None
        rear_change = front_change = False
        if diff is not None and (self.raised is not None or self.lifting is not None):
            df, _ = probes(255 - diff, False)
            dn, _ = probes(255 - diff, True)
            rear_change = 2 <= df.argmax() / 2 <= 40 and df.max() > 10
            front_change = 2 <= dn.argmax() / 2 <= 49 and dn.max() > 10
        if self.raised is not None and up < 0.2:
            self.prev_open = False
            if far_down and front_change:
                return "closing"
            if not far_down and rear_change and f.max() > 9:
                return "closing"
        if close:
            self.lifting = None
            self.lowered = t
            self.raised = None
            self.prev_open = False
            self.near = (t, 0.0)
            self.far = (t, 0.0)
            return "closed"
        near_visible = n.max() > 10.5 and 1 < b <= 50
        far_visible = f.max() > 13 and 1 < a < 74
        if far_down:
            self.far = (t, 0.0)
        if far_visible:
            self.far = (t, a)
        if near_visible:
            self.near = (t, b)
        visible_up = up > 0.62 and not (
            far_visible or near_visible or near_down or far_down
        )
        if visible_up and self.prev_open:
            self.lifting = None
            self.raised = t
            self.lowered = None
            self.far = (t, 84.0)
            return "open"
        self.prev_open = bool(visible_up)

        def trend(prev, angle):
            if prev is None or t - prev[0] > 3.6:
                return 0
            d = angle - prev[1]
            return np.sign(d) if 1.5 <= abs(d) <= max(9, 43 * (t - prev[0])) else 0

        changes = set()
        if near_visible:
            changes.add(trend(oldnear, b))
        if far_visible:
            changes.add(trend(oldfar, a))
        changes.discard(0)
        if len(changes) > 1:
            return "unknown"
        if (
            self.lowered is not None
            and self.lifting is not None
            and front_change
            and not far_down
            and not near_down
        ):
            self.lifting = t
            return "opening"
        if (
            self.lowered is not None
            and not far_down
            and (
                1 in changes
                or (
                    near_visible
                    and b <= 18
                    and not near_down
                    and t - self.lowered < 2.8
                )
            )
        ):
            self.lifting = t
            return "opening"
        if self.raised is not None and (
            -1 in changes
            or (far_visible and a < 38 and up < 0 and t - self.raised <= 10)
        ):
            return "closing"
        return "unknown"
