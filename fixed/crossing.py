"""Fixed 680x358 camera only. Optical states, never permission to cross."""

from collections import deque
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
import math
import os
import cv2
import numpy as np
from fixed.night_gate import NightGate, signal
from fixed.model import Tracker, scores

BASE = Path(__file__).parent
ZONE = ZoneInfo(os.environ["SENSOR_TIMEZONE"]) if os.getenv("SENSOR_TIMEZONE") else None


def lamps(im):
    """The two railroad lamps straddle the approach. Reject one-sided glare."""

    def lens(x, y):
        return im[y - 6 : y + 7, max(0, x - 6) : x + 7].mean((0, 1))

    main, other = lens(190, 154), lens(5, 157)
    r, a, g = lens(226, 146), lens(226, 171), lens(226, 196)

    # White clipping at night requires visible colored halos as well.
    def halo(x, y):
        area = im[y - 24 : y + 24, max(x - 25, 0) : x + 25].astype(float)
        return np.mean((area[:, :, 2] - area[:, :, 1] > 28) & (area[:, :, 2] > 95))

    def red(v, x, y):
        return v[2] > 100 and (v[2] - v[1] > 15 or (min(v) > 212 and halo(x, y) > 0.06))

    on = red(main, 190, 154) and red(other, 5, 157)
    lower = lens(190, 175)
    amber = lower[1] > 125 and lower[2] > 135 and lower[0] + 22 < lower[1]
    warning = (
        "on"
        if on or (amber and main.max() < 80)
        else "off"
        if max(main.max(), other.max(), lower.max()) < 68
        else "unknown"
    )
    # Light spill from the red street signal does not reach the left repeater.
    if (
        other.max() < 32
        and main[1] < 40
        and lower[1] < 36
        and r.min() > 220
        and main[2] < 150
    ):
        warning = "off"
    road_red = red(r, 226, 146)
    road_green = g[1] > 105 and g[1] - g[2] > 23
    road_amber = a[1] > 125 and a[2] > 125 and a[1] - a[0] > 18
    colors = [
        k
        for k, v in zip(("red", "green", "amber"), (road_red, road_green, road_amber))
        if v
    ]
    road = colors[0] if len(colors) == 1 else "unknown"
    return warning, road


class Flash:
    def __init__(self):
        self.edges = deque(maxlen=6)
        self.last = None

    def update(self, t, value):
        if value == "unknown" or (
            self.last is not None and not 0 < t - self.last <= 0.42
        ):
            self.edges.clear()
        self.last = t
        if value == "unknown":
            return value
        if not self.edges or value != self.edges[-1][1]:
            self.edges.append((t, value))
        if len(self.edges) >= 5 and t - self.edges[-1][0] <= 1.1:
            durations = np.diff([a for a, _ in list(self.edges)[-5:]])
            if (
                min(durations) >= 0.22
                and max(durations) <= 1.1
                and np.std(durations) < 0.22
            ):
                return "blinking"
        return value


def reflected(gray):
    smooth = cv2.blur(gray, (7, 5)).astype(float)
    x = np.arange(250, 510, 31)
    y = 276 - (x > 340)
    contrast = smooth[y, x] - (smooth[y, x - 15] + smooth[y, x + 15]) / 2
    return (contrast > 24).sum() >= 7 and np.median(contrast) > 34


def night_mode(t):
    lat, lon = os.getenv("SENSOR_LATITUDE"), os.getenv("SENSOR_LONGITUDE")
    if lat is None and lon is None:
        hour = datetime.fromtimestamp(t, ZONE).hour
        return hour >= 20 or hour < 5
    if not lat or not lon or not (-90 <= float(lat) <= 90 and -180 <= float(lon) <= 180):
        raise ValueError("Invalid local solar settings")
    utc = datetime.fromtimestamp(t, ZoneInfo("UTC"))
    phi = math.radians(float(lat))
    dec = math.radians(23.44) * math.sin(
        2 * math.pi * (utc.timetuple().tm_yday - 81) / 365.25
    )
    ha = math.radians((utc.hour + utc.minute / 60 - 12) * 15 + float(lon))
    return math.sin(phi) * math.sin(dec) + math.cos(phi) * math.cos(dec) * math.cos(
        ha
    ) < math.sin(math.radians(-8))


class Crossing:
    def __init__(self, encoder, heads, enable_night=True):
        self.night = NightGate(heads["night_gate"]) if enable_night else None
        self.encoder = encoder
        self.head = heads["arm"]
        self.reset()

    def reset(self):
        if self.night:
            self.night.reset()
        self.motion = Tracker()
        self.history = Flash()
        self.last = None
        self.down = None

    def update(self, im, t, age=0, prob=None):
        if (
            not isinstance(im, np.ndarray)
            or im.shape != (358, 680, 3)
            or im.dtype != np.uint8
            or not math.isfinite(t)
            or age is None
            or not 0 <= age < 1.5
            or self.last is not None
            and t <= self.last
            or im.std() < 6
        ):
            self.reset()
            return dict(
                barrier="unknown", warning="unknown", road="unknown", valid=False
            )
        self.last = t
        p = prob if prob is not None else scores(self.head, self.encoder([im]))[0]
        gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        hour = datetime.fromtimestamp(t, ZONE).hour
        day = 8 <= hour < 17 and gray.mean() >= 55
        arm = self.motion.update(im, t, p, day, age)
        if not day:
            # No evidence for night motion or an upright arm from light alone.
            arm = (
                "closed"
                if (arm == "closed" or (p[0] >= 0.58 and reflected(gray)))
                else "unknown"
            )
        # A near boom crossing a stationary horizontal far arm can mimic a
        # spurious upward ray. Wait until both are out of their down position.
        if self.down is not None and t - self.down > 14:
            self.down = None
        if arm == "closed":
            self.down = t
        if arm == "opening":
            from fixed.barrier import _arm

            far = _arm(gray, False)
            if self.down is None or (far and far[0] <= 1.5):
                arm = "unknown"
        w, r = lamps(im)
        night_active = bool(self.night and not day and night_mode(t))
        if night_active:
            arm = self.night.update(gray, t, arm)
            w, r = signal(im, w, r, self.night.model)
        elif self.night:
            self.night.reset()
        w = self.history.update(t, w)
        return dict(
            barrier=arm,
            warning=w,
            road=r,
            valid=True,
            day_mode=bool(day),
            night_v4=night_active,
            evidence="warning_active"
            if w in ("on", "blinking")
            else "no_active_warning"
            if w == "off"
            else "unknown",
        )
