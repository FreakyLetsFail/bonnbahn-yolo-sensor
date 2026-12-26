"""Sensor API v1. A passage is counted only after a clear end."""

from dataclasses import dataclass, asdict
from datetime import datetime, timezone
import json
import re
import tomllib
import uuid

OPPOSITE = {
    "unknown": "unknown",
    "northbound": "southbound",
    "southbound": "northbound",
}
ARMS = {"unknown", "opening", "closing", "open", "closed"}


@dataclass(frozen=True)
class Event:
    event_id: str
    crossing_id: str
    observed_at: str
    event_type: str
    data: dict
    schema_version: int = 1

    def encode(self):
        return json.dumps(asdict(self), separators=(",", ":"), allow_nan=False).encode()


class Triggers:
    def __init__(self, config):
        with config.open("rb") as file:
            opts = tomllib.load(file)
        self.crossing = opts["crossing_id"]
        if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,95}", self.crossing):
            raise ValueError("crossing_id prüfen")
        right = opts["right"]
        if right not in OPPOSITE:
            raise ValueError("right muss northbound, southbound oder unknown sein")
        self.directions = {"right": right, "left": OPPOSITE[right]}
        self.arm = None
        self.arm_at = self.beat_at = float("-inf")

    def make(self, kind, t, data):
        iso = datetime.fromtimestamp(t, timezone.utc).isoformat()
        return Event(str(uuid.uuid4()), self.crossing, iso, kind, data)

    def update(self, t, end, crossing=None):
        if (
            end
            and end["countable"] is True
            and end["reason"] == "clear"
            and end["ambiguous"] is False
        ):
            kind = end.get("train_type")
            yield self.make(
                "train_passage",
                end["last_seen"],
                {
                    "direction": self.directions.get(
                        end.get("direction_image"), "unknown"
                    ),
                    "train_type": kind
                    if kind in ("freight", "passenger")
                    else "unknown",
                },
            )
        if crossing is not None:
            arm = crossing.get("barrier") if crossing.get("valid") else None
            if arm not in ARMS:
                arm = "unknown"
            if self.arm != arm or t - self.arm_at >= 60:
                self.arm, self.arm_at = arm, t
                yield self.make("barrier_state", t, {"state": arm})
        if t - self.beat_at >= 60:
            self.beat_at = t
            yield self.make("heartbeat", t, {})
