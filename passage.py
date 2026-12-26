"""One fixed view. Confirm a whole passage from image evidence only.

The short tracks from tracking.py are motion cues, never train counters.
"""

import math
import cv2
import numpy as np
from tracking import Tracker


class Passages:
    def __init__(self, kind=None, presence=None):
        self.model = presence
        self.kind = kind
        self.motion = Tracker()
        self.serial = 0
        self.reset()

    def reset(self):
        self.motion = Tracker()
        self.prev = None
        self.clock = None
        self._empty()

    def _empty(self):
        self.first = self.last = self.clear = None
        self.count = 0
        self.strong = 0
        self.frames = []
        self.hints = set()
        self.conflict = False
        self.confirmed = False
        self.ident = None
        self.prev_signature = None

    def _direction(self):
        return (
            next(iter(self.hints))
            if len(self.hints) == 1 and not self.conflict
            else "unknown"
        )

    def finish(self, reason="clip_end"):
        event = None
        if self.confirmed:
            kind = "unknown"
            if self.kind and not self.conflict and reason == "clear":
                # The local presence head validates these images independently of a YOLO box.
                kind = self.kind.sequence([im for _, im in self.frames], None)
            event = dict(
                id=self.ident,
                start=self.first,
                last_seen=self.last,
                visible_seconds=round(self.last - self.first, 3),
                observations=self.count,
                train_type=kind,
                direction_image=self._direction(),
                direction_route="unknown",
                reason=reason,
                ambiguous=self.conflict,
                countable=reason == "clear" and not self.conflict,
            )
        self._empty()
        return event

    def _sample(self, t, im):
        if not self.kind:
            return
        # Bounded deterministic coverage including both ends of a long train.
        self.frames.append((t, im.copy()))
        if len(self.frames) > 32:
            j = min(
                range(1, len(self.frames) - 1),
                key=lambda j: self.frames[j + 1][0] - self.frames[j - 1][0],
            )
            self.frames.pop(j)

    def update(
        self,
        im,
        t,
        box=None,
        *,
        score=None,
        multiple=False,
        mask_support=False,
        visual_presence=False,
    ):
        if (
            not isinstance(im, np.ndarray)
            or im.dtype != np.uint8
            or im.ndim != 3
            or im.shape[2] != 3
            or not math.isfinite(t)
            or self.clock is not None
            and t <= self.clock
        ):
            event = self.finish("invalid")
            self.reset()
            return dict(active_id=None, ended=event)
        if self.model is not None or score is not None:
            # Lost feed, uniform glow and unstructured sensor noise must abstain.
            if (
                im.shape != (358, 680, 3)
                or cv2.resize(
                    cv2.cvtColor(im, cv2.COLOR_BGR2GRAY),
                    (64, 36),
                    interpolation=cv2.INTER_AREA,
                ).std()
                < 6
            ):
                event = self.finish("invalid")
                self.reset()
                return dict(active_id=None, ended=event)
        event = None
        if self.clock is not None and (t - self.clock > 3.6 or self.shape != im.shape):
            event = self.finish("stream_gap")
            self.reset()
        self.clock = t
        self.shape = im.shape
        motion = self.motion.update(im, t, box)
        valid = motion["passage_id"] is not None
        if self.model and score is None:
            score = round(float(self.model.batch([im])[0]), 4)
        if score is not None and not math.isfinite(score):
            raise ValueError("bad score")
        # Scores are ridge outputs, not probabilities. Only use motion in the rail crop.
        patch = im[16:186, 255:540] if score is not None else im
        signature = cv2.resize(
            cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY),
            (24, 16),
            interpolation=cv2.INTER_AREA,
        )
        change = (
            0 if self.prev is None else float(cv2.absdiff(signature, self.prev).mean())
        )
        self.prev = signature
        if score is None:
            present = strong = valid or (visual_presence and not multiple)
        else:
            strong = score >= 0.55 or (score > 0.12 and valid)
            present = (
                strong
                or score >= 0.18
                or (self.first is not None and score > -0.1 and change > 4)
            )
        if self.last is not None and t - self.last > 3.6:
            event = self.finish("clear" if self.clear is not None else "stream_gap")
        if present:
            self.clear = None
            if self.first is None:
                self.first = t
            self.conflict |= multiple
            if motion["direction"] != "unknown":
                self.hints.add(motion["direction"])
            if len(self.hints) > 1:
                self.conflict = True
            if self.prev_signature is None or not np.array_equal(
                signature, self.prev_signature
            ):
                self.prev_signature = signature
                self.count += 1
                self.strong += int(strong)
                self.last = t
                self._sample(t, im)
                if (
                    self.count >= 2
                    and self.strong
                    and t - self.first >= 0.1
                    and not self.confirmed
                ):
                    self.serial += 1
                    self.ident = self.serial
                    self.confirmed = True
        elif (
            mask_support
            and not multiple
            and score is None
            and self.confirmed
            and not self.conflict
            and t - self.last <= 2.4
        ):
            # A mask can postpone an end. It cannot confirm, move or count a train.
            self.clear = None
        elif self.first is not None:
            self.conflict |= multiple
            if self.clear is None:
                self.clear = t
            elif t - self.clear >= 0.75 and t - self.last >= 1.35:
                event = self.finish("clear")
        return dict(active_id=self.ident, ended=event)
