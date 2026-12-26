"""Calibrated visual train-type classifier. Requires an actual train passage."""

import hashlib
import cv2
import numpy as np


SHA = "9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef"
CLASSES = ("passenger", "freight")
VERSION = "kind-2"
MAX_FRAMES = 8


class Features:
    def __init__(self, layers):
        self.layers = layers

    def __call__(self, frames):
        import torch

        crops = []
        profiles = []
        for f in frames:
            if (
                not isinstance(f, np.ndarray)
                or f.dtype != np.uint8
                or f.shape != (358, 680, 3)
            ):
                raise ValueError("expected 680x358 BGR")
            crops.append(
                cv2.resize(
                    f[:250, :560, ::-1], (448, 192), interpolation=cv2.INTER_AREA
                )
            )
            # Per-height colour profiles in clear central area. Suppress fixed poles/signals.
            p = (
                cv2.resize(
                    f[:250, 270:540], (24, 25), interpolation=cv2.INTER_AREA
                ).astype(float)
                / 255.0
            )
            profiles.append(np.quantile(p, [0.2, 0.5, 0.8], axis=1).ravel())
        if not 1 <= len(crops) <= MAX_FRAMES:
            raise ValueError("expected one to eight frames from a single passage")
        x = torch.from_numpy(np.stack(crops)).permute(0, 3, 1, 2).float() / 255.0
        vectors = []
        with torch.inference_mode():
            for i, layer in enumerate(self.layers):
                x = layer(x)
                if i in (4, 6, 8, 10):
                    for z in (x.mean((2, 3)), x.std((2, 3))):
                        vectors.append(torch.nn.functional.normalize(z, dim=1))
        return torch.cat(vectors, dim=1).numpy().astype(float), np.stack(profiles)


def supported(frame, box):
    if (
        not isinstance(frame, np.ndarray)
        or frame.dtype != np.uint8
        or frame.shape != (358, 680, 3)
    ):
        return False
    if frame[:250, :560, 1].std() < 5:
        return False
    try:
        x, y, r, b = np.asarray(box, dtype=float)
    except (ValueError, TypeError, OverflowError):
        return False
    return (
        np.ndim(x) == 0
        and 0 <= x < r <= 680
        and 0 <= y < b <= 358
        and min(560, r) - x >= 90
        and min(250, b) - y >= 50
    )


def classify(model, features):
    vectors, profiles = features
    scores = (vectors - model["center"]) @ model["coeff"]
    if not np.isfinite(scores).all():
        return "unknown"
    # Strong contrast of a broad, illuminated band against the car body.
    q = profiles.reshape((-1, 3, 25, 3))[:, 1].mean(2)
    peak = np.stack([q[:, j : j + 4].mean(1) for j in range(3, 19)]).max(0)
    window = (peak > 0.68) & (peak - np.quantile(q, 0.2, axis=1) > 0.55)
    scores = np.clip(scores, -1.0, 1.0)
    scores[window] = np.minimum(-0.4, scores[window] - 0.65)
    # Median and mean limit the effect of one atypical car or a gap.
    score = 0.5 * (scores.mean() + np.median(scores))
    if score < -0.1 and np.mean(scores > 0.3) < 0.4:
        return "passenger"
    # Freight needs repeated evidence or a very strong individual frame.
    if score > 0.25 and (sum(scores > 0.2) >= 2 or (len(scores) == 1 and score > 0.85)):
        return "freight"
    return "unknown"


class Kind:
    """Create once for the fixed 680x358 crop. No detection of train presence."""

    def __init__(self, layers, head):
        self.head = head
        if str(head["sha"]) != SHA or str(head["version"]) != VERSION:
            raise ValueError("incompatible type model")
        self.backbone = Features(layers)

    def predict(self, frame_bgr, box_xyxy_pixel):
        return self.sequence([frame_bgr], [box_xyxy_pixel])

    def sequence(self, frames, boxes):
        """Boxes=None only for a separately confirmed, time-aligned passage."""
        if frames is None:
            return "unknown"
        if boxes is None:
            boxes = [(0, 0, 680, 358)] * len(frames)
        if len(frames) != len(boxes):
            return "unknown"
        selected = []
        seen = set()
        for f, b in zip(frames, boxes):
            if not supported(f, b):
                continue
            signature = hashlib.sha256(f[:250, :560].tobytes()).digest()
            if signature not in seen:
                selected.append(f)
                seen.add(signature)
        if not selected:
            return "unknown"
        if len(selected) > MAX_FRAMES:
            selected = [
                selected[i]
                for i in np.linspace(0, len(selected) - 1, MAX_FRAMES, dtype=int)
            ]
        return classify(self.head, self.backbone(selected))
