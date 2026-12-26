"""Local presence model. No sensor, lamp or barrier input. Calibrated crop only."""

from pathlib import Path
import numpy as np
from fixed.model import SHA

BASE = Path(__file__).parent


def features(enc, imgs):
    # Fixed sight line across the rails. Omit warning lamps, road signals and gate.
    crops = [x[16:186, 255:540] for x in imgs]
    if any(im.shape != (358, 680, 3) for im in imgs):
        raise ValueError("camera")
    f = enc(crops)
    # retain coarse local features at each scale
    blocks = []
    for part in np.split(f, [64 * 20, 192 * 20], axis=1):
        a = part.reshape(len(imgs), -1, 4, 5)
        for z in [
            a.mean((2, 3)),
            a.std((2, 3)),
            a.mean(2)[:, :, 1:4].reshape(len(imgs), -1),
        ]:
            blocks.append(
                z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-6)
            )
    return np.concatenate(blocks, axis=1)


class Presence:
    def __init__(self, encoder, d):
        self.encoder = encoder
        if str(d["backbone"]) != SHA or int(d["version"]) != 1:
            raise ValueError("incompatible presence head")
        self.center = d["center"]
        self.coeff = d["coeff"]
        self.bias = float(d["bias"])

    def batch(self, imgs):
        return (features(self.encoder, imgs) - self.center) @ self.coeff + self.bias
