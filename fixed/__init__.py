"""Public calibrated profile for a fixed view. No image or URL is embedded."""

from pathlib import Path
import cv2
import numpy as np
from fixed.crossing import Crossing
from fixed.kind import Kind
from fixed.model import Encoder, SHA
from fixed.occupancy import Presence
from passage import Passages


def view(frame):
    if frame.shape == (760, 1000, 3):
        frame = frame[136:494, 20:700]
    if frame.shape != (358, 680, 3):
        raise ValueError(
            "Das Profil fixed benötigt die kalibrierte Ansicht 680×358 oder das Originalpanorama 1000×760"
        )
    return frame


def bundled_heads(path=Path(__file__).resolve().parents[1] / "models/fixed-r1.npz"):
    with np.load(path, allow_pickle=False) as data:
        return {
            name: {
                k[len(name) + 1 :]: data[k]
                for k in data.files
                if k.startswith(name + "_")
            }
            for name in ("arm", "presence", "night_gate", "kind")
        }


def profile(detector, path, train_only=False):
    """Reuse the already verified YOLO layers rather than loading three networks."""
    heads = bundled_heads(path)
    layers = detector.yolo.model.model[:11]
    if any(m.f != -1 for m in layers) or str(heads["arm"]["sha"]) != SHA:
        raise ValueError("Backbone nicht kompatibel")
    cv2.setNumThreads(1)
    encoder = Encoder(layers)
    crossing = None if train_only else Crossing(encoder, heads)
    presence = Presence(encoder, heads["presence"])
    kind = Kind(layers, heads["kind"])
    # Exercise all loaded heads, including the night branch, before accepting an update.
    image = np.random.default_rng(42).integers(0, 256, (358, 680, 3), dtype=np.uint8)
    if not np.isfinite(presence.batch([image])).all():
        raise ValueError("Ungültige Belegung")
    kind.sequence([image], None)
    if crossing:
        crossing.update(image, 946684800)
        crossing.reset()
    return Passages(kind=kind, presence=presence), crossing
