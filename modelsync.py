"""Only accept signed detector releases. No script or dependency updates."""

import hashlib
import json
import logging
import os
import re
import tempfile
from pathlib import Path
from urllib.request import urlopen
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

PUBLIC_KEY = "1f5a40ee1f1da7f0967f6bad81d5acdfc6f8a3ca0353e6e95b5a068018866cad"
REPO = "FreakyLetsFail/bonnbahn-yolo-sensor"
FEED = f"https://raw.githubusercontent.com/{REPO}/main/models/latest.json"
BUNDLED = Path(__file__).resolve().parent / "models/latest.json"
LIMIT = 64 * 1024 * 1024


def verify(doc, fixed=False, preview=False):
    payload = doc["model"]
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    Ed25519PublicKey.from_public_bytes(bytes.fromhex(PUBLIC_KEY)).verify(
        bytes.fromhex(doc["signature"]), raw
    )
    if (
        ("heads" in payload) != fixed
        or (fixed and not re.fullmatch("[0-9a-f]{64}", payload["heads"]))
        or (preview and not fixed)
        or payload["format"] != (2 if preview else 1)
        or type(payload["revision"]) is not int
        or payload["revision"] < 1
        or not re.fullmatch("[0-9a-f]{64}", payload["sha256"])
        or not any(
            payload["url"].startswith(f"https://github.com/{repo}/releases/download/")
            for repo in ("ultralytics/assets", REPO)
        )
        or not payload["url"].endswith(".pt")
    ):
        raise ValueError("Inkompatibles Modell")
    return payload


def fetch(url, limit):
    with urlopen(url, timeout=15) as response:
        if not response.url.startswith("https://"):
            raise ValueError("HTTPS erforderlich")
        data = response.read(limit + 1)
        if len(data) > limit:
            raise ValueError("Download zu groß")
        return data


def atomic(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp.write(data)
        tmp.flush()
        os.fsync(tmp.fileno())
    os.replace(tmp.name, path)


def load(state, doc, factory, offline, fixed=False, preview=False):
    meta = verify(doc, fixed, preview)
    digest = meta["sha256"]
    path = state / (digest + ".pt")
    if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        if offline:
            raise ValueError("Lokales Modell fehlt oder ist beschädigt")
        data = fetch(meta["url"], LIMIT)
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError("Falsche Prüfsumme")
        atomic(path, data)
    if not fixed:
        return factory(path)
    from fixed.model import SHA

    if digest != SHA:
        raise ValueError("Unpassende YOLO-Basis")
    prefix = "preview" if preview else "fixed"
    name = f"{prefix}-r{meta['revision']}.npz"
    heads = BUNDLED.parent / name
    if not heads.exists():
        heads = state / name
    if (
        not heads.exists()
        or hashlib.sha256(heads.read_bytes()).hexdigest() != meta["heads"]
    ):
        if offline:
            raise ValueError("Zusatzgewichte fehlen oder sind beschädigt")
        data = fetch(FEED.rsplit("/", 1)[0] + "/" + name, 2 * 1024 * 1024)
        if hashlib.sha256(data).hexdigest() != meta["heads"]:
            raise ValueError("Falsche Prüfsumme der Zusatzgewichte")
        heads = state / name
        atomic(heads, data)
    return factory(path, heads)


def sync(state, factory, current=0, offline=False, fixed=False, preview=False):
    """Warm-test before marking active. Preserve the last working revision."""
    if preview and not fixed:
        raise ValueError("Testgewichte erfordern das Profil fixed")
    prefix = "preview" if preview else "fixed"
    index = state / (f"{prefix}-active.json" if fixed else "active.json")
    feed = FEED.replace("latest.json", f"{prefix}.json") if fixed else FEED
    bundled = BUNDLED.with_name(f"{prefix}.json") if fixed else BUNDLED
    initial = json.loads(bundled.read_bytes())
    minimum = verify(initial, fixed, preview)["revision"]
    candidates = {minimum: initial}
    if index.exists():
        try:
            saved = json.loads(index.read_bytes())
            candidates[verify(saved, fixed, preview)["revision"]] = saved
        except Exception as exc:
            logging.warning("Defekter Modellindex (%s)", type(exc).__name__)
    if not offline:
        try:
            new = json.loads(fetch(feed, 8192))
            rev = verify(new, fixed, preview)["revision"]
            if rev > max(max(candidates), current):
                candidates[rev] = new
        except Exception as exc:
            logging.warning("Modellabfrage fehlgeschlagen (%s)", type(exc).__name__)
    for revision in sorted(candidates, reverse=True):
        if revision <= current:
            return None
        try:
            doc = candidates[revision]
            detector = load(state, doc, factory, offline, fixed, preview)
            atomic(index, json.dumps(doc).encode())
            # Retain the active release, its immediate predecessor and the bundled baseline.
            keep = {verify(d, fixed, preview)["sha256"] for d in candidates.values()}
            keep.add(verify(json.loads(BUNDLED.read_bytes()))["sha256"])
            if fixed:
                for old in state.glob(f"{prefix}-r*.npz"):
                    if (
                        re.fullmatch(rf"{prefix}-r[0-9]+", old.stem)
                        and int(old.stem.removeprefix(f"{prefix}-r")) not in candidates
                    ):
                        old.unlink(missing_ok=True)
            for cached in [] if fixed else state.glob("*.pt"):
                if (
                    re.fullmatch("[0-9a-f]{64}", cached.stem)
                    and cached.stem not in keep
                ):
                    try:
                        cached.unlink()
                    except OSError:
                        logging.warning(
                            "Alter Modellcache konnte nicht bereinigt werden"
                        )
            return revision, detector
        except Exception as exc:
            logging.warning(
                "Modell r%s nicht geladen (%s)", revision, type(exc).__name__
            )
    if not current:
        raise RuntimeError("Kein einsatzfähiges Modell")
