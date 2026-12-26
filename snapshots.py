"""Read a single JPEG per request from a trusted HTTPS camera, without redirects."""

import http.client
import time
from urllib.parse import urlsplit
import cv2
import numpy as np


def snapshots(url):
    endpoint = urlsplit(url)
    if (
        endpoint.scheme != "https"
        or not endpoint.hostname
        or endpoint.username
        or endpoint.fragment
    ):
        raise ValueError("CAMERA_URL benötigt eine HTTPS-Bildadresse ohne Benutzerinfo")
    path = endpoint.path or "/"
    if endpoint.query:
        path += "?" + endpoint.query
    previous = None
    last = time.monotonic()
    limit = 4 * 1024 * 1024
    while True:
        tic = time.monotonic()
        conn = http.client.HTTPSConnection(endpoint.hostname, endpoint.port, timeout=6)
        try:
            conn.request(
                "GET",
                path,
                headers={"Cache-Control": "no-cache", "Accept": "image/jpeg"},
            )
            response = conn.getresponse()
            raw = response.read(limit + 1)
            if (
                response.status != 200
                or not raw.startswith(b"\xff\xd8")
                or len(raw) > limit
                or float(response.getheader("Age", "0")) > 2
            ):
                raise ValueError()
            im = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            if im is None or time.monotonic() - tic > 2:
                raise ValueError()
        except Exception:
            raise RuntimeError(
                "HTTPS-Kamerabild fehlt, ist ungültig oder zu alt"
            ) from None
        finally:
            conn.close()
        if previous != raw:
            previous = raw
            last = time.monotonic()
            yield im, time.time()
        elif time.monotonic() - last > 10:
            raise RuntimeError("Kamerabild eingefroren")
        time.sleep(max(0, 1 - (time.monotonic() - tic)))
