"""One durable, bounded, source-specific queue. No raw image data."""

import hashlib
import http.client
import logging
import re
import sqlite3
import threading
import time
from urllib.parse import urlsplit
from uuid import UUID


def credentials(url, key):
    u = urlsplit(url)
    match = re.fullmatch(r"/v1/sources/([0-9a-f-]{36})/events", u.path)
    if (
        u.scheme != "https"
        or u.netloc != "api.bonnbahn.de"
        or u.query
        or u.fragment
        or not match
        or str(UUID(match[1])) != match[1]
        or not re.fullmatch(r"[A-Za-z0-9_-]+", key)
    ):
        raise ValueError("Persönlichen HTTPS-Endpunkt und API-Schlüssel prüfen")
    return u.path


def post(path, key, payload):
    conn = http.client.HTTPSConnection("api.bonnbahn.de", timeout=8)
    try:
        conn.request(
            "POST",
            path,
            body=payload,
            headers={
                "Authorization": "Bearer " + key,
                "Content-Type": "application/json",
            },
        )
        return conn.getresponse().status
    finally:
        conn.close()


class Outbox:
    def __init__(self, state, url, key, crossing):
        self.path = credentials(url, key)
        self.key = key
        label = hashlib.sha256((self.path + "|" + crossing).encode()).hexdigest()[:24]
        self.file = state / (label + ".sqlite")
        self.db = sqlite3.connect(self.file)
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS queue(id TEXT PRIMARY KEY, ts REAL, kind TEXT, payload BLOB)"
        )
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.worker, daemon=True)

    def add(self, event):
        with self.db:
            if event.event_type == "heartbeat":
                self.db.execute("DELETE FROM queue WHERE kind='heartbeat'")
            if self.db.execute("SELECT COUNT(*) FROM queue").fetchone()[0] >= 10000:
                raise RuntimeError("Sendepuffer voll. Verbindung und Schlüssel prüfen.")
            self.db.execute(
                "INSERT OR IGNORE INTO queue VALUES(?,?,?,?)",
                (event.event_id, time.time(), event.event_type, event.encode()),
            )

    def deliver(self, db):
        with db:
            removed = db.execute(
                "DELETE FROM queue WHERE ts < ? OR (kind='heartbeat' AND ts < ?)",
                (time.time() - 7 * 86400, time.time() - 90),
            ).rowcount
            if removed:
                logging.warning("%d veraltete Meldungen entfernt", removed)
        row = db.execute(
            "SELECT id,payload FROM queue ORDER BY rowid LIMIT 1"
        ).fetchone()
        if not row:
            return None
        status = post(self.path, self.key, row[1])
        if status in (200, 201, 400, 409, 413, 415, 422):
            if status >= 400:
                logging.error("Verworfen: HTTP %s, ID %s", status, row[0])
            with db:
                db.execute("DELETE FROM queue WHERE id=?", (row[0],))
        return status

    def worker(self):
        db = sqlite3.connect(self.file)
        delay = 1
        try:
            while not self.stop.is_set():
                try:
                    code = self.deliver(db)
                except (OSError, http.client.HTTPException, sqlite3.Error) as exc:
                    code = type(exc).__name__
                if code is None or code in (200, 201, 400, 409, 413, 415, 422):
                    delay = 1
                    self.stop.wait(0.2 if code is None else 1.1)
                else:
                    delay = min(300, delay * 2)
                    logging.warning(
                        "Meldung gepuffert (%s), neuer Versuch in %ds", code, delay
                    )
                    self.stop.wait(delay)
        finally:
            db.close()

    def close(self):
        self.stop.set()
        if self.thread.is_alive():
            self.thread.join(timeout=10)
        self.db.close()
