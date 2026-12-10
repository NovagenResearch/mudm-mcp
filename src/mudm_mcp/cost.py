"""Per-call cost tracker: how many bytes a tool call fetched, from where, and how long it took.

A ``ContextVar`` holds the active tracker, so worker threads started with ``contextvars.copy_context()``
report to the caller's tracker. ``add`` is a no-op outside ``track()``.

Over HTTP the bytes are measured: ``watch(con)`` has a DuckDB connection log its HTTP requests and
``close(con)`` adds the ``Content-Length`` of its logged GET responses. The ``add`` figures (footer
statistics, sizes) are the fallback, used when any connection was not measured."""
from __future__ import annotations

import contextvars
import threading
from contextlib import contextmanager


RESERVE_CHARS = 200   # room tools leave in their size budget for the ``"cost"`` block the server adds (at most ~130)


class Cost:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._bytes = 0
        self._exact = 0            # the part of _bytes added as a number with estimated=False
        self._http = 0             # the part of _bytes the caller fetched over HTTP itself (``http=True``)
        self._unknown = False
        self._estimated = False
        self._sources: set[str] = set()
        self._open: dict[int, object] = {}   # watched connections not yet closed through ``close``
        self._n_watched = 0
        self._measured = 0
        self._unmeasured = False             # a watch was refused or a log could not be read

    def watched(self, con) -> None:
        with self._lock:
            self._open[id(con)] = con
            self._n_watched += 1

    def unwatched(self, con) -> bool:
        """Forget ``con``; whether it was watched (and open) under this tracker."""
        with self._lock:
            return self._open.pop(id(con), None) is not None

    def measured(self, n_bytes: int) -> None:
        with self._lock:
            self._measured += int(n_bytes)

    def not_measured(self) -> None:
        with self._lock:
            self._unmeasured = True

    def add(self, n_bytes: int | None, source: str, estimated: bool = False, http: bool = False) -> None:
        with self._lock:
            if n_bytes is None:
                self._unknown = True
            else:
                self._bytes += int(n_bytes)
                if http:
                    self._http += int(n_bytes)
                if not estimated:
                    self._exact += int(n_bytes)
            self._estimated = self._estimated or estimated
            self._sources.add(source)

    def fetched(self) -> int:
        """The bytes known to be fetched over HTTP so far: ``http=True`` adds plus the measured bytes of
        connections closed. Local reads and estimates do not count."""
        with self._lock:
            return self._http + self._measured

    def as_dict(self, elapsed_s: float) -> dict:
        with self._lock:
            if self._n_watched and not self._unmeasured and not self._open:
                sources = self._sources | {"remote"} if self._measured else self._sources
                return {"elapsed_s": round(elapsed_s, 2), "bytes_fetched": self._exact + self._measured,
                        "bytes_estimated": False, "sources": sorted(sources)}
            return {"elapsed_s": round(elapsed_s, 2),
                    "bytes_fetched": None if self._unknown else self._bytes,
                    "bytes_estimated": self._estimated,
                    "sources": sorted(self._sources)}


_current: contextvars.ContextVar[Cost | None] = contextvars.ContextVar("mudm_cost", default=None)


@contextmanager
def track():
    c = Cost()
    token = _current.set(c)
    try:
        yield c
    finally:
        _current.reset(token)


def add(n_bytes: int | None, source: str, estimated: bool = False, http: bool = False) -> None:
    """Add ``n_bytes`` to the call's cost; ``http=True`` says the caller fetched them over HTTP itself."""
    c = _current.get()
    if c is not None:
        c.add(n_bytes, source, estimated, http)


def fetched() -> int:
    """The bytes the active tracker knows were fetched over HTTP so far; 0 outside a tracker."""
    c = _current.get()
    return c.fetched() if c is not None else 0


def _enable_logging(con) -> None:
    con.execute("CALL enable_logging('HTTP')")


def _logged_bytes(con) -> int | None:
    """The sum of the lengths of the GET responses ``con`` logged; ``None`` when one that carries a body (status
    200 or 206, or no response at all) has no readable ``Content-Length`` (any header case), so the sum would be
    too low. Other statuses add their length when they have one."""
    rows = con.execute("SELECT response.status, response IS NULL, map_entries(response.headers) "
                       "FROM duckdb_logs_parsed('HTTP') WHERE request.type = 'GET'").fetchall()
    total = 0
    for status, no_response, headers in rows:
        length = next((e["value"] for e in headers or [] if str(e["key"]).lower() == "content-length"), None)
        try:
            n = int(str(length).strip())
        except (TypeError, ValueError):
            n = None
        code = str(status or "").rsplit("_", 1)[-1]
        if n is None:
            if no_response or code in ("200", "206"):
                return None
            continue
        total += n
    return total


def watch(con) -> bool:
    """Inside a tracker: have ``con`` (and its cursors) log its HTTP requests, so ``close`` can add what it
    fetched; ``True``. ``False`` when the DuckDB build refuses (the call then reports estimates) or outside a
    tracker. Call before the configuration is locked and before the first read."""
    import duckdb  # lazy

    c = _current.get()
    if c is None:
        return False
    try:
        _enable_logging(con)
    except duckdb.Error:
        c.not_measured()
        return False
    c.watched(con)
    return True


def close(con) -> None:
    """Close ``con``. A connection watched under the active tracker first adds the ``Content-Length`` of its
    logged GET responses as measured bytes; a log that cannot be read marks the call as not fully measured.
    Never raises."""
    c = _current.get()
    try:
        if c is not None and c.unwatched(con):
            try:
                n = _logged_bytes(con)
            except Exception:
                n = None
            if n is None:
                c.not_measured()
            else:
                c.measured(n)
    finally:
        con.close()
