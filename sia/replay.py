"""Replay: feed recorded events into a run's database one time step at a time.

The run database starts empty. Each `advance()` copies the next slice of
events from the archive and moves the replay clock forward, so at any moment
the run database holds only the past. Detectors, questions and forecasts can
therefore never see the future, which is what makes forecast scoring honest.

Replay is step-driven, not wall-clock-driven: a 10-minute step takes as long
as the analyst needs to think about it. That makes runs reproducible and as
fast as the GPU allows (the "accelerated" part).
"""
from datetime import datetime, timedelta

import duckdb

from sia import db


class Replay:
    def __init__(self, con: duckdb.DuckDBPyConnection, archive: str, start: datetime, end: datetime):
        self.con, self.end = con, end
        con.execute(f"ATTACH '{archive}' AS arc (READ_ONLY)")
        self.now = start
        self._set_clock()

    def _set_clock(self):
        # Model-written SQL reads the replay time from here, never from now().
        self.con.execute("CREATE OR REPLACE TABLE clock AS SELECT ?::TIMESTAMPTZ AS now", [self.now])

    def advance(self, step: timedelta) -> int:
        """Move the clock forward by `step`; return how many events arrived."""
        new_now = min(self.now + step, self.end)
        n = self.con.execute(
            "INSERT INTO events SELECT * FROM arc.events WHERE ts > ? AND ts <= ? RETURNING 1",
            [self.now, new_now]).fetchall()
        self.now = new_now
        self._set_clock()
        db.rebuild_derived(self.con)
        return len(n)

    @property
    def done(self) -> bool:
        return self.now >= self.end


def archive_span(archive: str):
    con = duckdb.connect(archive, read_only=True)
    span = con.execute("SELECT min(ts), max(ts) FROM events").fetchone()
    con.close()
    return span
