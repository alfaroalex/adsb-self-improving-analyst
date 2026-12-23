"""The SQL gate: what model-written queries may and may not do."""
import duckdb
import pytest

from sia import db, query


@pytest.fixture
def con():
    c = db.connect(":memory:")
    c.execute("INSERT INTO events (event_id, ts, icao, raw_hex, callsign) VALUES "
              "(1, '2026-12-21 21:00:00-05', 'abc123', 'x', 'TEST1'), (2, '2026-12-21 21:01:00-05', 'abc123', 'x', NULL)")
    db.rebuild_derived(c)
    c.execute("CREATE TABLE clock AS SELECT '2026-12-21 21:30:00-05'::TIMESTAMPTZ AS now")
    return c


@pytest.mark.parametrize("sql, msg", [
    ("DROP TABLE events", "only SELECT"),
    ("SELECT 1; SELECT 2", "exactly one"),
    ("SELECT * FROM read_csv('C:/secret.csv')", "table functions"),
    ("SELECT * FROM duckdb_tables()", "table functions"),
    ("SELECT * FROM arc.events", "unknown table"),
    ("SELECT * FROM events WHERE ts > now() - INTERVAL 1 HOUR", "wall-clock"),
    ("SELECT * FROM events WHERE ts > current_timestamp", "wall-clock"),
    ("SELEC icao FROM events", "parse"),
])
def test_rejects(con, sql, msg):
    with pytest.raises(query.QueryError, match=msg):
        query.run(con, sql)


def test_runs_and_collects_ids(con):
    r = query.run(con, "WITH s AS (SELECT * FROM sightings) SELECT sighting_id, icao, list(sighting_id) AS sighting_ids "
                       "FROM s WHERE start_ts > (SELECT now FROM clock) - INTERVAL 1 HOUR GROUP BY ALL")
    assert r["rows"] == [[1, "abc123", [1]]]
    assert query.cited_ids(r) == {"S1"}


def test_sql_error_is_reported(con):
    with pytest.raises(query.QueryError, match="SQL error"):
        query.run(con, "SELECT no_such_column FROM events")


def test_counts_are_not_ids():
    r = {"columns": ["icao", "n_sightings", "sighting_ids", "first_event_id"], "rows": [["abc", 3, [7, 8], 41]]}
    assert query.cited_ids(r) == {"S7", "S8", "E41"}
