"""Run model-written SQL safely and return rows the answer can cite.

The model proposes SQL; code decides whether it may run:
  1. Parse with sqlglot (DuckDB dialect). Exactly one statement, and it must be a SELECT.
  2. Every table it reads must be one of the analyst views (or its own CTE). That
     blocks file readers like read_csv(), system tables and everything else.
  3. Wall-clock functions are rejected: "now" is the replay clock, `clock.now`.
  4. Results are capped at MAX_ROWS and the query is interrupted after TIMEOUT_S.
"""
import threading

import duckdb
import sqlglot
from sqlglot import exp

ALLOWED = {"events", "sightings", "emitters", "hourly", "observations", "clock"}
BANNED_FUNCS = {"now", "current_timestamp", "current_date", "today", "get_current_timestamp", "getenv"}
MAX_ROWS = 50
TIMEOUT_S = 10

# What the model is told about the data (also its only map of the schema).
SCHEMA_DOC = """Tables (DuckDB SQL). Timestamps are TIMESTAMPTZ in local time.
clock(now)  -- one row: the current replay time. ALWAYS use (SELECT now FROM clock) for "now"; now() is not allowed.
events(event_id, ts, icao, df, tc, msg_type, callsign, category, lat, lon, alt_baro_ft, geo_minus_baro_ft,
       gs_kt, track_deg, vrate_fpm, squawk, emergency, nic, nac_p, sil, rssi_dbfs, rssi_rx1, rssi_rx2,
       range_km, raw_hex)
   -- one row per decoded ADS-B message. msg_type: ident|airborne_pos|surface_pos|velocity|status|target_state|op_status.
   -- nic (position integrity, normal 8+) and nac_p (accuracy, normal 9+) drop when GNSS is degraded.
   -- two antennas: rssi_rx1 / rssi_rx2 are the signal strength on each (NULL = that antenna missed the
   -- message); rssi_dbfs is the stronger. RX2 was added part-way through the recording.
sightings(sighting_id, icao, start_ts, end_ts, duration_s, n_events, callsigns VARCHAR[], squawks VARCHAR[], category,
          max_df, min_alt_ft, max_alt_ft, max_gs_kt, min_range_km, max_range_km, mean_rssi_dbfs, max_rssi_dbfs,
          min_nic, min_nac_p, max_emergency, has_position, max_implied_speed_kt, first_event_id, last_event_id)
   -- one row per continuous track of one aircraft (a gap > 5 min starts a new sighting).
emitters(icao, first_seen, last_seen, n_sightings, n_events, callsigns VARCHAR[], category)
hourly(hour, n_events, n_aircraft, mean_rssi_dbfs, min_nic, min_nac_p)
observations(obs_id, detected_at, detector, subject, score, summary, features JSON, evidence VARCHAR[])
   -- what the anomaly detectors found earlier.
IDs in SQL are plain integers: WHERE event_id = 4044, not 'E4044' (the S/E prefix is only for citing).
Citable IDs: always include sighting_id or event_id in your SELECT so the answer can cite S<id>/E<id>.
In aggregates, add list(sighting_id) AS sighting_ids (or list(event_id) AS event_ids) so the counted records are citable.
Example: SELECT sighting_id, icao, start_ts, callsigns FROM sightings
         WHERE start_ts > (SELECT now FROM clock) - INTERVAL 1 HOUR ORDER BY start_ts"""


class QueryError(Exception):
    pass


def validate(sql: str) -> str:
    try:
        stmts = [s for s in sqlglot.parse(sql, read="duckdb") if s is not None]
    except sqlglot.errors.ParseError as e:
        raise QueryError(f"SQL does not parse: {str(e)[:200]}") from None
    if len(stmts) != 1:
        raise QueryError("exactly one SQL statement is allowed")
    tree = stmts[0]
    if not isinstance(tree, (exp.Select, exp.Union, exp.Intersect, exp.Except)):
        raise QueryError("only SELECT queries are allowed")
    ctes = {c.alias_or_name.lower() for c in tree.find_all(exp.CTE)}
    for t in tree.find_all(exp.Table):
        if not isinstance(t.this, exp.Identifier):
            raise QueryError("table functions (read_csv, etc.) are not allowed")
        # No schema/database prefixes: replay attaches the full archive as `arc`,
        # and arc.events would let a query read the future.
        if t.args.get("db") or t.args.get("catalog") or t.name.lower() not in ALLOWED | ctes:
            raise QueryError(f"unknown table '{t.name}'; use only: {', '.join(sorted(ALLOWED))}")
    for f in tree.find_all(exp.Func):
        name = (f.sql_name() if not isinstance(f, exp.Anonymous) else f.name).lower()
        if name in BANNED_FUNCS or isinstance(f, (exp.CurrentTimestamp, exp.CurrentDate)):
            raise QueryError("wall-clock functions are not allowed; use (SELECT now FROM clock)")
    return tree.sql(dialect="duckdb")


def run(con: duckdb.DuckDBPyConnection, sql: str) -> dict:
    """Validate and execute. Returns {"sql", "columns", "rows", "truncated"} or raises QueryError."""
    clean = validate(sql)
    timer = threading.Timer(TIMEOUT_S, con.interrupt)
    timer.start()
    try:
        cur = con.execute(f"SELECT * FROM ({clean}) AS q LIMIT {MAX_ROWS + 1}")
        rows = cur.fetchall()
        cols = [d[0] for d in cur.description]
    except duckdb.InterruptException:
        raise QueryError(f"query took longer than {TIMEOUT_S}s") from None
    except duckdb.Error as e:
        raise QueryError(f"SQL error: {str(e).splitlines()[0][:300]}") from None
    finally:
        timer.cancel()
    return {"sql": clean, "columns": cols, "rows": [list(r) for r in rows[:MAX_ROWS]],
            "truncated": len(rows) > MAX_ROWS}


def id_prefix(column: str) -> str | None:
    """Which record type an ID column holds: sighting_id(s) -> S, event_id(s) -> E, else None.
    Counts like n_sightings are deliberately not IDs."""
    c = column.lower()
    if not (c.endswith("_id") or c.endswith("_ids")):
        return None
    return "S" if "sighting" in c else "E" if "event" in c else None


def cited_ids(result: dict) -> set[str]:
    """Every S/E/O ID that appears in a result: from ID columns, lists of IDs, and evidence arrays."""
    ids = set()
    for row in result["rows"]:
        for col, val in zip(result["columns"], row):
            prefix = id_prefix(col)
            for v in (val if isinstance(val, list) else [val]):
                if prefix and isinstance(v, int):
                    ids.add(f"{prefix}{v}")
                elif isinstance(v, str) and len(v) > 1 and v[0] in "SEO" and v[1:].isdigit():
                    ids.add(v)                       # evidence arrays, obs_id
    return ids
