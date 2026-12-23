"""DuckDB schema and the derived tables/views the analyst queries.

Why DuckDB: the data is append-only, time-stamped and small (well under 10M
rows), and every question is an aggregation over time windows (counts, rates,
baselines, first-seen). An embedded columnar engine does that fast, in one
file per run, with no server to run. Embeddings for the system's own questions
live here too (FLOAT[] column, brute-force cosine): a few thousand vectors do
not need a separate vector database.

Record IDs the model cites:  E<event_id>  for one decoded message,
                             S<sighting_id> for one continuous track.
"""
import duckdb

EVENTS = """
CREATE TABLE IF NOT EXISTS events (
    event_id      BIGINT PRIMARY KEY,   -- cited as E<id>
    ts            TIMESTAMPTZ NOT NULL, -- receive time (UTC)
    icao          VARCHAR NOT NULL,     -- 24-bit transponder address: the emitter identity
    df            TINYINT,              -- 17 = ADS-B transponder, 18 = non-transponder / TIS-B
    tc            TINYINT,              -- ADS-B type code
    msg_type      VARCHAR,              -- ident | airborne_pos | surface_pos | velocity | status | target_state | op_status
    callsign      VARCHAR,
    category      VARCHAR,              -- emitter category, e.g. A3 = large aircraft, A7 = rotorcraft
    lat           DOUBLE,
    lon           DOUBLE,
    alt_baro_ft   INTEGER,
    geo_minus_baro_ft INTEGER,          -- GNSS altitude minus barometric altitude
    gs_kt         REAL,
    track_deg     REAL,
    vrate_fpm     INTEGER,
    squawk        VARCHAR,
    emergency     TINYINT,              -- 0 = none
    nic           TINYINT,              -- navigation integrity (position messages)
    nac_p         TINYINT,              -- navigation accuracy (status messages)
    sil           TINYINT,              -- source integrity level
    rssi_dbfs     REAL,                 -- received signal strength (best antenna)
    rssi_rx1      REAL,                 -- strength on receive port 1 (NULL = that port missed it)
    rssi_rx2      REAL,                 -- strength on receive port 2 (NULL = missed, or port not recorded)
    range_km      REAL,                 -- distance from the receiver, if its position is configured
    raw_hex       VARCHAR NOT NULL      -- the original 112-bit frame
);
"""

# Tables the analyst loop writes. JSON columns keep the schema small and the
# log self-describing; the same records also go to questions.jsonl.
SYSTEM = """
CREATE TABLE IF NOT EXISTS observations (
    obs_id      VARCHAR PRIMARY KEY,   -- O<n>
    detected_at TIMESTAMPTZ,           -- replay clock when detected
    detector    VARCHAR,
    subject     VARCHAR,               -- icao, hour bucket, or 'all'
    score       DOUBLE,                -- detector-specific strength, higher = more unusual
    summary     VARCHAR,               -- one-line human description
    features    JSON,
    evidence    VARCHAR[]              -- record IDs (E.. / S..) supporting it
);
CREATE TABLE IF NOT EXISTS questions (
    q_id        VARCHAR PRIMARY KEY,   -- Q<n>
    generation  INTEGER,
    strategy    VARCHAR,
    obs_id      VARCHAR,
    asked_at    TIMESTAMPTZ,
    text        VARCHAR,
    record      JSON,                  -- full question, plan, answer, verification, scores
    status      VARCHAR,               -- answered | watch | failed | duplicate
    reward      DOUBLE,
    embedding   FLOAT[]
);
CREATE TABLE IF NOT EXISTS watch_items (
    watch_id    VARCHAR PRIMARY KEY,
    q_id        VARCHAR,
    created_at  TIMESTAMPTZ,
    deadline    TIMESTAMPTZ,
    plan        JSON,                  -- query plan re-run each tick
    condition   JSON,                  -- {"op": ">=", "value": 1} applied to the plan's first number
    prediction  BOOLEAN,               -- what the model predicted the condition will be by the deadline
    probability DOUBLE,                -- its stated confidence in that prediction
    resolved_at TIMESTAMPTZ,
    outcome     BOOLEAN                -- what actually happened
);
"""

SIGHTINGS = """
CREATE OR REPLACE TABLE sightings AS
WITH ordered AS (
    SELECT *, lag(ts) OVER (PARTITION BY icao ORDER BY ts) AS prev_ts FROM events
), segmented AS (
    -- A gap of more than 5 minutes starts a new sighting.
    SELECT *, sum(CASE WHEN prev_ts IS NULL OR ts - prev_ts > INTERVAL 5 MINUTE THEN 1 ELSE 0 END)
              OVER (PARTITION BY icao ORDER BY ts ROWS UNBOUNDED PRECEDING) AS seg
    FROM ordered
), pos AS (
    -- Implied speed between consecutive positions: catches impossible jumps.
    SELECT icao, seg, ts, lat, lon,
           lag(lat) OVER w AS plat, lag(lon) OVER w AS plon, lag(ts) OVER w AS pts
    FROM segmented WHERE lat IS NOT NULL
    WINDOW w AS (PARTITION BY icao, seg ORDER BY ts)
), jumps AS (
    SELECT icao, seg,
           max(CASE WHEN epoch(ts) - epoch(pts) >= 1 THEN
               2 * 3440.065 * asin(sqrt(pow(sin(radians(lat - plat) / 2), 2)
                 + cos(radians(plat)) * cos(radians(lat)) * pow(sin(radians(lon - plon) / 2), 2)))
               / ((epoch(ts) - epoch(pts)) / 3600.0) END) AS max_implied_speed_kt
    FROM pos GROUP BY icao, seg
)
SELECT row_number() OVER (ORDER BY min(s.ts), s.icao)::BIGINT AS sighting_id,
       s.icao,
       min(s.ts) AS start_ts, max(s.ts) AS end_ts,
       round(epoch(max(s.ts)) - epoch(min(s.ts)))::INTEGER AS duration_s,
       count(*) AS n_events,
       list_sort(list(DISTINCT s.callsign) FILTER (WHERE s.callsign IS NOT NULL)) AS callsigns,
       list_sort(list(DISTINCT s.squawk) FILTER (WHERE s.squawk IS NOT NULL)) AS squawks,
       max(s.category) AS category,
       max(s.df) AS max_df,
       min(s.alt_baro_ft) AS min_alt_ft, max(s.alt_baro_ft) AS max_alt_ft,
       round(max(s.gs_kt)) AS max_gs_kt,
       round(min(s.range_km), 1) AS min_range_km, round(max(s.range_km), 1) AS max_range_km,
       round(avg(s.rssi_dbfs), 1) AS mean_rssi_dbfs, round(max(s.rssi_dbfs), 1) AS max_rssi_dbfs,
       min(s.nic) AS min_nic, min(s.nac_p) AS min_nac_p,
       max(s.emergency) AS max_emergency,
       count(s.lat) > 0 AS has_position,
       round(any_value(j.max_implied_speed_kt)) AS max_implied_speed_kt,
       min(s.event_id) AS first_event_id, max(s.event_id) AS last_event_id
FROM segmented s LEFT JOIN jumps j USING (icao, seg)
GROUP BY s.icao, s.seg;
"""

# Views exposed to model-written queries (the whitelist in query.py).
VIEWS = """
CREATE OR REPLACE VIEW emitters AS
SELECT icao, min(start_ts) AS first_seen, max(end_ts) AS last_seen, count(*) AS n_sightings,
       sum(n_events) AS n_events, list_distinct(flatten(list(callsigns))) AS callsigns, max(category) AS category
FROM sightings GROUP BY icao;

CREATE OR REPLACE VIEW hourly AS
SELECT date_trunc('hour', ts) AS hour, count(*) AS n_events, count(DISTINCT icao) AS n_aircraft,
       round(avg(rssi_dbfs), 1) AS mean_rssi_dbfs, min(nic) AS min_nic, min(nac_p) AS min_nac_p
FROM events GROUP BY 1;
"""


def connect(path: str, read_only: bool = False) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(path, read_only=read_only)
    if not read_only:
        con.execute(EVENTS)
        con.execute(SYSTEM)
    return con


def rebuild_derived(con: duckdb.DuckDBPyConnection) -> None:
    """Recompute sightings and views from events (cheap at this data size)."""
    con.execute(SIGHTINGS)
    con.execute(VIEWS)
