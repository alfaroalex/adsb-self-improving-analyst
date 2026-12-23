"""Decode recorded frames into the `events` table of the archive database.

Run:  python -m sia.ingest        (re-reads all of data/frames, rebuilds data/archive.duckdb)

pyModeS does the field decoding (its PipeDecoder also pairs even/odd CPR
position frames per aircraft). Our code only maps its output onto one flat row
per message, adds integrity (NIC) from the type code, and the range from the
receiver if its position is configured.
"""
import math
from pathlib import Path

import duckdb
import pyModeS as pms

from sia import config, db

ARCHIVE = config.ROOT / "data" / "archive.duckdb"

# ADS-B version 2: for airborne position messages the type code itself encodes
# the navigation integrity category (ignoring the supplement bits). Lower NIC
# means a larger containment radius, i.e. the aircraft trusts its GNSS less.
NIC_BY_TC = {9: 11, 10: 10, 11: 8, 12: 7, 13: 6, 14: 5, 15: 4, 16: 2, 17: 1, 18: 0, 20: 11, 21: 10, 22: 0}


def msg_type(tc):
    if tc is None:
        return None
    if 1 <= tc <= 4:
        return "ident"
    if 5 <= tc <= 8:
        return "surface_pos"
    if 9 <= tc <= 18 or 20 <= tc <= 22:
        return "airborne_pos"
    return {19: "velocity", 28: "status", 29: "target_state", 31: "op_status"}.get(tc, "other")


def haversine_km(lat1, lon1, lat2, lon2):
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2
    return 2 * 6371.0 * math.asin(math.sqrt(a))


def to_row(event_id, ts, hexmsg, rssi, rssi_rx1, rssi_rx2, d, rx):
    tc = d.get("typecode")
    lat, lon = d.get("latitude"), d.get("longitude")
    category = None
    if tc in (1, 2, 3, 4) and d.get("category") is not None:
        category = f"{'?DCBA'[tc]}{d['category']}"
    rng = round(haversine_km(rx[0], rx[1], lat, lon), 1) if rx and lat is not None else None
    return (event_id, ts, d["icao"].lower(), d.get("df"), tc, msg_type(tc),
            (d.get("callsign") or "").strip("_ ") or None, category, lat, lon,
            d.get("altitude"), d.get("geo_minus_baro"), d.get("groundspeed"), d.get("track"),
            d.get("vertical_rate"), d.get("squawk"), d.get("emergency_state"),
            NIC_BY_TC.get(tc), d.get("nac_p"), d.get("sil"), rssi, rssi_rx1, rssi_rx2, rng, hexmsg)


def main():
    cfg = config.load()
    rx = (cfg["receiver"]["lat"], cfg["receiver"]["lon"]) if cfg["receiver"]["lat"] is not None else None
    frames = sorted(Path(config.ROOT / cfg["capture"]["out_dir"]).glob("*/*.parquet"))
    glob = str(config.ROOT / cfg["capture"]["out_dir"] / "*" / "*.parquet")
    # union_by_name: files from before the second antenna have no rssi_rx1/rssi_rx2 columns.
    # Those were recorded on RX1 alone, so their rssi_dbfs is the RX1 reading.
    cols = {r[0] for r in duckdb.sql(f"DESCRIBE SELECT * FROM read_parquet('{glob}', union_by_name=true)").fetchall()}
    rx1 = "rssi_rx1" if "rssi_rx1" in cols else "NULL"
    rx2 = "rssi_rx2" if "rssi_rx2" in cols else "NULL"
    raw = duckdb.sql(f"""SELECT ts, hex, rssi_dbfs,
                            CASE WHEN {rx1} IS NULL AND {rx2} IS NULL THEN rssi_dbfs ELSE {rx1} END, {rx2}
                         FROM read_parquet('{glob}', union_by_name=true) ORDER BY ts""").fetchall()

    decoder = pms.PipeDecoder()
    rows = []
    for ts, hexmsg, rssi, rssi_rx1, rssi_rx2 in raw:
        d = decoder.decode(hexmsg, timestamp=ts.timestamp())
        if not d.get("crc_valid") or d.get("icao") is None:
            continue
        rows.append(to_row(len(rows) + 1, ts, hexmsg, rssi, rssi_rx1, rssi_rx2, d, rx))

    ARCHIVE.unlink(missing_ok=True)
    con = db.connect(str(ARCHIVE))
    con.executemany(f"INSERT INTO events VALUES ({', '.join(['?'] * 25)})", rows)
    db.rebuild_derived(con)
    n_ac, n_s = con.execute("SELECT count(DISTINCT icao), (SELECT count(*) FROM sightings) FROM events").fetchone()
    span = con.execute("SELECT min(ts), max(ts) FROM events").fetchone()
    print(f"{len(frames)} files, {len(raw)} frames -> {len(rows)} events, {n_ac} aircraft, {n_s} sightings, "
          f"{span[0]} .. {span[1]}")
    con.close()


if __name__ == "__main__":
    main()
