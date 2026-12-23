"""Detectors: plain SQL + arithmetic that turn the data into structured observations.

The model never decides what is unusual; these do. Each detector looks at
what changed since the previous tick (`since`) against the history before it,
and returns observations with a score (higher = more unusual) and the record
IDs that support it. The question generator then picks the top-scoring ones.

  new_emitter     an ICAO address seen for the first time (scored by how odd it is)
  rate_change     aircraft count in the last 30 min vs the trailing 3 h (Poisson z-score)
  peer_outlier    a sighting unlike others in its category (robust z-score)
  integrity_drop  NIC/NACp below normal, several aircraft at once suggests GNSS interference
  kinematic       position jumps faster than the aircraft could fly
  emergency       squawk 7500/7600/7700 or an emergency status
"""
import json
import math
from datetime import datetime

import duckdb

SPECIAL_SQUAWKS = {"7500": "hijack", "7600": "radio failure", "7700": "general emergency"}


def obs(detector, subject, score, summary, features, evidence):
    return {"detector": detector, "subject": subject, "score": round(float(score), 2),
            "summary": summary, "features": features, "evidence": evidence}


def new_emitter(con, since, now):
    """First sightings of an address. Every aircraft is new once, so the score
    rewards what makes one interesting: no callsign, rare category, non-transponder
    (DF18), a US military address block (AE0000-AFFFFF), or very low altitude."""
    rows = con.execute("""
        SELECT s.sighting_id, s.icao, s.callsigns, s.category, s.max_df, s.min_alt_ft, s.mean_rssi_dbfs, s.first_event_id
        FROM sightings s JOIN emitters e USING (icao)
        WHERE e.first_seen > ? AND e.first_seen <= ? AND s.start_ts = e.first_seen""", [since, now]).fetchall()
    common = {r[0] for r in con.execute(
        "SELECT category FROM emitters WHERE category IS NOT NULL GROUP BY 1 HAVING count(*) >= 3").fetchall()}
    out = []
    for sid, icao, calls, cat, df, min_alt, rssi, eid in rows:
        reasons = []
        if not calls:
            reasons.append("no callsign")
        if cat and cat not in common:
            reasons.append(f"rare category {cat}")
        if df == 18:
            reasons.append("non-transponder (DF18)")
        if "ae0000" <= icao <= "afffff":
            reasons.append("US military address block")
        if min_alt is not None and min_alt < 2000:
            reasons.append(f"low altitude {min_alt} ft")
        score = 1.0 + 1.5 * len(reasons)
        out.append(obs("new_emitter", icao, score,
                       f"New emitter {icao}" + (f" ({', '.join(reasons)})" if reasons else ""),
                       {"callsigns": calls, "category": cat, "reasons": reasons, "min_alt_ft": min_alt,
                        "mean_rssi_dbfs": rssi}, [f"S{sid}", f"E{eid}"]))
    return out


def rate_change(con, since, now):
    """Distinct aircraft in the last 30 min vs the mean of the six 30-min windows before it."""
    rows = con.execute("""
        WITH w AS (
            SELECT floor((epoch(?::TIMESTAMPTZ) - epoch(ts)) / 1800)::INT AS k, count(DISTINCT icao) AS n
            FROM events WHERE ts > ?::TIMESTAMPTZ - INTERVAL 210 MINUTE GROUP BY 1)
        SELECT k, n FROM w WHERE k BETWEEN 0 AND 6 ORDER BY k""", [now, now]).fetchall()
    counts = dict(rows)
    history = [counts.get(k, 0) for k in range(1, 7)]
    if len(rows) < 7 or sum(history) == 0:            # need 3.5 h of data for a baseline
        return []
    x, mu = counts.get(0, 0), sum(history) / len(history)
    z = (x - mu) / math.sqrt(max(mu, 1.0))
    if abs(z) < 2.0:
        return []
    direction = "above" if z > 0 else "below"
    return [obs("rate_change", "all", abs(z),
                f"{x} aircraft in the last 30 min, {direction} the trailing 3 h mean of {mu:.1f} (z={z:+.1f})",
                {"current": x, "baseline_mean": round(mu, 2), "baseline": history, "z": round(z, 2)}, [])]


def _robust_z(values):
    med = sorted(values)[len(values) // 2]
    mad = sorted(abs(v - med) for v in values)[len(values) // 2] or 1e-9
    return [(v - med) / (1.4826 * mad) for v in values], med


def peer_outlier(con, since, now):
    """Within each category, compare recent sightings on message rate and, if the
    receiver position is known, signal strength vs distance. Robust z > 3.5 flags it."""
    rows = con.execute("""
        SELECT sighting_id, icao, category, n_events / greatest(duration_s, 1) AS msg_rate,
               CASE WHEN min_range_km IS NOT NULL      -- greatest() skips NULLs, so guard it
                    THEN mean_rssi_dbfs + 20 * log10(greatest(min_range_km, 1)) END AS rssi_range_resid, end_ts
        FROM sightings WHERE category IS NOT NULL AND duration_s >= 60""").fetchall()
    out = []
    for feature, col in (("message rate (msgs/s)", 3), ("signal strength vs distance", 4)):
        by_cat = {}
        for r in rows:
            if r[col] is not None:
                by_cat.setdefault(r[2], []).append(r)
        for cat, rs in by_cat.items():
            if len(rs) < 8:                            # need peers to compare against
                continue
            zs, med = _robust_z([r[col] for r in rs])
            for r, z in zip(rs, zs):
                if abs(z) >= 3.5 and since < r[5] <= now:
                    out.append(obs("peer_outlier", r[1], abs(z),
                                   f"{r[1]} {feature} {r[col]:.2f} vs {cat} peer median {med:.2f} (robust z={z:+.1f})",
                                   {"feature": feature, "value": round(r[col], 3), "peer_median": round(med, 3),
                                    "category": cat, "n_peers": len(rs), "z": round(z, 2)}, [f"S{r[0]}"]))
    return out


def integrity_drop(con, since, now):
    """Positions with NIC < 7 or NACp < 8 in this tick. One aircraft = an avionics
    quirk; several at once = a possible GNSS interference event."""
    rows = con.execute("""
        SELECT icao, min(nic), min(nac_p), min(event_id), count(*)
        FROM events WHERE ts > ? AND ts <= ? AND (nic < 7 OR nac_p < 8) GROUP BY icao""", [since, now]).fetchall()
    total = con.execute("SELECT count(DISTINCT icao) FROM events WHERE ts > ? AND ts <= ? AND (nic IS NOT NULL OR nac_p IS NOT NULL)",
                        [since, now]).fetchone()[0]
    if not rows:
        return []
    n = len(rows)
    score = 2.0 + 2.0 * (n - 1) + (3.0 if total and n / total >= 0.3 else 0.0)
    return [obs("integrity_drop", "all" if n > 1 else rows[0][0], score,
                f"{n} of {total} aircraft reported degraded GNSS integrity (NIC<7 or NACp<8)",
                {"aircraft": [{"icao": r[0], "min_nic": r[1], "min_nac_p": r[2], "n_events": r[4]} for r in rows],
                 "n_affected": n, "n_reporting": total}, [f"E{r[3]}" for r in rows])]


def kinematic(con, since, now):
    rows = con.execute("""
        SELECT sighting_id, icao, max_implied_speed_kt, max_gs_kt FROM sightings
        WHERE end_ts > ? AND end_ts <= ? AND max_implied_speed_kt > greatest(1.5 * coalesce(max_gs_kt, 0) + 150, 700)""",
                       [since, now]).fetchall()
    return [obs("kinematic", r[1], min(r[2] / 300.0, 10.0),
                f"{r[1]} position jumped at an implied {r[2]:.0f} kt (reported ground speed {r[3]} kt)",
                {"implied_speed_kt": r[2], "max_gs_kt": r[3]}, [f"S{r[0]}"]) for r in rows]


def emergency(con, since, now):
    rows = con.execute("""
        SELECT icao, squawk, emergency, min(event_id) FROM events WHERE ts > ? AND ts <= ?
        AND (squawk IN ('7500','7600','7700') OR emergency > 0) GROUP BY 1, 2, 3""", [since, now]).fetchall()
    return [obs("emergency", r[0], 8.0,
                f"{r[0]} squawking {r[1]} ({SPECIAL_SQUAWKS.get(r[1], 'emergency status ' + str(r[2]))})",
                {"squawk": r[1], "emergency_state": r[2]}, [f"E{r[3]}"]) for r in rows]


DETECTORS = [new_emitter, rate_change, peer_outlier, integrity_drop, kinematic, emergency]


def run_all(con: duckdb.DuckDBPyConnection, since: datetime, now: datetime, cooldown_min: int = 60) -> list[dict]:
    """Run every detector, drop repeats of the same (detector, subject) within the
    cooldown, store the rest in `observations`, and return them best first."""
    found = []
    for det in DETECTORS:
        found += det(con, since, now)
    recent = {(d, s) for d, s in con.execute(
        "SELECT detector, subject FROM observations WHERE detected_at > ?::TIMESTAMPTZ - to_minutes(?)",
        [now, cooldown_min]).fetchall()}
    fresh = [o for o in found if (o["detector"], o["subject"]) not in recent]
    n0 = con.execute("SELECT count(*) FROM observations").fetchone()[0]
    for i, o in enumerate(fresh, start=n0 + 1):
        o["obs_id"], o["detected_at"] = f"O{i}", now
        con.execute("INSERT INTO observations VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    [o["obs_id"], now, o["detector"], o["subject"], o["score"], o["summary"],
                     json.dumps(o["features"], default=str), o["evidence"]])
    return sorted(fresh, key=lambda o: -o["score"])
