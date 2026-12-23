# Storage: events, sightings, and why DuckDB

**Code:** `sia/ingest.py`, `sia/db.py`, `sia/replay.py`

## What it does
`ingest` decodes every frame with pyModeS (callsign, position, altitude, velocity, squawk,
integrity) into one flat **`events`** row per message, with the raw hex kept for provenance.
From events, `db.rebuild_derived` computes:

| Table/view | One row per | Used for |
|---|---|---|
| `events` (cited `E<id>`) | decoded message | raw evidence |
| `sightings` (cited `S<id>`) | continuous track of one aircraft (5-min gap = new track) | what the model mostly reads |
| `emitters` | ICAO address | first/last seen → new emitters |
| `hourly` | hour | traffic baselines |

Sightings include an **implied speed** between consecutive positions (catches impossible jumps)
and the minimum **NIC/NACp** (GNSS integrity).

## Why DuckDB
The data is append-only, timestamped and small, and every question is an aggregation over time
windows: counts, rates, baselines, first-seen. That is exactly what an embedded columnar SQL
engine is for. One file per run, no server, Parquet read natively. The system's own question
embeddings sit in the same database (`FLOAT[]`, brute-force cosine): a few thousand vectors do
not justify a vector database. Semantic search over the *data* would be the wrong tool: "which
aircraft appeared in the last hour" is a filter, not a similarity.

## Replay (the time machine)
A run's database starts empty. `Replay.advance()` copies the next slice of events from the archive
and moves a `clock` table forward. Model-written SQL must use `(SELECT now FROM clock)`; `now()`
is rejected. So everything the system sees is the past relative to the replay clock. That is what
makes forecasts honest and runs reproducible. Replay is step-driven (as fast as the GPU allows).

## If asked
- *NIC from type code?* In ADS-B v2 the position message type code encodes the integrity
  category (TC 9 → NIC 11 … TC 18 → NIC 0), ignoring supplement bits. Good enough to see drops.
- *Why not Postgres?* Single writer, analytic queries, one portable file per run. Postgres would
  pay off with concurrent writers or a multi-user service.
- *Privacy?* No owner-registry joins; ICAO address and callsign only. Receiver position lives in
  the git-ignored `config.local.yaml`.
