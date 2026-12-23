# Detectors: code decides what is unusual

**Code:** `sia/detectors.py`

Each replay step, six detectors compare what just arrived against history and emit
**observations** (`O<n>`) with a score and supporting record IDs. Repeats of the same
(detector, subject) within 60 minutes are suppressed. The loop asks about the top-scored ones.

| Detector | What it is meant to catch | Rule |
|---|---|---|
| `new_emitter` | new emitter | first sighting of an ICAO address; score rises for no callsign, rare category, DF18 (non-transponder), US military address block (AE0000–AFFFFF), altitude < 2000 ft |
| `rate_change` | change in activity at a time | distinct aircraft in last 30 min vs trailing six 30-min windows, Poisson z ≥ 2 |
| `peer_outlier` | device unlike its peers | robust z ≥ 3.5 (median/MAD) within an emitter category, on message rate and on signal strength vs distance |
| `integrity_drop` | EW: GNSS interference | NIC < 7 or NACp < 8; several aircraft at once scores much higher |
| `kinematic` | EW: spoofing / bad data | implied speed between positions > max(1.5 × ground speed + 150, 700) kt |
| `emergency` | — | squawk 7500/7600/7700 or emergency status |

## Why code, not the model
Detection must be repeatable, cheap and explainable. A model deciding "is this unusual" would give
different answers run to run and could not be audited. The model's job starts after detection.

## If asked
- *Every aircraft is new once?* Yes, so the score rewards what makes a new emitter interesting, and
  the loop skips a 45-minute warm-up before asking anything.
- *Robust z?* Median and MAD instead of mean and SD, so one wild value does not hide itself by
  inflating the spread.
- *Why integrity is the EW angle:* when GNSS is jammed, aircraft report it through NIC/NACp in
  their own broadcasts. Several aircraft degrading together is how public GPS-interference maps
  are built.
