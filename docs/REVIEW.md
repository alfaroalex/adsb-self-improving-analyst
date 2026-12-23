# Code review guide

About 2,600 lines in `sia/` (the system), `eval/` (the experiment) and `bench/` (model choice).
Read in this order: it follows one question from radio signal to score. Times are a budget for a
first pass. Line numbers are where the function starts.

## 1. Data in (20 min)
| File | Lines | Read | What to check |
|---|---|---|---|
| `sia/demod.py` | 116 | `find_preambles` :54, `bits_at` :82, `demodulate` :89 | Pulse-position decoding: each bit compares two half-microsecond chips; CRC-24 (`crc_remainder` :34) rejects bad frames |
| `sia/capture.py` | 259 | `BladeRF` :48, `merge_channels` :108, `main` :174 | ctypes calls into libbladeRF, receive only (no TX call exists); both ports share a clock, so one frame heard twice is merged within 20 µs, keeping per-port RSSI |
| `sia/ingest.py` | 92 | `to_row` :44, `main` :58 | pyModeS decodes; one flat `events` row per frame, raw hex kept for provenance; the archive is rebuilt from Parquet, never edited |
| `sia/db.py` | 154 | schema at the top, `rebuild_derived` :151 | `events` → `sightings` (`S` IDs), `emitters` (`E` IDs), `observations` (`O` IDs). Those IDs are what answers cite |
| `sia/replay.py` | 50 | `Replay.advance` :30 | The clock only moves forward; everything after "now" stays in an attached archive the SQL gate blocks, so the model cannot see the future |

## 2. Noticing (10 min)
`sia/detectors.py` (170): six plain-SQL rules, no model. `new_emitter` :29, `rate_change` :60
(Poisson z), `peer_outlier` :87 (median/MAD robust z; signal vs distance only for sightings with a
range), `integrity_drop` :114, `kinematic` :132, `emergency` :142. `run_all` :154 suppresses
repeats of the same detector and subject for 60 minutes. Deterministic: every arm of the
experiment sees exactly the same observations.

## 3. One question, end to end (30 min). The core.
Start at `sia/loop.py` `ask_one` :25 and follow its calls:
1. `Evolver.pick` (`sia/evolve.py` :130): Thompson sampling chooses a strategy.
2. `questioner.generate` (`sia/questioner.py` :76): the model returns JSON (question, hypothesis,
   1–3 SQL, optional forecast), forced by a JSON-schema grammar in `llm.chat_json` (`sia/llm.py` :38).
3. `memory.novelty` (`sia/memory.py` :22): embedding similarity to earlier questions; ≥ 0.92 is a
   duplicate and stops here with reward 0.
4. `answerer.run_queries` (`sia/answerer.py` :37) → `query.validate` (`sia/query.py` :50): sqlglot
   parse, one SELECT, whitelisted tables, ≤ 50 rows, 10 s timeout. One repair try on error.
5. `answerer.answer` :89: the model sees only the rows, labelled `Query Q1…`, with IDs shown.
6. `verify.check` (`sia/verify.py` :64): every citation must be in the rows shown (or `[Q1]` for an
   aggregate that returned rows); ≥ 80% of numbers must match retrieved values. Grounded = all of
   that plus all queries ran and returned rows.
7. `scoring.reward` (`sia/scoring.py` :33): `0` if not grounded, else
   `0.5 + 0.3·novelty + 0.2·depth`, depth = (queries that ran + tables used + forecast) / 7.
8. `Evolver.update` :139 and `offer_example` :148: the score feeds the bandit and the example bank.

**Principle to check everywhere: the model proposes, code verifies.** Nothing the model says is
scored until code has checked it against rows.

## 4. Learning (25 min)
`sia/evolve.py` (234). Module docstring first: it lists every guard and why it exists.
- `pick` :130 / `usable` :123: frozen states only use strategies with ≥ 5 uses (round 2's bug).
- `reflect` :166: every 25 questions the model reviews recent results, writes lessons, may add up to
  two strategies and retire one. New strategies must be plain language (`SQL_RE`: round 1's bug),
  and start at the pool's average (`pool_mean` :212), not an optimistic prior.
- `probation` :219: an invented strategy that is below the best seed strategy after 5 uses is removed.
- Known gap (`docs/06-evolution.md`, replication): nothing stops reflection retiring a **seed**
  strategy on thin evidence. That is what sank learner B.

## 5. Proof (20 min)
- `eval/experiment.py` (155): docstring explains the three windows (evolve, validation, held-out
  test). `select_generation` :96 picks the generation on validation, never on test. `run_all` :52
  spreads runs across servers; results do not depend on which server ran a job.
- `eval/judge.py` (53): a different model (Qwen) scores questions 1–5, blind to the arm; never fed
  back into learning.
- `eval/report.py` (303): builds `runs/report/report.html` from the logs. No numbers are typed in
  by hand.
- `bench/bakeoff.py` (179): the model choice, 5 models × 75 cases.

## 6. Human questions (5 min)
`sia/ask.py` `ask` :36: the same query → answer → verify path for a typed question, printed with
citations. A verified "nothing matched" is accepted here (not in the loop, where it would be the
cheapest way to score).

## Where each headline number comes from
| Claim | Source |
|---|---|
| Bake-off table | `bench/bakeoff_table.json`, made by `python -m bench.bakeoff --table` |
| Rounds 1–3 | `runs/v1/`, `runs/v2/`, `runs/eval_*/questions.jsonl` → `eval/report.py` |
| Replication (learners A, B, C) | `runs/eval_fresh_*`, `runs/eval_b_*`, `runs/eval_c_*` |
| Judge scores | `judge.jsonl` in each run directory |

`runs/` and `data/` stay local (git-ignored): they hold aircraft positions that could locate the receiver.

## Tests
`python -m pytest -q tests` (32): demodulator on synthetic signals, capture channel merge, SQL gate,
verifier (citations, numbers, `[Q1]`), evolution guards.
