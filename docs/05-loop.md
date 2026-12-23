# The analyst loop: ask, answer, verify

**Code:** `sia/questioner.py`, `sia/query.py`, `sia/answerer.py`, `sia/verify.py`, `sia/watch.py`, `sia/loop.py`, `sia/ask.py`

Principle: **the model proposes, code verifies.**

1. **Question (model).** Given one observation, one strategy, lessons, the best past questions and
   what was already asked about this subject, it returns JSON: question, hypothesis, 1–3 SQL
   queries, expected evidence, and optionally a forecast.
2. **Duplicate check (code).** The question is embedded; if it is ≥ 0.92 similar to an earlier
   one it is logged as a duplicate and not answered.
3. **Query (code).** Each SQL passes the gate (`query.py`): parsed by sqlglot, one SELECT,
   whitelisted tables only (this blocks `read_csv`, system tables, and `arc.events`, the attached
   archive that holds the future), no wall-clock functions, ≤ 50 rows, 10 s timeout. A failing
   query gets one repair attempt with the error message.
4. **Answer (model).** It sees only the rows (IDs shown as `S12`/`E4051`) and writes ≤ 120 words
   citing them.
5. **Verify (code).** Every cited ID must be in the rows it was shown or the observation's evidence.
   A result with no record IDs (a count, an average) is cited by its query label, `[Q1]`, allowed
   only if that query ran and returned rows.
   Every number must match a retrieved value, a row count, an SQL constant, or a difference of two
   retrieved values. *Grounded* = all queries ran, rows came back, ≥ 1 citation, 100% valid
   citations, ≥ 80% supported numbers, and the answer does not say it could not answer.
6. **Watch list (code).** A forecast (query returning one number, condition, horizon 10–180 min,
   probability) is stored and re-checked when replay passes its deadline. Brier score =
   (probability − outcome)².

**Human Q&A** (`python -m sia.ask "..."`) runs steps 3–5 for a typed question.

## If asked
- *Why not a fixed query DSL?* Raw SQL behind a strict gate was faster to build and the bake-off
  measures how often it is valid; the repair step and the reward pressure handle the rest.
- *Can the verifier be fooled?* It checks provenance and numbers, not interpretation: a valid
  citation can support a weak conclusion. That is what the blind judge is for (`eval/judge.py`).
- *Why "grounded" requires rows?* Otherwise the cheapest high-reward move is asking questions
  whose answer is "nothing found". Human questions accept a verified empty result.
