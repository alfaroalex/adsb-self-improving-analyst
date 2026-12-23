"""Verifier: mechanical checks that an answer is grounded in what the model was shown.

Citations: every ID the answer cites (in its list or inline as [S12]) must be
  among the IDs in the result rows, the observation's evidence, or the
  observation itself. "The ID exists somewhere in the database" is not enough:
  a real record can be cited for a false claim. An aggregate with no record IDs
  (a count, a per-hour table) is cited by its query label, [Q1]; its numbers
  are still checked against that query's rows below.
Numbers:   every number in the answer text must equal (within rounding) a number
  in the result rows, a row count, a number in the observation, or a number the
  question itself stated, a constant in the executed SQL (e.g. INTERVAL 24 HOUR),
  or the difference between two retrieved numbers ("2.2 dB stronger than the
  mean"). Differences are only allowed when the results hold at most 60 numbers,
  so a big result set cannot make almost any number "match" by coincidence.
  This is what stops invented counts and rates.
"""
import math
import re

from sia import query

ID_RE = re.compile(r"\b([SEOQ]\d+)\b")
# Numbers, but not parts of IDs (S12), times (21:13), dates (2026-12-21) or words like 7th.
NUM_RE = re.compile(r"(?<![\w:.\-])(-?\d+(?:\.\d+)?)(?![\w:]|-\d)")


def _numbers_in(value, out: set):
    if isinstance(value, bool) or value is None:
        return
    if isinstance(value, (int, float)):
        out.add(float(value))
    elif isinstance(value, (list, tuple)):
        for v in value:
            _numbers_in(v, out)
    elif isinstance(value, dict):
        for v in value.values():
            _numbers_in(v, out)
    elif isinstance(value, str):
        for m in NUM_RE.findall(value):
            out.add(float(m))


DASHES = dict.fromkeys(map(ord, "\u2010\u2011\u2012\u2013\u2014\u2212"), "-")
GROUPED = re.compile(r"(?<=\d)[,\u00a0\u202f\u2009 ](?=\d{3}\b)")   # 3,900 / 34 000 -> 3900 / 34000


def normalize(text: str) -> str:
    return GROUPED.sub("", text.translate(DASHES))


def _matches(x: float, allowed: set) -> bool:
    # Sign-insensitive: "17.8 dB weaker" legitimately restates -17.8 dBFS.
    x = abs(x)
    if x == 0:                      # "IQR 0", "0 aircraft": zero restates an absence, never a fabricated reading
        return True
    for a in map(abs, allowed):
        if not math.isfinite(a):    # a NaN in the results (stddev of one row) supports nothing
            continue
        if abs(x - a) <= max(0.051, 0.01 * abs(a)) or abs(x - round(a)) < 1e-9:
            return True
    return False


def check(answer: dict, results: list[dict], observation: dict | None, question_text: str) -> dict:
    text = normalize(answer["answer"])
    cited = set(answer.get("citations", [])) | set(ID_RE.findall(text))
    cited = {c.strip("[] ") for c in cited}

    allowed_ids = set()
    for i, r in enumerate(results, 1):
        if r["ok"]:
            allowed_ids |= query.cited_ids(r)
            if r["rows"]:                   # an aggregate (count, per-hour table) is cited as its query: [Q1]
                allowed_ids.add(f"Q{i}")
    if observation:
        allowed_ids |= set(observation["evidence"]) | {observation["obs_id"]}
    valid = cited & allowed_ids

    allowed_nums, retrieved = set(), set()
    for r in results:
        if r["ok"]:
            allowed_nums.add(float(len(r["rows"])))
            _numbers_in(r["rows"], retrieved)
            _numbers_in(r.get("sql", ""), allowed_nums)
    allowed_nums |= retrieved
    if len(retrieved) <= 60:
        vals = sorted(retrieved)
        allowed_nums |= {abs(a - b) for i, a in enumerate(vals) for b in vals[i + 1:]}
    if observation:
        _numbers_in(observation.get("features"), allowed_nums)
        _numbers_in(observation.get("summary"), allowed_nums)
    _numbers_in(question_text, allowed_nums)
    # Strip IDs before pulling numbers out of the answer prose.
    nums = [float(n) for n in NUM_RE.findall(ID_RE.sub("", text))]
    bad_nums = [n for n in nums if not _matches(n, allowed_nums)]

    n_ok = sum(r["ok"] for r in results)
    has_rows = any(r["ok"] and r["rows"] for r in results)
    citation_validity = len(valid) / len(cited) if cited else 0.0
    number_accuracy = 1 - len(bad_nums) / len(nums) if nums else 1.0
    grounded = (n_ok == len(results) and has_rows and bool(cited)
                and citation_validity == 1.0 and number_accuracy >= 0.8
                and answer["status"] != "not_answerable")
    # A correct "nothing matched" answer: every query ran, none returned rows, and the
    # answer makes no cited or numeric claims. Fine for a human's question; the analyst
    # loop does not reward it (otherwise it could learn to ask questions with no answer).
    empty_ok = n_ok == len(results) > 0 and not has_rows and not cited and not bad_nums
    return {
        "grounded": grounded, "empty_ok": empty_ok,
        "queries_ok": n_ok, "queries_total": len(results), "has_rows": has_rows,
        "citations": sorted(cited), "invalid_citations": sorted(cited - allowed_ids),
        "citation_validity": round(citation_validity, 3),
        "numbers": nums, "unsupported_numbers": bad_nums, "number_accuracy": round(number_accuracy, 3),
    }
