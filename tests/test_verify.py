from sia import verify

RESULTS = [{"ok": True, "columns": ["sighting_id", "icao", "n_events", "mean_rssi_dbfs"],
            "rows": [[12, "abc123", 340, -18.4], [13, "def456", 25, -22.1]], "truncated": False}]
OBS = {"obs_id": "O3", "summary": "New emitter abc123", "features": {"z": 4.2}, "evidence": ["S12", "E900"]}


def ans(text, cites, status="answered"):
    return {"answer": text, "citations": cites, "status": status, "hypothesis": "supported"}


def test_grounded_answer():
    v = verify.check(ans("abc123 sent 340 messages at -18.4 dBFS [S12], far more than def456 (25) [S13].", ["S12"]),
                     RESULTS, OBS, "q")
    assert v["grounded"] and v["citation_validity"] == 1.0 and v["number_accuracy"] == 1.0


def test_citation_not_in_results_fails():
    v = verify.check(ans("Seen 340 times [S99].", ["S99"]), RESULTS, OBS, "q")
    assert not v["grounded"] and v["invalid_citations"] == ["S99"]


def test_invented_number_fails():
    v = verify.check(ans("abc123 sent 340 messages, 72% of all traffic [S12].", ["S12"]), RESULTS, OBS, "q")
    assert v["unsupported_numbers"] == [72.0] and not v["grounded"]


def test_numbers_from_question_and_rowcount_allowed():
    v = verify.check(ans("In the last 30 minutes, 2 aircraft were seen [S12][S13].", []), RESULTS, OBS,
                     "How many aircraft in the last 30 minutes?")
    assert v["grounded"], v


def test_times_and_ids_are_not_numbers():
    v = verify.check(ans("First seen at 21:13 on 2026-12-21 [S12] [E900].", []), RESULTS, OBS, "q")
    assert v["numbers"] == [] and v["grounded"]


def test_grouped_digits_and_unicode_minus():
    results = [{"ok": True, "columns": ["sighting_id", "alt"], "rows": [[12, 3900], [13, -17.8]], "truncated": False}]
    v = verify.check(ans("Held 3,900 ft and 3\u202f900 ft at \u201117.8 dBFS [S12].", []), results, None, "q")
    assert v["unsupported_numbers"] == [] and v["grounded"], v


def test_not_answerable_is_not_grounded():
    v = verify.check(ans("Cannot tell from 340 rows [S12].", [], status="not_answerable"), RESULTS, OBS, "q")
    assert not v["grounded"]


def test_differences_and_sql_constants_allowed():
    results = [{"ok": True, "sql": "SELECT ... INTERVAL '24' HOUR", "columns": ["sighting_id", "rssi", "avg"],
                "rows": [[14, -16.5, -18.725]], "truncated": False}]
    v = verify.check(ans("Over 24 h it was 2.2 dB stronger than the mean [S14].", []), results, None, "q")
    assert v["unsupported_numbers"] == [] and v["grounded"], v


AGG = [{"ok": True, "columns": ["hour", "n_aircraft"], "rows": [["21:00", 38], ["22:00", 44]], "truncated": False},
       {"ok": True, "columns": ["n"], "rows": [], "truncated": False}]


def test_aggregate_cited_by_query_label():
    v = verify.check(ans("44 aircraft at 22:00 vs 38 at 21:00 [Q1].", []), AGG, None, "q")
    assert v["grounded"] and v["citations"] == ["Q1"]


def test_query_label_needs_rows_and_numbers_still_checked():
    assert verify.check(ans("Nothing [Q2].", []), AGG, None, "q")["invalid_citations"] == ["Q2"]
    assert verify.check(ans("Q3 is not a query [Q3].", []), AGG, None, "q")["invalid_citations"] == ["Q3"]
    assert not verify.check(ans("51 aircraft at 22:00 [Q1].", []), AGG, None, "q")["grounded"]
