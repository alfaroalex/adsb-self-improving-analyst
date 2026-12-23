"""Human Q&A: ask a question in plain English, get an answer that cites records.

Run:  python -m sia.ask "Which aircraft appeared for the first time in the last hour?"
      python -m sia.ask                      (interactive; empty line to quit)
      python -m sia.ask --db runs/evolve1/sia.duckdb "..."   (ask against a run's database)

Same pipeline as the system's own questions: the model writes SQL, code runs and
gates it, the model answers from the rows, the verifier checks every citation
and number. By default it reads the full archive with "now" = the last frame.
"""
import argparse

import duckdb

from sia import answerer, db, ingest, llm, questioner, verify

PLAN_SCHEMA = {
    "type": "object",
    "properties": {"queries": questioner.QUESTION_SCHEMA["properties"]["queries"]},
    "required": ["queries"], "additionalProperties": False,
}


def open_db(path: str | None) -> duckdb.DuckDBPyConnection:
    if path:
        return duckdb.connect(path, read_only=True)
    con = db.connect(":memory:")                     # scratch copy of the archive
    con.execute(f"ATTACH '{ingest.ARCHIVE}' AS arc (READ_ONLY)")
    con.execute("INSERT INTO events SELECT * FROM arc.events")
    con.execute("DETACH arc")
    db.rebuild_derived(con)
    con.execute("CREATE OR REPLACE TABLE clock AS SELECT max(ts) AS now FROM events")
    return con


def ask(con, text: str) -> dict:
    now = con.execute("SELECT now FROM clock").fetchone()[0]
    plan = llm.chat_json(questioner.SYSTEM, f"Current replay time: {now}\nA human analyst asks: {text}\n"
                                            "Write 1-3 SQL queries that answer it.", PLAN_SCHEMA, 0.1)["data"]
    results = answerer.run_queries(con, plan["queries"])
    ans = answerer.answer({"question": text}, None, results)
    return {"results": results, "answer": ans, "verify": verify.check(ans, results, None, text)}


def show(out: dict):
    for r in out["results"]:
        print(f"  SQL: {r['sql']}" + ("" if r["ok"] else f"\n  ERROR: {r['error']}"))
    v = out["verify"]
    print(f"\n{out['answer']['answer']}\n")
    tag = "VERIFIED" if v["grounded"] else "VERIFIED: no matching records" if v["empty_ok"] else "NOT VERIFIED"
    print(f"  [{tag}] citations valid {v['citation_validity']:.0%}, "
          f"numbers supported {v['number_accuracy']:.0%}"
          + (f", invalid citations {v['invalid_citations']}" if v["invalid_citations"] else "")
          + (f", unsupported numbers {v['unsupported_numbers']}" if v["unsupported_numbers"] else ""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="?")
    ap.add_argument("--db", help="a run's sia.duckdb (default: the full archive)")
    args = ap.parse_args()
    con = open_db(args.db)
    if args.question:
        show(ask(con, args.question))
        return
    while (q := input("\nask> ").strip()):
        show(ask(con, q))


if __name__ == "__main__":
    main()
