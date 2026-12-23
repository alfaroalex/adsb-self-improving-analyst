"""Model bake-off: run the same fixed cases against whichever model the server has loaded.

  python -m bench.bakeoff --build          freeze cases from the recording (once)
  python -m bench.bakeoff --label NAME     run every case against the model on :8080
  python -m bench.bakeoff --table          compare all labels run so far

A case is one detector observation + one seed strategy (round robin), asked
against a database replayed up to a fixed time, plus a few human questions.
Every model sees identical inputs, so the differences are the model's.

Measured per model: JSON validity, SQL validity (first try and after one
repair), grounded rate, citation validity, number accuracy, seconds per
question, generation tokens/s and peak GPU memory.
"""
import argparse
import json
import statistics
import subprocess
import time
from datetime import timedelta

from sia import answerer, ask, config, db, detectors, ingest, llm, questioner, replay, verify
from sia.evolve import SEED_STRATEGIES

DIR = config.ROOT / "bench"
CASES = DIR / "cases.jsonl"
DBFILE = config.ROOT / "data" / "bench.duckdb"
HUMAN = [
    "Which aircraft appeared for the first time in the last hour?",
    "Which aircraft had the strongest average signal today, and what were their callsigns?",
    "How many distinct aircraft were seen in each hour of the recording?",
    "Did any aircraft report degraded GNSS integrity (low NIC or NACp)? Which ones and when?",
    "Which aircraft flew lowest, and at what altitude?",
]


def build(at: float, n: int):
    """Replay the archive to fraction `at` of the recording, collect observations, freeze cases."""
    t0, t1 = replay.archive_span(str(ingest.ARCHIVE))
    end = t0 + (t1 - t0) * at
    DBFILE.unlink(missing_ok=True)
    con = db.connect(str(DBFILE))
    rp = replay.Replay(con, str(ingest.ARCHIVE), t0, end)
    rp.advance(timedelta(minutes=45))
    detectors.run_all(con, t0, rp.now)
    pool = []
    while not rp.done:
        since = rp.now
        rp.advance(timedelta(minutes=10))
        pool += detectors.run_all(con, since, rp.now)
    con.execute("DETACH arc")
    con.close()
    # Prefer variety: round-robin across detectors, strongest first within each.
    by_det = {}
    for o in sorted(pool, key=lambda o: -o["score"]):
        by_det.setdefault(o["detector"], []).append(o)
    picked = []
    while len(picked) < n and any(by_det.values()):
        for det in list(by_det):
            if by_det[det] and len(picked) < n:
                picked.append(by_det[det].pop(0))
    strategies = list(SEED_STRATEGIES)
    with open(CASES, "w", encoding="utf-8") as f:
        for i, o in enumerate(picked):
            f.write(json.dumps({"case": i, "kind": "observation", "now": str(end), "observation": o,
                                "strategy": strategies[i % len(strategies)]}, default=str) + "\n")
        for j, q in enumerate(HUMAN):
            f.write(json.dumps({"case": len(picked) + j, "kind": "human", "now": str(end), "question": q}) + "\n")
    print(f"{len(picked)} observation cases ({ {d: sum(p['detector'] == d for p in picked) for d in by_det} }) "
          f"+ {len(HUMAN)} human questions, database at {end}")


def gpu_mem_mb() -> int:
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True)
    return int(out.stdout.split()[0]) if out.returncode == 0 else -1


def run(label: str):
    import duckdb
    con = duckdb.connect(str(DBFILE), read_only=True)
    cases = [json.loads(line) for line in open(CASES, encoding="utf-8")]
    out = open(DIR / f"results_{label}.jsonl", "w", encoding="utf-8")
    peak = 0
    for c in cases:
        rec = {"case": c["case"], "kind": c["kind"], "label": label, "model": llm.model_name()}
        t = time.time()
        try:
            if c["kind"] == "observation":
                s = {"name": c["strategy"], "instruction": SEED_STRATEGIES[c["strategy"]]}
                q = questioner.generate(c["observation"], s, [], [], [], c["now"], 0.3)
                first = [_try(con, x["sql"]) for x in q["queries"]]
                results = answerer.run_queries(con, q["queries"])
                ans = answerer.answer(q, c["observation"], results)
                v = verify.check(ans, results, c["observation"], q["question"])
                rec.update(question=q["question"], json_ok=True,
                           tokens_per_s=q["_llm"].get("tokens_per_s"))
            else:
                r = ask.ask(con, c["question"])
                results, v, ans = r["results"], r["verify"], r["answer"]
                first = [not x["repaired"] for x in results]
                rec.update(question=c["question"], json_ok=True)
            rec.update(sql_first_try=sum(first) / len(first), sql_after_repair=v["queries_ok"] / max(v["queries_total"], 1),
                       grounded=v["grounded"] or (c["kind"] == "human" and v["empty_ok"]), citation_validity=v["citation_validity"],
                       number_accuracy=v["number_accuracy"], answer=ans["answer"])
        except Exception as e:  # noqa: BLE001  (a crash or invalid output counts against the model)
            rec.update(json_ok=False, error=str(e)[:300], grounded=False, sql_first_try=0, sql_after_repair=0,
                       citation_validity=0, number_accuracy=0)
        rec["seconds"] = round(time.time() - t, 1)
        peak = max(peak, gpu_mem_mb())
        out.write(json.dumps(rec, default=str) + "\n")
        out.flush()
        print(f"case {c['case']:2d} {c['kind']:11} grounded={rec['grounded']!s:5} {rec['seconds']:5.1f}s  "
              f"{rec.get('question', rec.get('error', ''))[:80]}", flush=True)
    speed = _measure_speed()
    (DIR / f"summary_{label}.json").write_text(json.dumps({"label": label, "model": llm.model_name(),
                                                           "peak_gpu_mb": peak, **speed}, indent=1))
    print(f"peak GPU memory {peak} MB, {speed}")


def _try(con, sql):
    from sia import query
    try:
        query.run(con, sql)
        return True
    except query.QueryError:
        return False


def _measure_speed() -> dict:
    """Same fixed prompt for every model: generation and prompt-processing speed."""
    prompt = "Explain in about 200 words how ADS-B position reports are encoded and why CPR needs two frames."
    schema = {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"],
              "additionalProperties": False}
    tps, pps = [], []
    for _ in range(3):
        t = llm.chat_json("You are concise.", prompt, schema, 0.0)["timings"]
        tps.append(t.get("predicted_per_second", 0))
        pps.append(t.get("prompt_per_second", 0))
    return {"gen_tokens_per_s": round(statistics.median(tps), 1), "prompt_tokens_per_s": round(statistics.median(pps), 1)}


def table():
    rows = []
    for f in sorted(DIR.glob("results_*.jsonl")):
        label = f.stem[len("results_"):]
        rs = [json.loads(line) for line in open(f, encoding="utf-8")]
        summ = json.loads((DIR / f"summary_{label}.json").read_text()) if (DIR / f"summary_{label}.json").exists() else {}
        mean = lambda k: statistics.mean(float(r.get(k) or 0) for r in rs)  # noqa: E731
        rows.append({"label": label, "n": len(rs), "json_ok": mean("json_ok"), "sql_first_try": mean("sql_first_try"),
                     "sql_after_repair": mean("sql_after_repair"), "grounded": mean("grounded"),
                     "citation_validity": mean("citation_validity"), "number_accuracy": mean("number_accuracy"),
                     "sec_per_case": statistics.median(r["seconds"] for r in rs),
                     "gen_tok_s": summ.get("gen_tokens_per_s"), "peak_gpu_gb": round(summ.get("peak_gpu_mb", 0) / 1024, 1)})
    (DIR / "bakeoff_table.json").write_text(json.dumps(rows, indent=1))
    cols = list(rows[0]) if rows else []
    print(" | ".join(f"{c:>17}" for c in cols))
    for r in rows:
        print(" | ".join(f"{r[c]:>17.2f}" if isinstance(r[c], float) else f"{str(r[c]):>17}" for c in cols))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--at", type=float, default=0.6, help="fraction of the recording the case database covers")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--label")
    ap.add_argument("--table", action="store_true")
    args = ap.parse_args()
    if args.build:
        build(args.at, args.n)
    if args.label:
        run(args.label)
    if args.table:
        table()


if __name__ == "__main__":
    main()
