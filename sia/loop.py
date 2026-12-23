"""The analyst loop: replay -> detect -> ask -> answer -> verify -> score -> evolve.

Run:  python -m sia.loop --run evolve1 --from 0 --to 0.7 --budget 200
      python -m sia.loop --run eval_gen0 --from 0.7 --to 1 --state runs/evolve1/gen_0.json --frozen
      python -m sia.loop --run eval_random --from 0.7 --to 1 --random --frozen

--from/--to are fractions of the recording (0 = first frame, 1 = last), so the
evolve and held-out windows are defined once and reused by every run.

Outputs in runs/<run>/:
  sia.duckdb        the run's database (events replayed so far, observations, questions, forecasts)
  questions.jsonl   one line per question: strategy, generation, plan, results, answer, checks, scores
  forecasts.jsonl   one line per resolved forecast, with its Brier score
  gen_<g>.json      the evolver state at the start of each generation
"""
import argparse
import json
import time
from datetime import timedelta
from pathlib import Path

from sia import answerer, config, db, detectors, ingest, llm, memory, questioner, replay, scoring, verify, watch
from sia.evolve import Evolver


def ask_one(con, ev: Evolver, obs: dict, now, q_num: int, log_meta: dict) -> dict:
    strategy = ev.pick()
    q_id = f"Q{q_num}"
    rec = {"q_id": q_id, "generation": ev.state["generation"], "strategy": strategy["name"],
           "replay_now": str(now), "observation": {k: obs[k] for k in ("obs_id", "detector", "subject", "score", "summary")},
           **log_meta}
    t0 = time.time()
    try:
        q = questioner.generate(obs, strategy, ev.examples(), ev.lessons(), memory.recent_about(con, obs["subject"]),
                                now, llm._CFG["llm"]["temperature_question"])
    except Exception as e:  # noqa: BLE001  (model/server failure: log it, count it, move on)
        rec.update(status="failed", error=f"question generation: {e}", question={"question": ""}, results=[],
                   verify={"grounded": False}, scores={"reward": 0.0, "novelty": 0.0, "depth": 0.0, "grounded": False})
        return rec
    rec["question"] = q
    vec = memory.embed(q["question"])
    nov, nearest = memory.novelty(con, vec)

    if 1 - nov >= memory.DUPLICATE_SIM:
        rec.update(status="duplicate", results=[], answer=None, verify={"grounded": False},
                   scores={"grounded": False, "novelty": nov, "nearest": nearest, "depth": 0.0, "reward": 0.0})
    else:
        results = answerer.run_queries(con, q["queries"])
        try:
            ans = answerer.answer(q, obs, results)
        except Exception as e:  # noqa: BLE001
            ans = {"answer": f"(answer failed: {e})", "citations": [], "status": "not_answerable", "hypothesis": "unclear"}
        v = verify.check(ans, results, obs, q["question"])
        has_fc = bool(q["forecast"]["enabled"])
        d = scoring.depth(results, has_fc)
        rec.update(results=[{k: r.get(k) for k in ("purpose", "sql", "ok", "error", "repaired", "columns", "truncated")}
                            | {"n_rows": len(r.get("rows", [])), "rows": r.get("rows", [])[:10]} for r in results],
                   answer=ans, verify=v,
                   scores={"grounded": v["grounded"], "novelty": nov, "nearest": nearest, "depth": d,
                           "reward": scoring.reward(v["grounded"], nov, d)},
                   status="answered" if v["grounded"] else "failed")
        if has_fc:
            rec["watch_id"] = watch.add(con, q_id, q["forecast"], now)
            if rec["watch_id"] and not v["grounded"]:
                rec["status"] = "watch"
    rec["seconds"] = round(time.time() - t0, 1)
    con.execute("INSERT INTO questions VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [q_id, rec["generation"], rec["strategy"], obs["obs_id"], now, q["question"],
                 json.dumps(rec, default=str), rec["status"], rec["scores"]["reward"], vec])
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--from", dest="frm", type=float, default=0.0)
    ap.add_argument("--to", type=float, default=1.0)
    ap.add_argument("--warmup-min", type=int, default=45, help="replay this long before asking anything")
    ap.add_argument("--step-min", type=int, default=10)
    ap.add_argument("--per-tick", type=int, default=2, help="questions per replay step (top-scored observations)")
    ap.add_argument("--budget", type=int, default=150, help="stop after this many questions")
    ap.add_argument("--reflect-every", type=int, default=25, help="v1 used 15: too few questions per generation to judge anything")
    ap.add_argument("--state", help="load an evolver state (gen_<g>.json) instead of starting from seeds")
    ap.add_argument("--frozen", action="store_true", help="no learning: bandit, examples and strategies fixed")
    ap.add_argument("--random", action="store_true", help="baseline: uniform strategy choice, no examples or lessons")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out = config.ROOT / "runs" / args.run
    out.mkdir(parents=True, exist_ok=True)
    (out / "sia.duckdb").unlink(missing_ok=True)
    con = db.connect(str(out / "sia.duckdb"))
    ev = (Evolver.load(args.state, frozen=args.frozen, random_choice=args.random, seed=args.seed) if args.state
          else Evolver(frozen=args.frozen, random_choice=args.random, seed=args.seed))

    archive = str(ingest.ARCHIVE)
    t_first, t_last = replay.archive_span(archive)
    span = t_last - t_first
    start, end = t_first + span * args.frm, t_first + span * args.to
    rp = replay.Replay(con, archive, start, end)
    meta = {"run": args.run, "model": llm.model_name(), "seed": args.seed, "frozen": args.frozen, "random": args.random}
    (out / "run.json").write_text(json.dumps({**vars(args), **meta, "start": str(start), "end": str(end)}, indent=1))
    print(f"run {args.run}: replay {start} .. {end}, model {meta['model']}")

    qlog = open(out / "questions.jsonl", "w", encoding="utf-8")       # fresh run, fresh log
    flog = open(out / "forecasts.jsonl", "w", encoding="utf-8")
    ev.save(out / f"gen_{ev.state['generation']}.json")
    n_q, since_reflect, recent = 0, 0, []
    rp.advance(timedelta(minutes=args.warmup_min))
    detectors.run_all(con, start, rp.now)                 # warm-up observations: register, don't ask
    while not rp.done and n_q < args.budget:
        since = rp.now
        rp.advance(timedelta(minutes=args.step_min))
        for f in watch.resolve_due(con, rp.now):          # forecasts whose horizon has passed
            flog.write(json.dumps(f, default=str) + "\n")
            strat = con.execute("SELECT strategy FROM questions WHERE q_id = ?", [f["q_id"]]).fetchone()
            if f["brier"] is not None and strat:
                ev.update(strat[0], 1.0 - f["brier"])     # delayed credit for good predictions
        for obs in detectors.run_all(con, since, rp.now)[:args.per_tick]:
            n_q += 1
            try:
                rec = ask_one(con, ev, obs, rp.now, n_q, meta)
            except Exception as e:  # noqa: BLE001  (one bad question must not end an overnight run)
                print(f"{rp.now:%H:%M}  Q{n_q} crashed: {type(e).__name__}: {e}", flush=True)
                qlog.write(json.dumps({"q_id": f"Q{n_q}", "status": "crashed", "error": repr(e),
                                       "obs_id": obs.get("obs_id"), "generation": ev.state["generation"]}) + "\n")
                continue
            ev.update(rec["strategy"], rec["scores"]["reward"])
            ev.offer_example(rec)
            qlog.write(json.dumps(rec, default=str) + "\n")
            qlog.flush()
            recent.append(rec)
            since_reflect += 1
            print(f"{rp.now:%H:%M} {rec['q_id']:>5} g{rec['generation']} {rec['strategy'][:14]:14} "
                  f"{rec['status']:9} r={rec['scores']['reward']:.2f} nov={rec['scores']['novelty']:.2f} "
                  f"{rec.get('seconds', 0):5.1f}s  {rec['question'].get('question', '')[:90]}", flush=True)
            if since_reflect >= args.reflect_every and not args.frozen:
                try:
                    r = ev.reflect(recent[-args.reflect_every:])
                except Exception as e:  # noqa: BLE001  (a failed reflection must not end the run)
                    print(f"--- reflection failed: {e}; keeping generation {ev.state['generation']}", flush=True)
                    r = None
                if r:
                    ev.save(out / f"gen_{ev.state['generation']}.json")
                    print(f"--- reflection -> generation {ev.state['generation']}: {r['analysis'][:200]}\n"
                          f"    new strategies: {[s['name'] for s in r['new_strategies']]}  retired: {r['retire']}",
                          flush=True)
                since_reflect = 0
            if n_q >= args.budget:
                break
    ev.save(out / "final_state.json")
    print(f"done: {n_q} questions, generation {ev.state['generation']}, replay reached {rp.now}")


if __name__ == "__main__":
    main()
