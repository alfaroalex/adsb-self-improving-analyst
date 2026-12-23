"""The experiment behind "are the questions getting better?"

  python -m eval.experiment --val 0.65 --split 0.78 --budget 200 --seeds 0 1 2

1. EVOLVE on the first part of the recording (0 .. val): seeds strategies,
   learns, reflects, saving gen_<g>.json at every generation.
1b. SELECT the generation to test: every saved generation is run frozen on a
   validation window (val .. split) and the one with the highest mean reward
   becomes runs/evolve/best_state.json (ties go to the earlier generation).
   In v1 the last generation was simply taken, and it was the worst one; the
   validation window is separate from the held-out window, so choosing on it
   does not peek at the test.
2. EVALUATE on the held-out rest (split .. 1), learning switched off, same
   question budget, same replay steps, several seeds, three arms:
     gen0    the starting state (seed strategies, no examples, no lessons)
     final   the evolved state chosen in step 1b
     random  seed strategies chosen uniformly, no examples or lessons
   The held-out window is identical for every arm and was never seen during
   evolution, so "more data" cannot explain a difference between arms; and
   the detectors are deterministic, so every arm gets the same observations.

Replication (--tag): the same experiment again with its own evolve run, e.g.
  --tag _b --evolve-seed 1   evolve_b/, val_b_gen*/, eval_b_final_s*/
  --tag _fresh --evolve-dir evolve --skip-evolve --skip-select
                             retest an earlier learner on a new test window
--arms picks which arms to run (gen0 and random do not depend on the learner,
so a replication can skip them).
"""
import argparse
import json
import os
import queue
import shutil
import statistics
import subprocess
import sys
import threading
from pathlib import Path

RUNS = Path(__file__).resolve().parent.parent / "runs"


SERVERS: list[str] = []      # --servers: one entry per concurrent job; empty = the config's server, one at a time


def loop(*args):
    cmd = [sys.executable, "-m", "sia.loop", *map(str, args)]
    print("\n>>>", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def run_all(jobs: list[list]):
    """Run loop jobs. With --servers, one worker per entry pulls jobs from a queue and
    points its runs at that server (SIA_LLM_URL); each run's console output goes to
    runs/<run>/console.log. The same URL listed twice = two jobs sharing a server
    started with --parallel 2. Results do not depend on which server ran a job."""
    if not SERVERS:
        for j in jobs:
            loop(*j)
        return
    q, failed = queue.Queue(), []
    for j in jobs:
        q.put(j)

    def worker(url):
        while True:
            try:
                j = q.get_nowait()
            except queue.Empty:
                return
            run = j[j.index("--run") + 1]
            (RUNS / run).mkdir(parents=True, exist_ok=True)
            print(f">>> {run} on {url}", flush=True)
            with open(RUNS / run / "console.log", "w", encoding="utf-8") as log:
                rc = subprocess.run([sys.executable, "-m", "sia.loop", *map(str, j)], stdout=log,
                                    stderr=subprocess.STDOUT, env={**os.environ, "SIA_LLM_URL": url}).returncode
            print(f"<<< {run} {'done' if rc == 0 else f'FAILED (exit {rc}), see runs/{run}/console.log'}", flush=True)
            if rc:
                failed.append(run)

    threads = [threading.Thread(target=worker, args=(u,)) for u in SERVERS]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if failed:
        raise SystemExit(f"runs failed: {failed}")


def mean_reward(run: str) -> float:
    recs = [json.loads(line) for line in open(RUNS / run / "questions.jsonl", encoding="utf-8")]
    rewards = [r["scores"]["reward"] for r in recs if r.get("status") != "crashed"]
    return statistics.mean(rewards) if rewards else 0.0


def select_generation(val: float, split: float, budget: int, evolve: str = "evolve", tag: str = "") -> int:
    gens = sorted(int(p.stem.split("_")[1]) for p in (RUNS / evolve).glob("gen_*.json"))
    run_all([["--run", f"val{tag}_gen{g}", "--state", f"runs/{evolve}/gen_{g}.json", "--from", val, "--to", split,
              "--budget", budget, "--frozen", "--seed", 0] for g in gens])
    scores = {g: round(mean_reward(f"val{tag}_gen{g}"), 3) for g in gens}
    best = max(gens, key=lambda g: (scores[g], -g))
    shutil.copy(RUNS / evolve / f"gen_{best}.json", RUNS / evolve / "best_state.json")
    (RUNS / evolve / "selection.json").write_text(json.dumps({"val_mean_reward": scores, "best": best}, indent=1))
    print(f"\nvalidation mean reward by generation: {scores} -> testing generation {best}", flush=True)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val", type=float, default=0.65, help="evolve on 0..val, pick a generation on val..split")
    ap.add_argument("--split", type=float, default=0.78, help="validation window ends here")
    ap.add_argument("--test-from", type=float, help="held-out test window is test_from..1 (default: split). "
                    "v3 tested on data recorded after v2's test, because v2's test results were used to find a bug")
    ap.add_argument("--budget", type=int, default=200, help="questions in the evolve run")
    ap.add_argument("--val-budget", type=int, default=20, help="questions per generation on the validation window")
    ap.add_argument("--eval-budget", type=int, default=60, help="questions per evaluation run")
    ap.add_argument("--step-min", type=int, default=5)
    ap.add_argument("--per-tick", type=int, default=3)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--skip-evolve", action="store_true")
    ap.add_argument("--skip-select", action="store_true", help="reuse runs/evolve/best_state.json from a previous selection")
    ap.add_argument("--servers", nargs="+", default=[],
                    help="llama-server URLs, one per concurrent run, e.g. http://127.0.0.1:8080/v1 twice "
                         "for a server started with --parallel 2, plus http://<other box>:8080/v1")
    ap.add_argument("--tag", default="", help="suffix for this replication's run names, e.g. _b")
    ap.add_argument("--evolve-seed", type=int, default=0, help="seed of the evolve run")
    ap.add_argument("--evolve-dir", help="evolve run to select from / test (default: evolve<tag>)")
    ap.add_argument("--arms", nargs="+", default=["gen0", "final", "random"])
    a = ap.parse_args()
    evolve = a.evolve_dir or f"evolve{a.tag}"
    SERVERS.extend(a.servers)
    pace = ["--step-min", a.step_min, "--per-tick", a.per_tick]
    if not a.skip_evolve:
        job = ["--run", evolve, "--from", 0, "--to", a.val, "--budget", a.budget, "--seed", a.evolve_seed, *pace]
        if SERVERS:      # one learner, so one server: the first listed
            servers = SERVERS[:]
            SERVERS[:] = servers[:1]
            run_all([job])
            SERVERS[:] = servers
        else:
            loop(*job)
    if not a.skip_select:
        select_generation(a.val, a.split, a.val_budget, evolve, a.tag)
    common = ["--from", a.test_from if a.test_from is not None else a.split, "--to", 1, "--budget", a.eval_budget, "--frozen", *pace]
    jobs = []
    arm_args = {"gen0": ["--state", f"runs/{evolve}/gen_0.json"],
                "final": ["--state", f"runs/{evolve}/best_state.json"],
                "random": ["--state", f"runs/{evolve}/gen_0.json", "--random"]}
    for s in a.seeds:
        jobs += [["--run", f"eval{a.tag}_{arm}_s{s}", *arm_args[arm], "--seed", s, *common] for arm in a.arms]
    run_all(jobs)


if __name__ == "__main__":
    main()
