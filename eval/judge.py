"""Rubric judge: a DIFFERENT local model scores questions blind.

  python -m eval.judge runs/eval_gen0_s0 runs/eval_final_s0 runs/eval_random_s0 ...

Load a different model on :8080 first (not the analyst model), so the analyst
is not grading its own work. The judge sees only the observation, question,
hypothesis and answer: never the strategy, generation or which arm produced it.
Its scores are reported next to the code-computed metrics and are never fed
back into the bandit.
"""
import json
import sys
from pathlib import Path

from sia import llm

RUBRIC = """You are a senior signals-intelligence analyst grading a junior analyst's question about ADS-B data.
Score each criterion from 1 (poor) to 5 (excellent):
- specificity: names the aircraft, time window or metric precisely; not vague
- hypothesis: offers a plausible, testable explanation for the anomaly
- evidence: the answer actually tests the hypothesis with retrieved data rather than restating the anomaly
- value: an operator would want to know this; it goes beyond what the detector already said
Be strict and consistent. Judge only what is shown."""

SCHEMA = {
    "type": "object",
    "properties": {k: {"type": "integer", "minimum": 1, "maximum": 5}
                   for k in ("specificity", "hypothesis", "evidence", "value")} | {"rationale": {"type": "string"}},
    "required": ["specificity", "hypothesis", "evidence", "value", "rationale"],
    "additionalProperties": False,
}


def judge_run(run_dir: Path):
    out = open(run_dir / "judge.jsonl", "w", encoding="utf-8")
    judge_model = llm.model_name()
    for line in open(run_dir / "questions.jsonl", encoding="utf-8"):
        r = json.loads(line)
        q = r.get("question") or {}
        if not q.get("question"):
            continue
        item = (f"ANOMALY: {r['observation']['summary']}\nQUESTION: {q['question']}\n"
                f"HYPOTHESIS: {q.get('hypothesis', '')}\nANSWER: {(r.get('answer') or {}).get('answer', '(no answer)')}")
        s = llm.chat_json(RUBRIC, item, SCHEMA, temperature=0.0)["data"]
        s["mean"] = round(sum(s[k] for k in ("specificity", "hypothesis", "evidence", "value")) / 4, 2)
        out.write(json.dumps({"q_id": r["q_id"], "judge_model": judge_model, **s}) + "\n")
        out.flush()
        print(f"{run_dir.name} {r['q_id']:>5} judge={s['mean']:.2f}  {q['question'][:80]}", flush=True)


if __name__ == "__main__":
    for d in sys.argv[1:]:
        judge_run(Path(d))
