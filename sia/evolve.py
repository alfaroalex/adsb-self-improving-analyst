"""Self-evolution: how the questions get better without changing model weights.

Three mechanisms, all visible in the saved state:
  1. Strategy choice (Thompson sampling). Each strategy has a Beta(alpha, beta)
     belief about its reward. To pick one, draw a sample from each belief and
     take the highest: strategies that pay off get picked more, but uncertain
     ones still get tried. Rewards in [0, 1] update alpha += r, beta += 1 - r.
  2. Example bank. The best grounded questions so far are shown to the model
     as examples of the quality to aim for.
  3. Reflection. Every N questions the model studies its best and worst
     questions and their failure reasons, writes lessons (added to every future
     prompt), proposes new strategies (they enter the bandit with no track
     record) and may retire weak ones. Each reflection starts a new generation,
     and the full state is saved as runs/<run>/gen_<g>.json so any generation
     can be reloaded and evaluated later.
     Guards (added after experiment v1, where evolution made things worse):
       - a new strategy is plain-language guidance, at most 300 characters, no SQL
         (v1's reflection wrote a SQL template that DuckDB cannot run, and every
         question using that strategy inherited the bug);
       - it starts at the pool's average, not at an optimistic 50/50 prior
         (otherwise Thompson sampling favours every untested newcomer);
       - probation: after PROBATION_N uses it must match the best seed strategy,
         or it is removed at the next reflection;
       - a frozen (evaluated) state only uses strategies that were tried: seeds,
         plus reflection-born ones with at least PROBATION_N uses. In v2 the chosen
         generation held two strategies invented at its last reflection and never
         tried; frozen, nothing could mark them down, and they took 63% of the
         test questions at a fifth of the score.
"""
import json
import re
import random
from pathlib import Path

from sia import llm, memory

SEED_STRATEGIES = {
    "descriptive": "Establish the facts: who, when, how many, how strong. Pin down exactly what the detector saw.",
    "comparative": "Compare the subject against a baseline: its peers in the same category, or the same metric "
                   "in an earlier time window. Quantify the difference.",
    "causal": "Propose the most likely explanation for the pattern and query for evidence that would "
              "distinguish it from an alternative explanation.",
    "predictive": "Make a checkable prediction about what the data will show later (enable the forecast), "
                  "and query the history that justifies the prediction.",
}

REFLECT_SCHEMA = {
    "type": "object",
    "properties": {
        "analysis": {"type": "string", "description": "what separates the best questions from the worst, max 80 words; state the finding directly, no preamble"},
        "lessons": {"type": "array", "maxItems": 3, "items": {
            "type": "string", "maxLength": 240,
            "description": "one self-contained sentence a future question-writer can act on"}},
        "new_strategies": {"type": "array", "maxItems": 2, "items": {
            "type": "object", "properties": {"name": {"type": "string", "maxLength": 40},
                                              "instruction": {"type": "string", "maxLength": 300,
                                                              "description": "plain-language guidance for the question-writer; no SQL"}},
            "required": ["name", "instruction"], "additionalProperties": False}},
        "retire": {"type": "array", "maxItems": 1, "items": {"type": "string"}},
    },
    "required": ["analysis", "lessons", "new_strategies", "retire"],
    "additionalProperties": False,
}

REFLECT_SYSTEM = """You are improving an automated ADS-B analyst that asks itself questions about anomalies.
Below are its strategies with their track record, and its best and worst recent questions with scores
and failure reasons. A question scores well if its SQL runs, its answer cites only records it retrieved,
every number is supported, it is unlike earlier questions, and it combines several pieces of evidence.
Write concrete, reusable lessons (about SQL, evidence and question design, not about specific aircraft),
up to two new strategies that would score better, and optionally retire one strategy that keeps failing.
A strategy is a short plain-language approach to questioning (what to compare, what evidence to seek),
never SQL or a query template."""

MAX_STRATEGIES = 8
LESSON_DUPLICATE_SIM = 0.75      # measured: rewordings 0.79-0.93, unrelated lessons 0.36-0.44
MAX_LESSONS = 8
N_EXAMPLES = 3
PROBATION_N = 5                  # uses before a reflection-born strategy is judged
PRIOR_WEIGHT = 2.0               # a newcomer's prior counts as 2 pseudo-questions at the pool's mean
SQL_RE = re.compile(r"\bSELECT\b|```|\bWITH \w+ AS\b|\bGROUP BY\b|\bWHERE\b")   # uppercase SQL only: prose may say "from"


def mean(s: dict) -> float:
    return s["alpha"] / (s["alpha"] + s["beta"])


def new_lessons(existing: list[str], proposed: list[str]) -> list[str]:
    """Keep proposed lessons that are real sentences and not near-repeats of a lesson we have.
    (One reflection wrote a markdown list whose bullet lines arrived as separate 'lessons',
    and two reflections restated the same SQL tip.)"""
    kept: list[str] = []
    vecs = [memory.embed(x) for x in existing]
    for text in proposed:
        text = re.sub(r"^[\s\-*•#]+|\*\*", "", text).strip()
        if len(text) < 25:
            continue
        v = memory.embed(text)
        if any(sum(a * b for a, b in zip(v, w)) > LESSON_DUPLICATE_SIM for w in vecs):
            continue
        kept.append(text)
        vecs.append(v)
    return kept


def strategy_key(name: str) -> str:
    """'Physical‑Plausibility Check' -> 'physical_plausibility_check'. The model writes names with
    Unicode hyphens and spaces; one key form keeps retire/lookup matching what was created."""
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")[:40]


class Evolver:
    def __init__(self, state: dict | None = None, frozen: bool = False, random_choice: bool = False, seed: int = 0):
        self.state = state or {
            "generation": 0,
            "strategies": {n: {"instruction": t, "alpha": 1.0, "beta": 1.0, "n": 0, "born": 0, "origin": "seed"}
                           for n, t in SEED_STRATEGIES.items()},
            "lessons": [], "examples": [], "reflections": [],
        }
        self.frozen, self.random_choice = frozen, random_choice
        self.rng = random.Random(seed)

    # -- 1. strategy choice ---------------------------------------------------
    def usable(self) -> dict:
        """Strategies eligible to be picked: all while learning; only tried ones when frozen."""
        st = self.state["strategies"]
        if not self.frozen:
            return st
        return {n: s for n, s in st.items() if s["origin"] == "seed" or s["n"] >= PROBATION_N}

    def pick(self) -> dict:
        pool = self.usable()
        if self.random_choice:
            name = self.rng.choice(list(pool))
        else:
            draws = {n: self.rng.betavariate(s["alpha"], s["beta"]) for n, s in pool.items()}
            name = max(draws, key=draws.get)
        return {"name": name, **self.state["strategies"][name]}

    def update(self, name: str, r: float):
        if self.frozen or name not in self.state["strategies"]:
            return
        s = self.state["strategies"][name]
        s["alpha"] += r
        s["beta"] += 1.0 - r
        s["n"] += 1

    # -- 2. example bank ------------------------------------------------------
    def offer_example(self, record: dict):
        if self.frozen or not record["verify"]["grounded"]:
            return
        ex = {"q_id": record["q_id"], "strategy": record["strategy"], "reward": record["scores"]["reward"],
              "question": record["question"]["question"],
              "sql": record["results"][0]["sql"] if record["results"] else ""}
        bank = sorted(self.state["examples"] + [ex], key=lambda e: -e["reward"])
        self.state["examples"] = bank[:10]

    def examples(self) -> list[dict]:
        if self.random_choice:                          # the random baseline gets no examples
            return []
        return self.state["examples"][:N_EXAMPLES]

    def lessons(self) -> list[str]:
        return [] if self.random_choice else self.state["lessons"]

    # -- 3. reflection --------------------------------------------------------
    def reflect(self, recent: list[dict]) -> dict | None:
        if self.frozen or len(recent) < 6:
            return None
        ranked = sorted(recent, key=lambda r: -r["scores"]["reward"])
        fmt = lambda r: json.dumps({                    # noqa: E731
            "strategy": r["strategy"], "reward": r["scores"]["reward"], "question": r["question"]["question"],
            "sql": [x["sql"] for x in r["results"]][:2], "status": r["status"],
            "failures": [x.get("error") for x in r["results"] if not x["ok"]]
                        + (["invalid citations: " + ", ".join(r["verify"]["invalid_citations"])]
                           if r["verify"].get("invalid_citations") else [])
                        + (["unsupported numbers: " + ", ".join(map(str, r["verify"]["unsupported_numbers"]))]
                           if r["verify"].get("unsupported_numbers") else [])}, default=str)
        stats = {n: {"mean_reward": round(s["alpha"] / (s["alpha"] + s["beta"]), 3), "times_used": s["n"],
                     "instruction": s["instruction"]} for n, s in self.state["strategies"].items()}
        user = (f"STRATEGIES:\n{json.dumps(stats, indent=1)}\n\nCURRENT LESSONS:\n{json.dumps(self.state['lessons'])}\n\n"
                f"BEST QUESTIONS:\n" + "\n".join(fmt(r) for r in ranked[:5]) +
                "\n\nWORST QUESTIONS:\n" + "\n".join(fmt(r) for r in ranked[-5:]))
        # High effort reasons at length before writing; prompt + 10k must fit the 16k context.
        out = llm.chat_json(REFLECT_SYSTEM, user, REFLECT_SCHEMA, temperature=0.7, effort="high",
                            max_tokens=10000)["data"]
        missing = {"analysis", "lessons", "new_strategies", "retire"} - out.keys()
        if missing:                                     # check before changing anything
            raise RuntimeError(f"reflection output missing {sorted(missing)}")

        st = self.state
        st["generation"] += 1
        g = st["generation"]
        removed = self.probation()
        for name in map(strategy_key, out["retire"]):
            if name in st["strategies"] and len(st["strategies"]) > 2:
                st["strategies"].pop(name)
        for ns in out["new_strategies"]:
            name = strategy_key(ns["name"])
            if name and name not in st["strategies"] and not SQL_RE.search(ns["instruction"]):
                m = self.pool_mean()
                st["strategies"][name] = {"instruction": ns["instruction"][:300],
                                          "alpha": PRIOR_WEIGHT * m, "beta": PRIOR_WEIGHT * (1 - m),
                                          "n": 0, "born": g, "origin": "reflection"}
        while len(st["strategies"]) > MAX_STRATEGIES:   # drop the worst-performing tried strategy
            worst = min((n for n, s in st["strategies"].items() if s["n"] > 0),
                        key=lambda n: mean(st["strategies"][n]))
            st["strategies"].pop(worst)
        st["lessons"] = (st["lessons"] + new_lessons(st["lessons"], out["lessons"]))[-MAX_LESSONS:]
        st["reflections"].append({"generation": g, **out, "probation_removed": removed})
        return out

    def pool_mean(self) -> float:
        """Average reward so far: each tried strategy's mean, weighted by how often it was used."""
        ss = [x for x in self.state["strategies"].values() if x["n"] > 0]
        if not ss:
            return 0.5
        return sum(mean(x) * x["n"] for x in ss) / sum(x["n"] for x in ss)

    def probation(self) -> list[str]:
        """Remove reflection-born strategies that, after PROBATION_N uses, score below the best seed."""
        st = self.state["strategies"]
        seeds = [mean(s) for s in st.values() if s["origin"] == "seed"]
        bar = max(seeds) if seeds else 0.0
        out = [n for n, s in st.items() if s["origin"] == "reflection" and s["n"] >= PROBATION_N and mean(s) < bar]
        for n in out:
            st.pop(n)
        return out

    def save(self, path: Path):
        path.write_text(json.dumps(self.state, indent=1))

    @classmethod
    def load(cls, path: Path, **kw):
        return cls(json.loads(Path(path).read_text()), **kw)
