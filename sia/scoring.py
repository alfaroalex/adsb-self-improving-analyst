"""Per-question scores, and the reward the bandit learns from.

All of these are computed by code, never by the model:
  grounded      queries ran, returned rows, every citation and number verified (verify.py)
  novelty       1 - similarity to the closest earlier question (memory.py)
  depth         how much evidence the question combines: successful queries, distinct
                tables, and whether it commits to a forecast, scaled to [0, 1]
Reward (what the bandit maximises) = 0 if not grounded, else 0.5 + 0.3*novelty + 0.2*depth.
Grounding gates everything, so the bandit cannot earn reward with novel nonsense.

Kept OUT of the reward, so they can judge whether the reward was a good target:
forecast accuracy (Brier score, scored later by watch.py) and the judge model's rubric score.
"""
import sqlglot
from sqlglot import exp


def tables_used(results: list[dict]) -> set[str]:
    names = set()
    for r in results:
        if r["ok"]:
            tree = sqlglot.parse_one(r["sql"], read="duckdb")
            ctes = {c.alias_or_name for c in tree.find_all(exp.CTE)}
            names |= {t.name for t in tree.find_all(exp.Table)} - ctes - {"clock"}
    return names


def depth(results: list[dict], has_forecast: bool) -> float:
    raw = sum(r["ok"] for r in results) + len(tables_used(results)) + (1 if has_forecast else 0)
    return round(min(raw, 7) / 7, 3)


def reward(grounded: bool, novelty: float, depth_score: float) -> float:
    if not grounded:
        return 0.0
    return round(0.5 + 0.3 * novelty + 0.2 * depth_score, 4)
