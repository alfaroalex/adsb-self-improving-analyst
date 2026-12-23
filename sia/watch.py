"""Watch list: questions the data cannot settle yet become forecasts checked later.

A forecast is a query that returns one number, a condition on it (op, value),
a horizon, and the model's probability that the condition will be true. Each
replay tick re-runs the query for items whose deadline has passed and records
what happened. The Brier score (probability - outcome)^2 measures calibration:
0 is perfect, 0.25 is a coin flip. No judge is involved; the data decides.
"""
import json
from datetime import timedelta

from sia import query

OPS = {">=": lambda a, b: a >= b, "<=": lambda a, b: a <= b, ">": lambda a, b: a > b,
       "<": lambda a, b: a < b, "=": lambda a, b: abs(a - b) < 1e-9}


def add(con, q_id: str, forecast: dict, now) -> str | None:
    """Store a forecast if its query is valid now (it must be runnable later)."""
    try:
        query.validate(forecast["sql"])
    except query.QueryError:
        return None
    watch_id = f"W{q_id[1:]}"
    con.execute("INSERT INTO watch_items VALUES (?, ?, ?, ?, ?, ?, TRUE, ?, NULL, NULL)",
                [watch_id, q_id, now, now + timedelta(minutes=forecast["horizon_min"]),
                 json.dumps({"sql": forecast["sql"], "claim": forecast["claim"]}),
                 json.dumps({"op": forecast["op"], "value": forecast["value"]}), forecast["probability"]])
    return watch_id


def resolve_due(con, now) -> list[dict]:
    """Check every unresolved forecast whose deadline has passed. Returns the resolved ones."""
    due = con.execute("SELECT watch_id, q_id, plan, condition, probability FROM watch_items "
                      "WHERE resolved_at IS NULL AND deadline <= ?", [now]).fetchall()
    done = []
    for watch_id, q_id, plan, cond, p in due:
        plan, cond = json.loads(plan), json.loads(cond)
        try:
            res = query.run(con, plan["sql"])
            value = res["rows"][0][0] if res["rows"] else None
            outcome = OPS[cond["op"]](float(value), float(cond["value"])) if value is not None else None
        except (query.QueryError, TypeError, ValueError):
            value, outcome = None, None
        con.execute("UPDATE watch_items SET resolved_at = ?, outcome = ? WHERE watch_id = ?", [now, outcome, watch_id])
        brier = None if outcome is None else round((p - (1.0 if outcome else 0.0)) ** 2, 4)
        done.append({"watch_id": watch_id, "q_id": q_id, "claim": plan["claim"], "value": value,
                     "outcome": outcome, "probability": p, "brier": brier})
    return done
