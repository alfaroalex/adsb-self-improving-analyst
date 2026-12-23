"""Answerer: run the question's queries, then have the model write a cited answer.

Code runs the SQL (with one model-repair retry per failing query). The model
only sees the result rows and writes prose that cites record IDs from them.
It never does arithmetic the rows do not already contain.
"""
import json

from sia import llm, query, questioner

SYSTEM = """You are an ADS-B analyst writing a short, factual answer from query results.
Rules:
- Use ONLY the numbers and facts in the results. Do not compute new numbers unless trivially (e.g. a count of listed rows).
- Cite the record IDs that support each claim inline in square brackets, e.g. [S12] or [E4051] or [O3].
  Only cite IDs that appear in the results or the observation evidence.
- IDs in the results are already in citable form (S12, E4051): copy them exactly. Never cite ranges.
- A result with no record IDs (a count, an average, a per-hour table) is cited by its query label,
  e.g. [Q1]. Prefer record IDs whenever the rows have them.
- If the results do not answer the question, say so and set status to not_answerable.
- Max 120 words."""

ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "answer": {"type": "string"},
        "citations": {"type": "array", "items": {"type": "string"}},
        "status": {"type": "string", "enum": ["answered", "partially_answered", "not_answerable"],
                   "description": "did the results answer the question?"},
        "hypothesis": {"type": "string", "enum": ["supported", "refuted", "unclear"],
                       "description": "what the results say about the hypothesis"},
    },
    "required": ["answer", "citations", "status", "hypothesis"],
    "additionalProperties": False,
}


def run_queries(con, queries: list[dict], allow_repair: bool = True) -> list[dict]:
    """Execute each planned query; on failure ask the model once for a fix."""
    results = []
    for q in queries:
        entry = {"purpose": q["purpose"], "sql": q["sql"], "ok": False, "repaired": False}
        try:
            entry.update(query.run(con, q["sql"]), ok=True)
        except query.QueryError as e:
            entry["error"] = str(e)
            if allow_repair:
                entry["repaired"] = True
                try:
                    fixed = questioner.repair(q["sql"], str(e), q["purpose"])
                except Exception as e_llm:  # noqa: BLE001  (repair call itself failed, e.g. cut off)
                    entry["error"] = f"{e}; repair failed: {e_llm}"
                    results.append(entry)
                    continue
                try:
                    entry.update(query.run(con, fixed), ok=True, error=None)
                except query.QueryError as e2:
                    entry["error"] = str(e2)
                    entry["sql"] = fixed
        results.append(entry)
    return results


def citable(columns, row):
    """Show ID columns as the IDs the answer must cite: sighting_id 12 -> "S12"."""
    out = []
    for col, val in zip(columns, row):
        p = query.id_prefix(col)
        if p and isinstance(val, int):
            val = f"{p}{val}"
        elif p and isinstance(val, list):
            val = [f"{p}{v}" if isinstance(v, int) else v for v in val]
        out.append(val)
    return out


def format_results(results: list[dict]) -> str:
    blocks = []
    for i, r in enumerate(results, 1):
        if not r["ok"]:
            blocks.append(f"Query Q{i} ({r['purpose']}) FAILED: {r['error']}")
            continue
        rows = "\n".join(json.dumps(dict(zip(r["columns"], citable(r["columns"], row))), default=str)
                         for row in r["rows"])
        more = " (truncated to 50 rows)" if r["truncated"] else ""
        blocks.append(f"Query Q{i} ({r['purpose']}): {len(r['rows'])} rows{more}\n{rows or '(no rows)'}")
    return "\n\n".join(blocks)


def answer(question: dict, observation: dict | None, results: list[dict]) -> dict:
    ctx = ""
    if observation:
        ctx = f"Observation {observation['obs_id']}: {observation['summary']} (evidence {observation['evidence']})\n"
    user = (f"QUESTION: {question['question']}\nHYPOTHESIS: {question.get('hypothesis', '')}\n{ctx}\n"
            f"RESULTS:\n{format_results(results)}")
    out = llm.chat_json(SYSTEM, user, ANSWER_SCHEMA, temperature=llm._CFG["llm"]["temperature_answer"])
    out["data"]["_llm"] = {"seconds": out["seconds"], "usage": out["usage"]}
    return out["data"]
