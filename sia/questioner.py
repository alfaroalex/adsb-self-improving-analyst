"""Question generator: one observation + one strategy -> a question with a query plan.

The prompt gives the model:
  * the observation (what a detector found, with its evidence IDs)
  * the strategy to use (seed strategies, or ones the system wrote in reflection)
  * lessons learned and the best past questions (both come from evolve.py)
  * recent questions about the same subject, so it does not repeat itself
  * the schema, so its SQL can run
The output is constrained to QUESTION_SCHEMA by the server's grammar.
"""
import json

from sia import llm, query

SYSTEM = """You are an ADS-B signals intelligence analyst working from a single 1090 MHz receiver.
Automated detectors flag unusual patterns; your job is to ask the sharpest question about a pattern
that the database can actually answer, and to write the SQL that answers it.
Good questions are specific (name the aircraft, time window or metric), test a hypothesis that explains
the pattern, and compare against a baseline or peers rather than just restating the observation.
Write DuckDB SQL against these tables only:
""" + query.SCHEMA_DOC

QUESTION_SCHEMA = {
    "type": "object",
    "properties": {
        "question": {"type": "string", "maxLength": 400, "description": "one specific question, max 40 words"},
        "hypothesis": {"type": "string", "description": "the explanation this question tests"},
        "queries": {"type": "array", "minItems": 1, "maxItems": 3, "items": {
            "type": "object",
            "properties": {"purpose": {"type": "string"}, "sql": {"type": "string"}},
            "required": ["purpose", "sql"], "additionalProperties": False}},
        "expected_evidence": {"type": "string", "description": "what result would support or refute the hypothesis"},
        "forecast": {
            "type": "object",
            "description": "a checkable prediction about the future; set enabled=false if none",
            "properties": {
                "enabled": {"type": "boolean"},
                "claim": {"type": "string"},
                "sql": {"type": "string", "description": "SELECT returning one number in the first column of the first row"},
                "op": {"type": "string", "enum": [">=", "<=", ">", "<", "="]},
                "value": {"type": "number"},
                "horizon_min": {"type": "integer", "minimum": 10, "maximum": 180},
                "probability": {"type": "number", "minimum": 0, "maximum": 1,
                                "description": "your probability that the condition will be TRUE at the horizon"}},
            "required": ["enabled", "claim", "sql", "op", "value", "horizon_min", "probability"],
            "additionalProperties": False},
    },
    "required": ["question", "hypothesis", "queries", "expected_evidence", "forecast"],
    "additionalProperties": False,
}

REPAIR_SCHEMA = {"type": "object", "properties": {"sql": {"type": "string"}}, "required": ["sql"],
                 "additionalProperties": False}


def build_prompt(observation: dict, strategy: dict, examples: list[dict], lessons: list[str],
                 recent: list[str], now) -> str:
    parts = [f"Current replay time: {now}",
             "OBSERVATION:\n" + json.dumps({k: observation[k] for k in
                                            ("obs_id", "detector", "subject", "score", "summary", "features", "evidence")},
                                           default=str),
             f"STRATEGY '{strategy['name']}': {strategy['instruction']}"]
    if lessons:
        parts.append("LESSONS FROM YOUR PAST QUESTIONS:\n" + "\n".join(f"- {x}" for x in lessons))
    if examples:
        # Question and SQL only: shown "[strategy, score 0.73]" tags, the model copied them into new questions.
        parts.append("EXAMPLES OF YOUR BEST PAST QUESTIONS (match their quality, not their topic or wording):\n"
                     + "\n".join(f"- Q: {e['question']}\n  SQL: {e['sql']}" for e in examples))
    if recent:
        parts.append("ALREADY ASKED ABOUT THIS SUBJECT (do not repeat):\n" + "\n".join(f"- {q}" for q in recent))
    parts.append("Write one question following the strategy, 1-3 SQL queries that answer it, and a forecast "
                 "only if the strategy calls for a prediction or the question cannot be settled yet.")
    return "\n\n".join(parts)


def generate(observation, strategy, examples, lessons, recent, now, temperature) -> dict:
    out = llm.chat_json(SYSTEM, build_prompt(observation, strategy, examples, lessons, recent, now),
                        QUESTION_SCHEMA, temperature)
    out["data"]["_llm"] = {"seconds": out["seconds"], "usage": out["usage"]}
    return out["data"]


def repair(sql: str, error: str, purpose: str) -> str:
    """One retry: show the model its own SQL and the error, ask for a fixed query."""
    out = llm.chat_json(SYSTEM, f"This query failed.\nPurpose: {purpose}\nSQL: {sql}\nError: {error}\n"
                                "Return a corrected DuckDB SELECT.", REPAIR_SCHEMA, 0.1)
    return out["data"]["sql"]
