"""Turn the run logs into the evidence: charts plus one HTML page.

  python -m eval.report            -> runs/report/report.html (+ PNG charts)

Sections:
  0. The three rounds of the experiment (runs/v1, runs/v2, runs/): evolved vs gen 0 vs random
  1. Evolve run, metrics by generation (code-computed metrics only)
  2. What evolution changed: strategies, their track record, lessons, reflections
  3. Held-out comparison: gen0 vs final vs random, mean +/- SD over seeds,
     including the metrics NOT used as reward (forecast Brier, judge score)
  4. Same observation, three arms: the questions side by side
"""
import base64
import html
import io
import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from sia import config  # noqa: E402

RUNS = config.ROOT / "runs"
OUT = RUNS / "report"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
ARMS = [("gen0", "Generation 0 (start)", "#257de0"), ("final", "Evolved (selected)", "#f47230"),
        ("random", "Random strategies", "#00b894")]
SHORT = {"gen0": "Gen 0", "final": "Evolved", "random": "Random"}
YLIM = {"forecast_brier": (0, 0.5), "judge_mean": (1, 5.3)}          # everything else is a rate in [0, 1]
plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK2, "axes.edgecolor": GRID,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})


def load(run: str, name: str = "questions.jsonl") -> list[dict]:
    p = RUNS / run / name
    # "crashed" records (a code/server exception, not a model answer) have no scores; they are
    # kept in the log and the console but left out of the quality metrics.
    rows = [json.loads(line) for line in open(p, encoding="utf-8")] if p.exists() else []
    # Round 1 also logged questions that failed only because the LLM server was down (connection
    # refused): an infrastructure failure, not an answer, so they are excluded the same way.
    return [r for r in rows if r.get("status") != "crashed" and "HTTPConnectionPool" not in str(r.get("error", ""))]


def metrics(recs: list[dict], judge: list[dict] | None = None, forecasts: list[dict] | None = None) -> dict:
    """The numbers every section uses, computed the same way everywhere."""
    if not recs:
        return {}
    asked = [r for r in recs if r.get("question", {}).get("question")]
    grounded = [r for r in asked if r["scores"]["grounded"]]
    ran = [x for r in asked for x in r.get("results", [])]
    m = {
        "n": len(recs),
        "grounded_rate": len(grounded) / len(recs),
        "mean_reward": statistics.mean(r["scores"]["reward"] for r in recs),
        "novelty_grounded": statistics.mean(r["scores"]["novelty"] for r in grounded) if grounded else 0.0,
        "depth_grounded": statistics.mean(r["scores"]["depth"] for r in grounded) if grounded else 0.0,
        "sql_first_try": sum(x["ok"] and not x["repaired"] for x in ran) / len(ran) if ran else 0.0,
        "duplicate_rate": sum(r["status"] == "duplicate" for r in recs) / len(recs),
    }
    if forecasts:
        scored = [f["brier"] for f in forecasts if f.get("brier") is not None]
        m["forecast_brier"] = statistics.mean(scored) if scored else None
        m["n_forecasts"] = len(scored)
    if judge:
        m["judge_mean"] = statistics.mean(j["mean"] for j in judge)
    return m


def png(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


LABELS = {"grounded_rate": "Grounded answers", "mean_reward": "Mean reward (bandit target)",
          "novelty_grounded": "Novelty (grounded only)", "depth_grounded": "Depth (grounded only)",
          "sql_first_try": "SQL valid on first try", "duplicate_rate": "Duplicate questions",
          "forecast_brier": "Forecast Brier (lower is better)", "judge_mean": "Judge score (1-5)"}


def chart_generations(recs: list[dict]) -> str:
    gens = sorted({r["generation"] for r in recs})
    keys = ["grounded_rate", "mean_reward", "novelty_grounded", "depth_grounded", "sql_first_try"]
    per = {g: metrics([r for r in recs if r["generation"] == g]) for g in gens}
    fig, axes = plt.subplots(1, len(keys), figsize=(3.0 * len(keys), 2.8), sharex=True)
    for ax, k in zip(axes, keys):
        ys = [per[g][k] for g in gens]
        ax.plot(gens, ys, color=ARMS[0][2], linewidth=2, marker="o", markersize=5)
        ax.set_title(LABELS[k], fontsize=10, loc="left", color=INK)
        ax.set_ylim(0, 1.12)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_xlabel("generation")
        ax.annotate(f"{ys[-1]:.2f}", (gens[-1], ys[-1]), textcoords="offset points", xytext=(0, 7),
                    ha="center", fontsize=9, color=INK)
        ax.set_xticks(gens)
    fig.tight_layout()
    return png(fig)


def chart_arms(arm_stats: dict, keys: list[str]) -> str:
    keys = [k for k in keys if any(arm_stats[a].get(k) for a, _, _ in ARMS)]
    ncol = 4
    nrow = -(-len(keys) // ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.2 * ncol, 2.8 * nrow), squeeze=False)
    axes = axes.ravel()
    for ax in axes[len(keys):]:
        ax.set_visible(False)
    for ax, k in zip(axes, keys):
        for i, (arm, label, color) in enumerate(ARMS):
            vals = arm_stats[arm].get(k) or []
            if not vals:
                continue
            mu = statistics.mean(vals)
            sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
            ax.errorbar([i], [mu], yerr=[sd], fmt="o", color=color, markersize=8, capsize=4, linewidth=2)
            ax.annotate(f"{mu:.2f}", (i, mu), textcoords="offset points", xytext=(10, -3), fontsize=9, color=INK)
        ax.set_xticks(range(len(ARMS)), [SHORT[a[0]] for a in ARMS], fontsize=9)
        ax.set_xlim(-0.5, len(ARMS) - 0.3)
        ax.set_ylim(*YLIM.get(k, (0, 1.12)))
        ax.set_title(LABELS[k], fontsize=10, loc="left", color=INK)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
    fig.tight_layout()
    return png(fig)


ROUNDS = [("Round 1", "v1/", "evolve 0-70%, last generation tested"),
          ("Round 2", "v2/", "+ guards, generation picked on validation"),
          ("Round 3", "", "+ tried strategies only; fresh test data")]


def round_stats(prefix: str) -> dict:
    """Mean reward per arm for one round: {arm: [per-run means]}."""
    out = {}
    for arm, _, _ in ARMS:
        runs = sorted((RUNS / prefix).glob(f"eval_{arm}_s*")) if prefix else sorted(RUNS.glob(f"eval_{arm}_s*"))
        vals = [metrics(load(prefix + r.name))["mean_reward"] for r in runs if load(prefix + r.name)]
        out[arm] = vals
    return out


def chart_rounds(stats: dict) -> str:
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    width = 0.22
    for i, (arm, label, color) in enumerate(ARMS):
        for j, (rname, _, _) in enumerate(ROUNDS):
            vals = stats[rname].get(arm) or []
            if not vals:
                continue
            x = j + (i - 1) * width
            mu = statistics.mean(vals)
            sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
            ax.errorbar([x], [mu], yerr=[sd], fmt="o", color=color, markersize=8, capsize=4, linewidth=2,
                        label=label if j == 0 else None)
            ax.annotate(f"{mu:.2f}", (x, mu), textcoords="offset points", xytext=(7, -3), ha="left",
                        fontsize=8, color=INK)
    ax.set_xticks(range(len(ROUNDS)), [r[0] for r in ROUNDS])
    ax.set_ylim(0, 0.6)
    ax.set_ylabel("mean reward on held-out data")
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.legend(frameon=False, fontsize=9, loc="upper left", ncol=3)
    fig.tight_layout()
    return png(fig)


def strategy_use(prefix: str) -> list[dict]:
    rows = []
    for arm, label, _ in ARMS:
        recs = [r for run in sorted(RUNS.glob(f"{prefix}eval_{arm}_s*")) for r in load(prefix + run.name)]
        by = {}
        for r in recs:
            by.setdefault(r["strategy"], []).append(r)
        for strat, rs in sorted(by.items(), key=lambda kv: -len(kv[1])):
            rows.append({"arm": label, "strategy": strat, "share of questions": len(rs) / len(recs),
                         "grounded": sum(r["scores"]["grounded"] for r in rs) / len(rs),
                         "mean reward": statistics.mean(r["scores"]["reward"] for r in rs)})
    return rows


def table(rows: list[dict], cols: list[str]) -> str:
    head = "".join(f"<th>{html.escape(c)}</th>" for c in cols)
    body = "".join("<tr>" + "".join(f"<td>{_fmt(r.get(c))}</td>" for c in cols) + "</tr>" for r in rows)
    return f"<table><tr>{head}</tr>{body}</table>"


def _fmt(v):
    if isinstance(v, float):
        return f"{v:.3f}"
    return html.escape("" if v is None else str(v))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    parts = ["<h1>Self-Improving ADS-B Analyst: evidence report</h1>"]

    stats = {r[0]: round_stats(r[1]) for r in ROUNDS}
    if any(v for st in stats.values() for v in st.values()):
        parts.append("<h2>0. Three rounds: is the evolved state better on data it never saw?</h2>"
                     "<p>Each round: evolve, then test gen 0, the evolved state and random strategy choice on a "
                     "held-out window with learning off (3 seeds × 60 questions; dot = mean, bar = SD over seeds). "
                     "Each failure was diagnosed and fixed before the next round; round 3 tests on data recorded "
                     "after round 2, so its fix was not tuned on its own test. Gen 0 and random are the same in "
                     "expectation, so their gap shows run-to-run luck.</p>")
        parts.append(f"<img src='data:image/png;base64,{chart_rounds(stats)}'>")
        parts.append(table([{"round": r[0], "change": r[2], **{SHORT[a]: (statistics.mean(stats[r[0]][a])
                                                                          if stats[r[0]][a] else None)
                                                                      for a, _, _ in ARMS}} for r in ROUNDS],
                           ["round", "change", "Gen 0", "Evolved", "Random"]))

    evolve = load("evolve")
    if evolve:
        run = json.loads((RUNS / "evolve" / "run.json").read_text())
        tested = RUNS / "evolve" / "best_state.json"           # the generation the test used
        if not tested.exists():
            tested = RUNS / "evolve" / "final_state.json"
        state = json.loads(tested.read_text()) if tested.exists() else None
        sel = RUNS / "evolve" / "selection.json"
        parts.append(f"<h2>1. Evolve run</h2><p>Replay {html.escape(run['start'])} → {html.escape(run['end'])}, "
                     f"model {html.escape(Path(run['model']).name)}, {len(evolve)} questions.</p>")
        parts.append("<p><b>Metrics by generation</b> (code-computed; one generation = the questions asked "
                     "between two reflections)</p>")
        parts.append(f"<img src='data:image/png;base64,{chart_generations(evolve)}'>")
        gens = sorted({r["generation"] for r in evolve})
        parts.append(table([{"generation": g, **metrics([r for r in evolve if r["generation"] == g])} for g in gens],
                           ["generation", "n", "grounded_rate", "mean_reward", "novelty_grounded", "depth_grounded",
                            "sql_first_try", "duplicate_rate"]))
        if sel.exists():
            sj = json.loads(sel.read_text())
            parts.append("<h3>Choosing the generation to test (validation window, learning off)</h3>"
                         + table([{"generation": g, "validation mean reward": v,
                                   "chosen": "yes" if int(g) == sj["best"] else ""}
                                  for g, v in sj["val_mean_reward"].items()],
                                 ["generation", "validation mean reward", "chosen"]))
        if state:
            parts.append(f"<h2>2. What evolution changed (generation {state['generation']}, the one tested)</h2>"
                         "<h3>Strategies</h3>")
            parts.append(table([{"strategy": n, "origin": s["origin"], "born in generation": s["born"],
                                 "times used": s["n"], "mean reward": s["alpha"] / (s["alpha"] + s["beta"]),
                                 "instruction": s["instruction"]} for n, s in state["strategies"].items()],
                               ["strategy", "origin", "born in generation", "times used", "mean reward", "instruction"]))
            parts.append("<h3>Lessons the system wrote for itself</h3><ul>"
                         + "".join(f"<li>{html.escape(x)}</li>" for x in state["lessons"]) + "</ul>")
            parts.append("<h3>Reflections</h3>" + "".join(
                f"<p><b>Generation {r['generation']}</b>: {html.escape(r['analysis'])}<br>"
                f"new: {html.escape(', '.join(s['name'] for s in r['new_strategies']) or '-')}; "
                f"retired: {html.escape(', '.join(r['retire']) or '-')}</p>" for r in state["reflections"]))
            best = lambda g: sorted([r for r in evolve if r["generation"] == g], key=lambda r: -r["scores"]["reward"])[:3]  # noqa: E731
            parts.append("<h3>Best questions: first vs last generation</h3>" + table(
                [{"generation": r["generation"], "strategy": r["strategy"], "reward": r["scores"]["reward"],
                  "question": r["question"].get("question")} for g in (gens[0], gens[-1]) for r in best(g)],
                ["generation", "strategy", "reward", "question"]))

    arm_runs = {arm: sorted(p.name for p in RUNS.glob(f"eval_{arm}_s*")) for arm, _, _ in ARMS}
    if any(arm_runs.values()):
        keys = ["grounded_rate", "mean_reward", "novelty_grounded", "depth_grounded", "sql_first_try",
                "forecast_brier", "judge_mean"]
        arm_stats, rows = {}, []
        for arm, label, _ in ARMS:
            arm_stats[arm] = {k: [] for k in keys}
            for run in arm_runs[arm]:
                m = metrics(load(run), load(run, "judge.jsonl"), load(run, "forecasts.jsonl"))
                rows.append({"arm": label, "run": run, **m})
                for k in keys:
                    if m.get(k) is not None:
                        arm_stats[arm][k].append(m[k])
        parts.append("<h2>3. Held-out comparison</h2><p>Same held-out window, same observations, same question "
                     "budget, learning switched off. Reward metrics on the left; metrics never used as reward "
                     "(forecast Brier, judge score) on the right.</p>")
        parts.append("<p><b>Mean ± SD over seeds</b></p>")
        parts.append(f"<img src='data:image/png;base64,{chart_arms(arm_stats, keys)}'>")
        parts.append(table(rows, ["arm", "run", "n", "grounded_rate", "mean_reward", "novelty_grounded",
                                  "depth_grounded", "sql_first_try", "n_forecasts", "forecast_brier", "judge_mean"]))
        parts.append("<h3>Which strategies each arm used, and how they scored</h3>"
                     + table(strategy_use(""), ["arm", "strategy", "share of questions", "grounded", "mean reward"]))
        # Same observation, three arms (seed 0).
        by_obs = {}
        for arm, label, _ in ARMS:
            run = f"eval_{arm}_s0"
            for r in load(run):
                by_obs.setdefault(r["observation"]["summary"], {})[label] = r
        paired = [(k, v) for k, v in by_obs.items() if len(v) == len(ARMS)][:8]
        parts.append("<h2>4. Same observation, three arms (seed 0)</h2>" + "".join(
            f"<h4>{html.escape(obs)}</h4>" + table(
                [{"arm": a, "reward": v[a]["scores"]["reward"], "grounded": v[a]["scores"]["grounded"],
                  "question": v[a]["question"].get("question"),
                  "answer": (v[a].get("answer") or {}).get("answer")} for a in v],
                ["arm", "reward", "grounded", "question", "answer"]) for obs, v in paired))

    style = (f"<style>body{{font-family:system-ui,sans-serif;color:{INK};max-width:1500px;margin:24px auto;padding:0 16px}}"
             f"table{{border-collapse:collapse;margin:8px 0 20px;font-size:13px}}td,th{{border:1px solid {GRID};"
             f"padding:4px 8px;vertical-align:top;text-align:left}}th{{background:#f6f6f6}}img{{max-width:100%}}"
             f"h2{{margin-top:36px}}</style>")
    (OUT / "report.html").write_text(f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>SIA report</title>"
                                     f"{style}</head><body>{''.join(parts)}</body></html>", encoding="utf-8")
    print(f"wrote {OUT / 'report.html'}")


if __name__ == "__main__":
    main()
