"""Evolution guards added after experiment v1. The model call is stubbed out."""
from sia import evolve


def rec(strategy, reward):
    return {"strategy": strategy, "scores": {"reward": reward}, "question": {"question": "q"},
            "results": [], "status": "answered", "verify": {}}


def reflect_with(monkeypatch, ev, new_strategies, retire=()):
    out = {"analysis": "a", "lessons": [], "new_strategies": new_strategies, "retire": list(retire)}
    monkeypatch.setattr(evolve.llm, "chat_json", lambda *a, **k: {"data": out})
    monkeypatch.setattr(evolve.memory, "embed", lambda text: [1.0])
    return ev.reflect([rec("descriptive", 0.5)] * 6)


def test_sql_strategy_rejected_prose_kept(monkeypatch):
    ev = evolve.Evolver()
    reflect_with(monkeypatch, ev, [
        {"name": "Trend", "instruction": "Use WITH target AS (SELECT ts FROM events) to get a slope."},
        {"name": "Peer check", "instruction": "Compare the aircraft's signal from its first minutes against peers."}])
    assert "trend" not in ev.state["strategies"] and "peer_check" in ev.state["strategies"]


def test_newcomer_starts_at_pool_mean(monkeypatch):
    ev = evolve.Evolver()
    for _ in range(10):
        ev.update("descriptive", 0.3)
    reflect_with(monkeypatch, ev, [{"name": "new one", "instruction": "Ask about timing gaps."}])
    s = ev.state["strategies"]["new_one"]
    assert abs(evolve.mean(s) - evolve.mean(ev.state["strategies"]["descriptive"])) < 1e-9
    assert s["alpha"] + s["beta"] == evolve.PRIOR_WEIGHT       # weak prior: still explored


def test_probation_removes_newcomer_below_best_seed(monkeypatch):
    ev = evolve.Evolver()
    reflect_with(monkeypatch, ev, [{"name": "weak", "instruction": "Ask vague things."},
                                   {"name": "strong", "instruction": "Ask sharp things."}])
    for _ in range(evolve.PROBATION_N):
        ev.update("descriptive", 0.6)
        ev.update("weak", 0.1)
        ev.update("strong", 0.9)
    reflect_with(monkeypatch, ev, [])
    assert "weak" not in ev.state["strategies"] and "strong" in ev.state["strategies"]
    assert ev.state["reflections"][-1]["probation_removed"] == ["weak"]


def test_frozen_state_skips_untried_strategies():
    state = evolve.Evolver().state
    state["strategies"]["untried"] = {"instruction": "x", "alpha": 50.0, "beta": 1.0, "n": 0, "born": 4, "origin": "reflection"}
    state["strategies"]["tried"] = {"instruction": "y", "alpha": 4.0, "beta": 2.0, "n": evolve.PROBATION_N, "born": 1, "origin": "reflection"}
    frozen = evolve.Evolver(state, frozen=True)
    assert "untried" not in frozen.usable() and "tried" in frozen.usable() and "descriptive" in frozen.usable()
    assert all(frozen.pick()["name"] != "untried" for _ in range(200))
    assert "untried" in evolve.Evolver(state).usable()       # still explored while learning
