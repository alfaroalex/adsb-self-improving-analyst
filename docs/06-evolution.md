# Self-evolution and measuring "better"

**Code:** `sia/evolve.py`, `sia/scoring.py`, `sia/memory.py`, `eval/experiment.py`, `eval/judge.py`, `eval/report.py`

## How it improves (model weights never change)
1. **Thompson sampling over strategies.** Each strategy has a Beta(α, β) belief about its reward.
   To choose, sample each belief and take the max: good strategies get used more, uncertain ones
   still get tried. Reward r ∈ [0, 1] updates α += r, β += 1 − r. Forecasts add delayed credit
   (1 − Brier) to the strategy that made them.
2. **Example bank.** The best grounded questions become the examples in every future prompt.
3. **Reflection.** Every 25 questions the model (high reasoning effort) studies its 5 best and
   5 worst questions with their failure reasons and writes lessons (added to every prompt), up to
   two new strategies and may retire one. Each reflection starts a new **generation**; its full
   state is saved as `gen_<g>.json`.

**Guards, each added because a round of the experiment failed without it** (see below):
- a new strategy is plain-language guidance, ≤ 300 characters, no SQL;
- it enters at the pool's average reward with a weak prior (2 pseudo-questions), not at an
  optimistic 50/50, so Thompson sampling does not flood the run with untested newcomers;
- probation: after 5 uses a reflection-born strategy must match the best seed strategy, or the
  next reflection removes it;
- a frozen (evaluated) state only uses strategies that were actually tried: seeds, plus
  reflection-born ones with ≥ 5 uses.

Seed strategies: descriptive, comparative, causal, predictive.

## Definition of "better"
| Metric | Computed by | In the reward? |
|---|---|---|
| grounded rate | code (verifier) | yes, as a gate |
| novelty among grounded (1 − similarity to nearest earlier question) | code | yes (0.3) |
| depth (queries + tables + forecast, scaled) | code | yes (0.2) |
| SQL valid on first try | code | no |
| forecast Brier score | the data, later | no (only delayed credit) |
| judge rubric (specificity, hypothesis, evidence, value) | a different model, blind | no |
reward = 0 if not grounded, else 0.5 + 0.3 × novelty + 0.2 × depth

Grounding gates everything, so novel nonsense earns nothing. Brier and judge scores are kept out of
the reward so they can tell us whether optimising the reward actually produced better questions.

## The experiment (controls for "it just saw more data")
Three windows of the recording, used once each:
1. **Evolve** (21:11–06:00): learn, reflect, save every generation.
2. **Select** (06:00–07:45): run every saved generation frozen, keep the best one. Taking the last
   generation blindly was round 1's mistake.
3. **Test** (held out): learning off, same budget, 3 seeds, three arms: **gen 0** (seed state),
   **evolved** (the selected generation), **random** (uniform strategy choice, no examples or
   lessons). Same window, same deterministic detectors: every arm sees the same observations.

Then `python -m eval.judge` with a *different* model loaded, and `python -m eval.report`.

Note: gen 0 is itself an untrained, flat bandit, so gen 0 and random are the same thing in
expectation. Their gap is a free measurement of run-to-run luck.

## Results: three rounds
Each round was measured, diagnosed and fixed. Every round's raw runs are kept
(`runs/v1/`, `runs/v2/`, current `runs/`).

| Round | Test window | Evolved | Gen 0 | Random | What went wrong → fix |
|---|---|---|---|---|---|
| 1 | 05:28–09:00 | **0.21** | 0.30 | 0.32 | Evolve window mostly night (67 questions); reflection wrote a SQL template DuckDB cannot run into a strategy, and the last (worst) generation was tested → no-SQL strategies, neutral prior, probation, reflect every 25, pick generation on a validation window |
| 2 | 07:45–10:05 | **0.26** | 0.30 | 0.35 | The selected generation held two strategies invented at its last reflection and never tried; frozen, nothing could mark them down, and they took 63% of test questions at ~0.13 → frozen states use only tried strategies |
| 3 | **10:06–12:55** (fresh: recorded after round 2, so the fix was not tuned on it) | **0.376** ±0.03 | 0.368 ±0.07 | 0.347 ±0.04 | — locked |

Mean reward per run, averaged over 3 seeds × 60 questions; ± is the SD across seeds. Round 1's
server crash cost questions in two runs; those are excluded as infrastructure failures, not answers.

**Round 3 reading: a tie.** The evolved state no longer hurts, but its edge (+0.008) is far inside
run-to-run luck (gen 0 vs random, identical in expectation, differ by 0.02).
- *What evolution learned that works:* **strategy choice.** It uses "descriptive", the best seed
  strategy, for 61% of questions (gen 0: 22%), and its seed-to-seed spread is less than half of
  gen 0's.
- *What does not transfer:* **lessons and examples.** Within the same strategy the evolved state
  scores slightly lower (descriptive 0.45 vs 0.49; predictive 0.15 vs 0.22). Its lessons are SQL
  hygiene ("alias every table"), because almost every failure is an SQL or citation failure:
  reflection learns to stop failing, not to ask sharper questions.

**Independent check: the judge.** Qwen3.8-27B (thinking off, never part of the reward) scored all
537 test questions 1–5 on specificity, hypothesis, evidence and value, blind to which arm wrote them.

| Arm | Judge mean (1–5) | ± SD over seeds |
|---|---|---|
| Evolved | **3.43** | 0.12 |
| Gen 0 | 3.38 | 0.12 |
| Random | 3.31 | 0.01 |

Same order as the reward, and again inside the noise: no arm writes clearly better questions. The
judge agrees with the reward that evolution now does no harm, and confirms it has not yet made the
questions sharper, which is what the second next step below targets. (3 of 540 judgments failed to
parse and are left out.)

## Replication: three learners, fresh data
Round 3 was one evolve run, a sample of one. To test whether learning works reliably, two more
learners were trained from scratch with different seeds (B, C) on the same evolve and validation
windows (21:12–06:00, 06:00–07:45). All three were then tested, frozen, on traffic recorded after
everything else: from 12:56. Same budget, 3 seeds each. Learning code unchanged.

```
python -m eval.experiment --val 0.3468 --split 0.4158 --test-from 0.6201 --tag _fresh --evolve-dir evolve --skip-evolve --skip-select
python -m eval.experiment --val 0.3468 --split 0.4158 --test-from 0.6201 --tag _b --evolve-seed 1 --arms final
python -m eval.experiment --val 0.3468 --split 0.4158 --test-from 0.6201 --tag _c --evolve-seed 2 --arms final
```

| Arm | Mean reward | ± SD over seeds | Grounded | Most-used strategy |
|---|---|---|---|---|
| Learner A (round 3's) | **0.427** | 0.019 | 66% | descriptive 62% |
| Learner B | 0.294 | 0.037 | 45% | baseline_deviation_analysis 37% (invented) |
| Learner C | **0.489** | 0.046 | 74% | descriptive 63% |
| Gen 0 (untrained) | 0.316 | 0.016 | 47% | even spread |
| Random | 0.349 | 0.014 | 52% | even spread |

**Reading.** Two of three learners beat both baselines on every seed, by about 3–6 times the
baseline noise (gen 0 vs random differ by 0.03). The third did worse. The winners share one
learned behaviour: they settle on "descriptive", the style that scores best everywhere.

**Why learner B failed.** At its first reflection, after only a few early questions, the model
retired "descriptive". From then on B could only use weaker seed styles and two styles it invented,
which scored 0.24 and 0.31 on test. Probation guards against bad *new* strategies; nothing guards
the *seed* strategies against being retired on thin evidence. That is the next fix: seed
strategies are never retired, only down-weighted by the bandit, which already handles this
safely. It was not applied here, so the replication tests the locked code.

**Judge (blind, 1–5, never used as reward):** learner C 3.53 ±0.09, learner A 3.48 ±0.09,
gen 0 3.39 ±0.08, random 3.35 ±0.05, learner B 3.21 ±0.12 (896 of 900 judged). Same order as the
reward, with smaller gaps: the winning learners' questions are rated somewhat better, not only
better grounded, and B's are rated worst.

So: strategy learning works when it is allowed to keep the evidence-backed winner. One-shot
retirement by the reflecting model is the failure mode.

## Honest limits
- The test windows cover later, busier hours than the evolve window (night): a different traffic mix.
- Three seeds give error bars, not significance.
- Novelty is relative to each run's own history, so it falls naturally as a run goes on.
- **Prediction credit is inconsistent.** In training a forecast earns delayed credit when it
  resolves; frozen test runs record the question's immediate reward only. The evolved bandit
  still believes in "predictive" (0.46) and uses it for a quarter of test questions, where it
  scores 0.15. The fix (resolve forecasts in test runs and score them the same way) is the
  first next step, and needs fresh data to test.
- Next after that: point reflection at question quality (judge-style criteria) rather than only
  at failures, so lessons are about what to ask, not how to write SQL.
