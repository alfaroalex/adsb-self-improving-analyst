# Self-Improving ADS-B Analyst

A local-LLM analyst that watches ADS-B traffic received with a bladeRF, notices unusual patterns,
asks itself questions about them, answers them with cited records, and gets better at asking.

Capture and the main model server run on one Windows PC: bladeRF 2.0 micro (receive only) and an
RTX PRO 4000 Blackwell (24 GB) running llama.cpp. Experiments can also use a second machine with
two NVIDIA L4s (`scripts/serve_l4.sh`). No hosted APIs.

## Results in one table
Held-out test on traffic none of the versions had seen (mean reward 0–1, 3 seeds each; blind judge 1–5).

| Version | Reward | Judge |
|---|---|---|
| Learner A | 0.43 | 3.48 |
| Learner C | 0.49 | 3.53 |
| Learner B | 0.29 | 3.21 |
| Untrained (gen 0) | 0.32 | 3.39 |
| Random strategy | 0.35 | 3.35 |

Two of three independent learners beat both baselines on every seed; the third retired the best
strategy after too little evidence. How we got here (three rounds of fixes) and the limits:
`docs/06-evolution.md`.

```
bladeRF ─► capture ─► frames (Parquet) ─► ingest ─► DuckDB: events, sightings
                                                      │ replay (clock advances in steps)
                                                      ▼
                         detectors ─► observations ─► question (model) ─► SQL gate (code)
                                                      ─► answer (model) ─► verifier (code)
                                                      ─► scores ─► evolution (bandit, examples, reflection)
```

## Setup
```powershell
python -m venv $env:USERPROFILE\.venvs\sia     # short path: pip breaks on long Windows paths
& "$env:USERPROFILE\.venvs\sia\Scripts\python.exe" -m pip install -r requirements.txt
```
llama.cpp b13591 (CUDA 13.5 Windows build) in `%USERPROFILE%\llama.cpp\b13591`, models in `%USERPROFILE%\models`.

## Run
| Step | Command |
|---|---|
| record (auto-restarts) | `.\scripts\capture.ps1` (or one run: `python -m sia.capture`) |
| decode into the archive | `python -m sia.ingest` |
| model servers | `.\scripts\serve.ps1 -Model gpt-oss-20b-MXFP4.gguf` and `.\scripts\serve.ps1 -Model embeddinggemma-300M-Q8_0.gguf -Embedding -Port 8081 -Context 2048` |
| ask a question | `python -m sia.ask "Which aircraft appeared for the first time in the last hour?"` |
| bake-off | `python -m bench.bakeoff --build`, then `--label <name>` per model, then `--table` |
| evolve + held-out evaluation | `python -m eval.experiment` (`--servers URL ...` to spread runs over GPUs) |
| replicate with a new learner | `python -m eval.experiment --tag _b --evolve-seed 1 --arms final` (exact windows: `docs/06-evolution.md`) |
| judge (different model loaded) | `python -m eval.judge runs/eval_*` |
| report | `python -m eval.report` → `runs/report/report.html` |
| tests | `python -m pytest -q tests` |

## Docs
`docs/01-capture.md` … `docs/06-evolution.md`: one page per component, with likely questions.
