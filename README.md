# Self-Improving ADS-B Analyst

A local-LLM analyst that watches ADS-B traffic received with a bladeRF, notices unusual patterns,
asks itself questions about them, answers them with cited records, and gets better at asking.

Everything runs on one Windows PC: bladeRF 2.0 micro (receive only) and an RTX PRO 4000 Blackwell
(24 GB) running llama.cpp. No hosted APIs.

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
| evolve + held-out evaluation | `python -m eval.experiment` |
| judge (different model loaded) | `python -m eval.judge runs/eval_*` |
| report | `python -m eval.report` → `runs/report/report.html` |
| tests | `python -m pytest -q tests` |

## Docs
`docs/01-capture.md` … `docs/06-evolution.md`: one page per component, with likely questions.
