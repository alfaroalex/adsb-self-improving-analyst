# Local model: choice, runtime, quantization

**Code:** `sia/llm.py`, `scripts/serve.ps1`, `bench/bakeoff.py` · **Config:** `config.yaml` (`llm:`)

## Hardware and runtime
- **GPU:** NVIDIA RTX PRO 4000 Blackwell, 24 GB, ~670 GB/s. Treated as the field-deployable
  budget: everything (analyst model, KV cache, embedding model) must fit in 24 GB.
- **Runtime:** llama.cpp `llama-server` (build b13591, CUDA 13.5), native Windows. It serves an
  OpenAI-compatible API, so the code is runtime-agnostic: vLLM on a Linux box is a URL change.
  It turns a JSON Schema into a grammar, so the model *cannot* emit malformed JSON.

## Why mixture-of-experts
Generating a token reads the active weights from memory, so speed ≈ bandwidth ÷ bytes read per
token. A dense 27B model at 4-bit reads ~16 GB per token (~30–40 tok/s at best); an MoE with ~3–4B
active parameters reads ~2 GB (100+ tok/s). The loop asks hundreds of questions, so this matters.
Measured: gpt-oss-20b generates ~116–140 tok/s here.

## Candidates (all fit in 24 GB)
| Model | Type | Format | File |
|---|---|---|---|
| gpt-oss-20b | MoE, 3.6B active | MXFP4 (as released) | 12.1 GB |
| Gemma 4 26B-A4B | MoE, ~4B active | Q4_0 | 14.6 GB |
| Nemotron 3.5 Lightning 30B-A3B | MoE, 3B active | NVFP4 (Blackwell-native) vs Q4_0 | 19.8 / 18.9 GB |
| Qwen3.8-27B | dense | Q4_K_M | 19.4 GB |
Excluded: Qwen4-35B-A3B, the most-downloaded model, does not fit (its smallest file is 28 GB).
Embeddings: EmbeddingGemma-300M (Q8_0, 0.3 GB) on a second llama-server.

## Bake-off results
Same 25 frozen cases for every model (20 detector observations × seed strategies, 5 human
questions, from the overnight recording), **3 runs each = 75 cases**, one shared thinking budget.
`.\scripts\bakeoff_all.ps1` reruns all of it; raw results go to `bench/results_*.jsonl`, which stay out of the repo: their rows hold aircraft positions and ranges that could locate the receiver. The committed summaries (`bench/summary_*.json`, `bench/bakeoff_table.json`) are totals only.

| Model | Grounded | Valid JSON | SQL ok after repair | s / case | gen tok/s | GPU memory |
|---|---|---|---|---|---|---|
| Qwen3.8-27B Q4_K_M (dense) | **79%** | 95% | 94% | 86 | 29 | 23.1 GB |
| **gpt-oss-20b MXFP4** | 59% | **100%** | 94% | **5.5** | **157** | **15.7 GB** |
| Nemotron 3.5 30B-A3B Q4_0 | 51% | 87% | 81% | 36 | 151 | 22.1 GB |
| Nemotron 3.5 30B-A3B NVFP4 | 49% | 88% | 79% | 40 | 131 | 22.6 GB |
| Gemma 4 26B-A4B Q4_0 | 40% | 99% | 97% | 38 | 138 | 18.9 GB |

**Decision: gpt-oss-20b is the analyst, Qwen3.8-27B is the judge.**
- The loop needs volume: per hour gpt-oss yields ~390 grounded answers, Qwen ~33. Evolution
  needs many scored questions per generation, so the fast model is the right analyst.
- The judge needs accuracy and independence from the analyst, not speed: Qwen is the most
  accurate model here and a different family from gpt-oss.
- The Nemotrons and Gemma are dominated (slower *and* less accurate than gpt-oss). NVFP4, the
  Blackwell-native 4-bit format, was expected to be the faster Nemotron; on this build Q4_0
  generated faster (151 vs 131 tok/s) and grounded as often (51% vs 49%).
- Why one run is not enough: three gpt-oss runs grounded 52%, 64%, 60% (the questions are generated
  fresh each run), so differences under ~10 points between models are noise.

## Runtime details learned the hard way
- **Thinking budget.** Reasoning models think before answering, and `max_tokens` includes the
  thinking. Gemma 4 thought for all 4096 tokens and never answered. `--reasoning-budget N` ends
  the thinking after N tokens; the bake-off gives every model 2048. The judge runs with 0
  (no thinking): rubric scoring at temperature 0 does not need it, it is 7× faster
  (11.5 s per judgment), and the same item scored twice gets identical scores.
- **Crashes.** llama-server crashed once (access violation) 55 min into an experiment.
  `serve.ps1` now restarts it, and the client retries for 3 min while it is down.
- **Concurrency.** `serve.ps1 -Parallel N` serves N requests at once (N × context); with
  `eval.experiment --servers` the experiment runs one job per slot.
- **Second machine.** The XR5610's two NVIDIA L4s (24 GB, ~300 GB/s each) run the same build
  (official b13591 Linux CUDA 12.8 release, no toolkit install) via `scripts/serve_l4.sh`, one
  server per GPU, API key required (it listens on the network). One L4 generates 83 tok/s against
  157 here: it is half the memory bandwidth. Its value is more concurrent runs, not faster ones.

## Weaknesses and what handles them
| Weakness | Mitigation |
|---|---|
| malformed JSON | grammar-constrained decoding |
| bad arithmetic | the model never computes: SQL does, the verifier checks every number |
| invented citations | verifier: cited IDs must be in the rows the model was shown |
| invalid SQL | one repair round with the error message; failures cost the strategy reward |
| unsafe SQL | sqlglot gate: one SELECT, whitelisted tables, no table functions, no wall clock |
| small context | it reads sightings/aggregates, ≤ 50 rows per query |
| self-grading bias | the judge is a different model, and its score never feeds the bandit |
