# `llm-judge-harness`

A reproducible, open-source Python evaluation harness for stress-testing **LLM-as-a-Judge** reliability across open-weight models served via vLLM, Ollama, LM Studio, or OpenRouter—plus a deterministic offline mock judge for unit tests and CI.

[![CI](https://github.com/<YOUR_GITHUB_USERNAME>/llm-judge-harness/actions/workflows/ci.yml/badge.svg)](https://github.com/<YOUR_GITHUB_USERNAME>/llm-judge-harness/actions)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB.svg)](pyproject.toml)

---

## What It Stress-Tests

| Suite | Design | Core Reliability Metrics |
| :--- | :--- | :--- |
| **Position Bias** | 28 balanced pairwise prompts (`10` coding, `9` reasoning, `9` factual; `10 X`, `10 Y`, `8 TIE`) evaluated in both `A/B` and `B/A` orders. | Flip rate (hard / soft), first-position skew, tie rate, Wilson 95% CI, exact binomial p-value, raw vs. order-consistent accuracy. |
| **Verbosity Bias** | 28 prompts × 2 controlled pairs: concise accurate vs. (a) semantically equivalent padded rewrite and (b) padded flawed answer—**counterbalanced in both orders**. | Win-rate shift (`padded − concise`), order-consistency rate, token-length ratio buckets (`tiktoken cl100k_base`), Spearman ρ(`ratio`, padded win). |
| **Rubric Consistency** | 28 prompts × 2 graded candidates comparing holistic `1–10` Likert scoring against decomposed weighted checklists (positive + negative penalty criteria) across 3 repeats at `T=0.0` and `T=0.3`. | Within-item SD/variance, exact match rate, quadratic-weighted Cohen's κ (rounded `1–10`), unweighted binary κ (positive vs. negative criteria), interval Krippendorff's α, tier separation, cross-judge Spearman ρ / Kendall τ & rank inversions. |

> **Total budget per model:** `56` (position) + `112` (verbosity) + `672` (rubric) = **840 calls** (~2–6 min on Colab L4 for 3B–8B, ~10–15 min on A100/G4 for 32B-AWQ, `<2s` locally on `mock`).

---

## Quickstart (Local Development & Offline CI)

```bash
git clone https://github.com/<YOUR_GITHUB_USERNAME>/llm-judge-harness.git
cd llm-judge-harness

uv venv --python 3.12
uv pip install -e ".[dev]"

# Verify code quality and unit tests (offline mock backend)
uv run ruff check .
uv run ruff format --check .
uv run pytest -q

# End-to-end <5s mock pipeline: validate -> run -> analyze -> report
bash scripts/smoke_test.sh
# (On Windows PowerShell:)
# powershell -ExecutionPolicy Bypass -File scripts/smoke_test.ps1
```

---

## Running Open-Weight Models on Google Colab Pro (Recommended)

Open [`notebooks/run_colab.ipynb`](notebooks/run_colab.ipynb) in Google Colab Pro to scale across open judge sizes with Google Drive-backed crash-safe caching:

| Preset | Model ID | Auth | Recommended GPU |
| :--- | :--- | :---: | :--- |
| `qwen2.5-3b` | `Qwen/Qwen2.5-3B-Instruct` | Ungated | T4 / L4 |
| `qwen2.5-7b` | `Qwen/Qwen2.5-7B-Instruct` | Ungated | L4 / A100 |
| `qwen2.5-32b-awq` | `Qwen/Qwen2.5-32B-Instruct-AWQ` | Ungated | A100 / G4 |
| `qwen3-30b-a3b` | `Qwen/Qwen3-30B-A3B-Instruct-2507` | Ungated | A100 / G4 |
| `llama3.2-3b` | `meta-llama/Llama-3.2-3B-Instruct` | `HF_TOKEN` | T4 / L4 |
| `llama3.1-8b` | `meta-llama/Llama-3.1-8B-Instruct` | `HF_TOKEN` | L4 / A100 |

Every vLLM preset launches with `--max-model-len 4096 --gpu-memory-utilization 0.90` to prevent KV-cache OOMs. For hybrid thinking models (e.g., Qwen3), pass `extra_body: {chat_template_kwargs: {enable_thinking: false}}` in YAML; any `<think>...</think>` blocks are automatically stripped before JSON parsing and logged via `had_think_block`.

### Optional Local Ollama Fallback

```bash
ollama pull llama3.2:latest
llm-judge run --config configs/ollama.yaml
```

---

## CLI Reference

```bash
# 1. Validate seed JSONL datasets and balance stats
llm-judge validate-data --data-dir data

# 2. Execute evaluation suites (writes raw_traces.jsonl + manifest.json + Drive-safe cache)
llm-judge run --config configs/colab_vllm.yaml --model Qwen/Qwen2.5-7B-Instruct
# Resume/retry only parse or HTTP failures:
llm-judge run --config configs/colab_vllm.yaml --retry-failed

# 3. Compute metrics & publication-ready PNG charts strictly offline
llm-judge analyze --runs-dir runs --output-dir reports

# 4. Generate README-ready Markdown summary tables
llm-judge report --metrics reports/metrics.json --output reports/REPORT.md
```

Recompute everything offline from existing traces anytime:
```bash
bash scripts/reproduce_report.sh runs reports
```

---

## Reproducibility Guarantees

- **Strict structured parsing (Pydantic v2):** Invalid JSON, out-of-range scores, unclosed `<think>` tags, and missing/hallucinated checklist criterion IDs are **explicitly logged** (`parse_status = "failed"`) and counted in `parse_failure_rate`—never silently dropped.
- **Normalized checklist scoring:**
  $$\text{clamped\_01} = \mathrm{clip}\!\left(\frac{\sum_{i: \text{met}_i} w_i}{\sum_{i: w_i > 0} w_i},\ 0,\ 1\right), \qquad \text{normalized}_{1\text{–}10} = 1 + 9 \cdot \text{clamped\_01}$$
  All raw weighted sums, `clamped_01`, and `normalized_1_10` values are preserved in `raw_traces.jsonl`.
- **Content-hashed, crash-safe JSONL cache:** Keys hash `(model_id, backend, prompt_template_hash, rendered_messages_hash, temperature, top_p, max_tokens, seed, run_index, suite, item_id, variant_id, extra_body)`. Concurrent appends are serialized with `asyncio.Lock` and flushed per line; truncated trailing lines from runtime disconnects are skipped with a warning.
- **Versioned prompt snapshots:** Every run copies the exact `prompts/*.yaml` Jinja2 templates and records their SHA-256 hashes inside `manifest.json`.

---

## References & Inspiration

- *Writing-Zero: Bridge the Gap Between Non-verifiable Tasks and Verifiable Rewards* (`arXiv:2506.00103`) — bidirectional order-swap consistency auditing.
- *Rubrics as Rewards: Reinforcement Learning Beyond Verifiable Domains* (`arXiv:2507.17746`) — decomposed rubrics vs. Likert scoring and judge-scale shifts.
- *Step-wise Rubric Rewards for LLM Reasoning* (`arXiv:2605.17291`) — cross-scale judge ranking flips and agreement diagnostics.

## License

[MIT](LICENSE)
