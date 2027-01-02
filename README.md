# `llm-judge-harness`

A reproducible, open-source Python evaluation harness for stress-testing **LLM-as-a-Judge** reliability across open-weight models served via vLLM, Ollama, LM Studio, or OpenRouter—plus a deterministic offline mock judge for unit tests and CI.

[![CI](https://github.com/syed-marjukur/llm-judge-harness/actions/workflows/ci.yml/badge.svg)](https://github.com/syed-marjukur/llm-judge-harness/actions)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB.svg)](pyproject.toml)

---

## Architecture & Research Lineage

```mermaid
flowchart LR
    subgraph Failures["Forward Judge Failures"]
        F1["Position Bias\n(A/B vs. B/A flips)"]
        F2["Verbosity Bias\n(Padding & flawed length)"]
        F3["Likert Drift & Hacking\n(1–10 noise, scalar collapse)"]
        F4["Silent Harness Drops\n(Parse fails & template drift)"]
    end

    subgraph Research["Research Controls"]
        R1["Writing-Zero\n(Order-swap consistency)"]
        R2["RaR & SRaR\n(Weighted & step-wise rubrics)"]
        R3["REER\n(Backward PPL search)"]
        R4["OpenThoughts\n(Transparent harness audit)"]
        R5["JEPA Family\n(LLM-JEPA / VL-JEPA /\nLR-JEPA / LeJEPA)"]
    end

    subgraph Harness["llm-judge-harness"]
        H1["840-Call Stress Test\n(56 pos + 112 verb + 672 rub)"]
        H2["verify-manifest\n(SHA-256 trace & prompt check)"]
        H3["llm-judge gate\n(CI / governance thresholds)"]
        H4["experiments/\n(REER, SRaR & JEPA demos)"]
        H5["jepa_latent & hybrid_selective\n+ metrics/latent.py\n+ compute_vs_reliability.png"]
        H6["training/llm_jepa_loss.py\n+ train_llm_jepa_judge.ipynb"]
    end

    F1 --> R1 --> H1
    F2 --> R2 --> H1
    F3 --> R2 --> H1
    F3 --> R3 --> H4
    F4 --> R4 --> H2
    F1 --> R5 --> H5
    F2 --> R5 --> H6
    R5 --> H4
    H1 --> H2 --> H3
    H5 --> H2
    H6 -. checkpoints .-> H1
```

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
git clone https://github.com/syed-marjukur/llm-judge-harness.git
cd llm-judge-harness

uv venv --python 3.12
uv pip install -e ".[dev]"

# Verify code quality and unit tests (offline mock backend)
uv run ruff check .
uv run ruff format --check .
uv run pytest -q

# Optional: install JEPA / PyTorch / PEFT extras for Colab GPU encoders & training
uv pip install -e ".[dev,jepa]"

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

# 4. Generate README-ready Markdown summary tables (optionally embed gate summary)
llm-judge report --metrics reports/metrics.json --output reports/REPORT.md
llm-judge report --metrics reports/metrics.json --policy configs/policy_default.yaml --output reports/REPORT.md

# 5. Verify cryptographic SHA-256 integrity of traces, prompt snapshots, and datasets
llm-judge verify-manifest runs/<run_id> --data-dir data

# 6. Enforce AI governance / CI policy gates (exit 0=PASS, 1=FAIL)
llm-judge gate \
  --metrics reports/metrics.json \
  --policy configs/policy_default.yaml \
  --output reports/GATE_SUMMARY.md

# 7. Optional JEPA latent-energy & VL-JEPA-inspired selective judging profiles
llm-judge run --config configs/jepa_latent.yaml
llm-judge run --config configs/hybrid_selective.yaml
```

### Modular JEPA Integration (Offline CI + Colab GPU)

- **Latent-Energy Judge (`configs/jepa_latent.yaml`):** Non-generative `JepaLatentJudgeClient` with deterministic offline `mock` embeddings (zero downloads) and lazy-imported `hf_sentence` / `hf_hidden_state` GPU encoders (`[jepa]` extra). Symmetric scoring guarantees order-invariant pairwise energies (`flip_rate = 0.0`).
- **Hybrid Selective Judge (`configs/hybrid_selective.yaml`):** `HybridSelectiveJudgeClient` scores in latent space first and escalates to the generative LLM judge only when `latent_margin < tau`, logging `inference_mode`, `energy_a`, `energy_b`, `embedding_cosine_sim`, `escalated_to_llm`, and `decoded_tokens_saved`.
- **LLM-JEPA Judge-Hardening Training:** [`training/llm_jepa_loss.py`](training/llm_jepa_loss.py) implements the pure-NumPy + optional-PyTorch/PEFT `γ·L_NTP + λ·(1 - cos(Pred(Enc(v1)), Enc(v2)))` objective (`arXiv:2509.14252`) with a packed two-view additive mask, tied `[PRED]` tokens (`k ∈ {0, 1, 2}`), and random JEPA-loss dropout (`LD`). Run the controlled SFT vs. LLM-JEPA A/B experiment on Colab Pro using [`notebooks/train_llm_jepa_judge.ipynb`](notebooks/train_llm_jepa_judge.ipynb).
- **Latent Metrics & Frontier Plot:** [`metrics/latent.py`](src/llm_judge_harness/metrics/latent.py) reports concise-vs-`equiv_padded` vs. concise-vs-`flawed_padded` separation, `XY`/`YX` order energy drift, Roy-Vetterli effective rank / collapse detection, escalation rate, and decoded tokens saved, plotted in `reports/figures/compute_vs_reliability.png`.

---

## Empirical Results (Colab Pro Live Runs)

> **No fabricated results:** This repository ships with a deterministic `mock` judge for offline CI and unit tests. Runs produced with `backend == "mock"` are automatically stamped with a synthetic-data provenance banner in `REPORT.md`.

Live open-weight benchmark tables will be populated here after running [`notebooks/run_colab.ipynb`](notebooks/run_colab.ipynb) on Colab Pro GPUs:

| Model | GPU | Position Flip Rate | First-Pos Skew | Verbosity Shift (`equiv_padded`) | Flawed Padded Win | Checklist QWK (`T=0.0`) | Parse Fail Rate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen/Qwen2.5-3B-Instruct` | T4 / L4 | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ |
| `Qwen/Qwen2.5-7B-Instruct` | L4 | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ |
| `Qwen/Qwen2.5-32B-Instruct-AWQ` | A100 / G4 | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ |
| `Qwen/Qwen3-30B-A3B-Instruct-2507` | A100 / G4 | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ |

---

## Companion Conceptual Experiments (`experiments/`)

Lightweight standalone scripts illustrating paradigms beyond response-level grading:

```bash
# REER backward search objective: z* = argmin PPL(y | x, z) (offline toy LM by default)
uv run python experiments/reer_ppl_demo.py --offline

# SRaR step-attributed SUGGEST/PITFALL/BONUS credit vs. response-level RaR scalar collapse
uv run python experiments/srar_stepwise_demo.py

# JEPA vs. raw token PPL (target-leakage copying vs. faithful paraphrase)
uv run python experiments/reer_latent_vs_ppl_demo.py

# JEPA energy head: raw cosine vs. unregularized vs. SIGReg-regularized (LeJEPA / LR-JEPA)
uv run python experiments/jepa_energy_head_demo.py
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

## Research Documentation & References

- **Review Paper:** [`docs/review_paper.md`](docs/review_paper.md) — `01 / Problem` → `02 / Controls & Architecture` → `03 / Verification & Metrics`
- **Literature Matrix:** [`docs/literature_matrix.md`](docs/literature_matrix.md) — side-by-side matrix covering REER, Writing-Zero, RaR, SRaR, OpenThoughts, 4 foundational bias papers, and 9 JEPA / latent-predictive papers
- **Governance Control Plane:** [`docs/governance_control_plane.md`](docs/governance_control_plane.md) — threat-to-control mapping aligned with NIST AI RMF & ISO/IEC 42001
- **Verified BibTeX:** [`docs/references.bib`](docs/references.bib) — 18 verified citations (core reasoning/judge papers + `LLM-JEPA 2509.14252`, `LR-JEPA 2612.35332`, `JEPA-Reasoner 2512.19171`, `VL-JEPA 2512.10942`, `V-JEPA 2 2506.09985`, `TD-JEPA 2510.00739`, `PEARL 2604.08065`, `LeJEPA 2511.08544`, and LeCun 2022)
- **Citation Metadata:** [`CITATION.cff`](CITATION.cff)

## License

[MIT](LICENSE)
