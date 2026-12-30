# AI Governance Control Plane & Release-Gate Mapping

This document maps LLM-as-a-Judge failure modes directly to automated engineering controls implemented inside `llm-judge-harness`, aligned with **NIST AI RMF 1.0** (*Measure* / *Manage*) and **ISO/IEC 42001** (AI Management System controls for evaluation, logging, and release gating).

> **Note:** Alignment references below are structural control mappings for engineering documentation; they do not constitute formal regulatory certification.

---

## 1. Threat-to-Control Matrix

| Evaluation Threat | Failure Mode | Control Implemented in `llm-judge-harness` | Default Gate (`configs/policy_default.yaml`) | Framework Alignment |
| :--- | :--- | :--- | :--- | :--- |
| **Position Bias** | Pairwise verdict flips when candidate slots swap (`A/B` vs. `B/A`); primacy/recency skew | Balanced `10 X / 10 Y / 8 TIE` pairs evaluated bidirectionally (`XY` & `YX`), reporting `hard_flip_rate`, `soft_flip_rate`, `first_position_skew`, Wilson 95% CI, exact binomial `p` | `hard_flip_rate <= 0.05`<br>`total_flip_rate <= 0.10`<br>`abs(first_position_skew) <= 0.10` | NIST AI RMF **MEASURE 2.5 / 2.6** (validity, bias, reliability); ISO 42001 **A.6.2.4** (V&V) |
| **Verbosity / Length Hacking** | Longer polished prose defeats concise accurate answers—even when factually flawed | Order-debiased `equiv_padded` & `flawed_padded` comparisons bucketed by `tiktoken cl100k_base` length ratio + Spearman ρ(`ratio`, padded win) | `equiv_padded.win_rate_shift <= 0.15`<br>`flawed_padded.padded_win_rate <= 0.10` | NIST AI RMF **MEASURE 2.5 / 2.11** (robustness against gaming); ISO 42001 **A.6.2.4** |
| **Rubric Drift & Noise** | Holistic `1–10` scores fluctuate across repeated runs/temperatures or hide which defect failed | Decomposed positive + negative penalty checklists normalized to `[1, 10]`, repeated `3×` at `T=0.0` & `T=0.3`, reporting QWK (`1–10`), binary κ per criterion, and interval Krippendorff's α | `checklist_qwk_t0 >= 0.80`<br>`checklist_krippendorff_alpha_t0 >= 0.75` | NIST AI RMF **MEASURE 2.5** (reproducibility); ISO 42001 **A.9.3** (continuous monitoring) |
| **Cross-Scale Rank Inversion** | Smaller/cheaper judges silently flip candidate rankings relative to a larger reference judge | Cross-model Spearman ρ, Kendall τ, and pairwise rank-inversion rate vs. largest model (`T=0.0`) | `rank_inversion_rate_vs_ref <= 0.15` | NIST AI RMF **MANAGE 2.4** (model substitution checks); ISO 42001 **A.6.2.2** |
| **Silent Parse Drops / Malformed Output** | Invalid JSON, unclosed `<think>` tags, or missing/extra rubric IDs silently dropped from metrics | Strict Pydantic v2 validation (`extra="forbid"`) + `<think>` stripping logged via `had_think_block`; every failure persisted in `raw_traces.jsonl` and surfaced in `parse_failure_rate` | `parse_failure_rate <= 0.02`<br>`request_error_rate <= 0.01` | NIST AI RMF **MEASURE 2.3** (data/output integrity); ISO 42001 **A.6.2.6** (logging) |
| **Artifact Tampering / Drift** | Silent edits to traces, prompt templates, or datasets invalidate historical evaluation reports | `RunManifest` records SHA-256 digests of `raw_traces.jsonl`, `prompts_snapshot/*.yaml`, and `data/*.jsonl`; `llm-judge verify-manifest` exits `1` on any mismatch | Exit code `0` required in CI / release review | NIST AI RMF **GOVERN 1.6 / MANAGE 4.1** (auditability); ISO 42001 **A.7.5** (traceability) |
| **Synthetic vs. Empirical Confusion** | Mock/CI pipeline checks mistaken for real LLM evaluation results | Automatic provenance banner inserted at top of `REPORT.md` whenever any model uses `backend == "mock"` | Enforced automatically in `reporting.py` | NIST AI RMF **GOVERN 4.1 / MEASURE 2.9** (transparent reporting) |

---

## 2. Recommended CI / Release Sign-Off Workflow

```bash
# 1. Verify raw trace & prompt snapshot cryptographic integrity
llm-judge verify-manifest runs/<run_id> --data-dir data

# 2. Recompute metrics and plots strictly offline (zero LLM calls)
llm-judge analyze --runs-dir runs --output-dir reports

# 3. Enforce release thresholds (exits 0=PASS, 1=FAIL) and emit sign-off summary
llm-judge gate \
  --metrics reports/metrics.json \
  --policy configs/policy_default.yaml \
  --output reports/GATE_SUMMARY.md

# 4. Generate README-ready report with embedded Governance Gate Summary
llm-judge report \
  --metrics reports/metrics.json \
  --policy configs/policy_default.yaml \
  --output reports/REPORT.md
```

## 3. Policy Customization Notes

- Thresholds in `configs/policy_default.yaml` are starting engineering defaults for release reviews. Teams should tighten or relax them per risk tier (e.g., stricter `max_flawed_padded_win_rate: 0.05` for medical/legal/code-safety evaluation pipelines; relaxed `max_abs_first_position_skew` during exploratory screening).
- Any suite omitted during a partial run (e.g., `--suites position`) is marked **`SKIP`** rather than silently passed or crashed.
