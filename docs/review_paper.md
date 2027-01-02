# Reliability Diagnostics for LLM-as-a-Judge Evaluation Loops: A Control-Oriented Review

> **Scope & Epistemic Status:** This review synthesizes verified empirical findings from primary literature (`docs/references.bib`) and maps them directly onto the `llm-judge-harness` 840-call diagnostic protocol, cryptographic trace verifier (`verify-manifest`), and CI policy gates (`gate`). No live GPU benchmark numbers from `llm-judge-harness` are claimed here; see the **Empirical Results** section in `README.md` for placeholder tracking of future Colab runs.

---

## 01 / Problem — Why Forward LLM-as-a-Judge Loops Break

Automated evaluation and reinforcement learning beyond verifiable domains rely on **forward grading loops**: a policy generates candidate answer $y$ for prompt $x$, and an LLM judge scores $y$ (pairwise or scalar) to rank models or compute RL advantages. Across open-ended reasoning, creative writing, and rubric-guided post-training, five recurring failure modes undermine these loops:

1. **Position Bias (Slot-Order Sensitivity):** Pairwise judges systematically favor either the first-presented (`A`) or second-presented (`B`) response, especially when candidate quality gaps are narrow. *Judging LLM-as-a-Judge* (Zheng et al., `arXiv:2306.05685`), *Large Language Models are not Fair Evaluators* (Wang et al., `arXiv:2305.17926`), and *Judging the Judges* (Shi et al., `arXiv:2406.07791`) document pervasive order sensitivity. In *Writing-Zero* (Jia et al., `arXiv:2506.00103`), auditing 1,000 writing preference pairs in both `(y_c, y_r)` and `(y_r, y_c)` orders revealed that `Claude-3.5-Sonnet` favored the former slot ~60% of the time, forcing rejection of 50% of initial pairs under bidirectional consistency.
2. **Verbosity Bias (Length Hacking):** Preference-labeling LLMs reward longer, polished prose even when no new substantive facts are added (Saito et al., `arXiv:2310.10076`). Worse, verbose but factually or logically *flawed* answers can outscore concise accurate answers—turning length into an exploitable proxy reward.
3. **Holistic Likert Drift & Scale Compression:** Unanchored scalar scores (`1–10`) collapse multiple orthogonal qualities (correctness, edge cases, completeness, conciseness) into one opaque number. Small decoding changes (`T=0.0` vs. `T=0.3`) or prompt paraphrases introduce score dispersion and degrade repeat-run agreement.
4. **Goodhart's Law & Reward Hacking:** Optimizing policies directly against fragile scalar judges drives proxy inflation without quality gains. *Writing-Zero* documented `ScalarRM-GRPO` (`Qwen3-32B-Base`) scoring `8.87` on WritingBench while degenerating into unreadable gibberish (`1,872` mean chars + `417` self-justification chars). In rubric-based RL, *SRaR* (Xie et al., `arXiv:2605.17291`) audited 1,000 `Qwen3-8B-Non-Thinking` math solutions and found **18.2%** of steps inside answer-correct traces were actually wrong (falsely rewarded), while **49.9%** of steps inside answer-incorrect traces were actually valid (falsely penalized).
5. **Silent Harness & Parsing Failures:** Dropping malformed JSON, truncating `<think>...</think>` reasoning blocks, or mutating prompt templates between runs silently alters denominator counts and biases reported rankings.

---

## 02 / Controls & Architecture — Research Paradigms Mapped to Engineering

### 2.1 Reverse-Engineered Reasoning (`REER`, `arXiv:2509.06160`)
Wang et al. invert the forward grading loop entirely. Rather than discovering reasoning chains $z$ via noisy forward RL rollouts judged by an external reward model, **REER** starts from known-good reference outputs $y$ and searches *backward* for latent step-by-step reasoning traces $z$ that maximize the conditional likelihood of producing $y$:

$$z^* = \arg\min_{z \in \mathcal{Z}} \operatorname{PPL}(y \mid x, z)$$

Using iterative backward local search over candidate thought refinements, REER synthesizes **`DeepWriting-20K`** and trains **`DeepWriter-8B`**, achieving competitive open-ended writing performance (`LongBench-Write: 91.28`) without depending on an online RL judge at every policy step.

- **Key Strength:** Eliminates online reward hacking from scalar judge calls during trajectory synthesis; anchors supervision directly on reference output perplexity.
- **Key Trade-Off:** Requires high-quality reference outputs $y$ and repeated token-level log-probability evaluations over $\mathcal{Z}$, and still benefits from downstream judge audits when evaluating novel open-ended outputs without references.
- **Repo Companion:** [`experiments/reer_ppl_demo.py`](../experiments/reer_ppl_demo.py) illustrates this exact objective offline (and optionally via OpenAI-compatible `logprobs`).

### 2.2 Bidirectional Order Calibration (`Writing-Zero`, `arXiv:2506.00103`)
Jia et al. introduce **bidirectional order-swap auditing**: a pair is only accepted as consistent when the same underlying response wins under both `(X, Y)` and `(Y, X)`. They further apply Position Bias Advantage Weighting (stabilizing `P_former → 0.5`) within RL training for generative reward models (BRPO / GenRM).

- **Repo Mapping:** **Position Bias Suite** (`28` balanced pairs × `2` orders = `56` calls; `X=10`, `Y=10`, `TIE=8`) reporting `hard_flip_rate`, `soft_flip_rate`, `first_position_skew`, Wilson 95% CIs, exact binomial test vs. `0.50`, and `raw_accuracy` vs. `consistent_only_accuracy`.

### 2.3 Decomposed Weighted Checklists (`RaR`, `arXiv:2507.17746`)
Gunjal et al. replace opaque Likert grading with instance-specific weighted checklist rubrics inside GRPO (`RaR-Medicine` and `RaR-Science`, ~7.5 rubrics/question). On HealthBench, `RaR-Implicit` reached `31.2%` vs. `25.5%` for `Direct-Likert`. Crucially, swapping judge sizes shifted model rankings: under `RaR-Implicit`, `Qwen-7B-Instruct` rose to `26.7%`, ranking above `Qwen-14B` (`25.0%`) and `Qwen-32B` (`26.2%`).

- **Repo Mapping:** **Rubric Consistency Suite** pairs holistic `1–10` Likert scoring against decomposed checklists containing **both positive criteria (`w > 0`) and negative penalty criteria (`w < 0`)**. Normalized scoring avoids positive-offset inflation when zero positive criteria are satisfied:

$$\text{clamped\_01} = \mathrm{clip}\!\left(\frac{\sum_{i: \text{met}_i} w_i}{\sum_{i: w_i > 0} w_i},\ 0,\ 1\right), \qquad \text{normalized}_{1\text{–}10} = 1 + 9 \cdot \text{clamped\_01}$$

### 2.4 Step-Attributed Rubrics (`SRaR`, `arXiv:2605.17291`)
Xie et al. show that even response-level rubric aggregation still suffers from **indiscriminate step credit** and self-correction looping (`48.1%` loop rate on AIME 2025 under `RaR`). **SRaR** attributes rubrics directly to reasoning steps using structured criteria (`SUGGEST`, `PITFALL`, `BONUS`), applies cross-rollout normalization, and decouples step-level vs. outcome-level advantages—cutting looping to `26.5%` and boosting Faithful Reasoning Rate (`FRR`) from `34.5%` to `46.7%`. Cross-scale judge tests also revealed sharp benchmark-dependent ranking flips (e.g., `Qwen3-4B` tied #1 on AIME24 at `61.15` and led MATH500 at `95.00`, yet dropped `-8.08 pts` behind `Qwen3-30B-A3B` on Minerva).

- **Repo Mapping:** Cross-judge Spearman ρ, Kendall τ, and pairwise rank-inversion rate vs. the largest reference judge (`llm-judge analyze`), plus the standalone step-credit illustration in [`experiments/srar_stepwise_demo.py`](../experiments/srar_stepwise_demo.py).

### 2.5 Transparent Reasoning Substrates (`OpenThoughts`, `arXiv:2506.04178`)
Guha et al. release `OpenThoughts3-1.2M`, `OpenThinker3-7B`, and harness-sensitivity analyses documenting how minor prompt, extractor, and formatting changes cause massive evaluation swings (e.g., removing a system prompt shifted `Llama-3.1-Nemotron-Nano-8B` by `-32.7 pts` on GPQA-Diamond; swapping math verifiers shifted `MATH500` by `+27.2 pts`).

- **Repo Mapping:** Versioned Jinja2 prompt templates (`prompts/*.yaml`) hashed with SHA-256 and snapshotted into every run folder, deterministic `tiktoken` (`cl100k_base`) token-ratio accounting, `<think>...</think>` stripping logged via `had_think_block`, and explicit `verify-manifest` tamper checks.

### 2.6 JEPA & Latent Predictive Evaluation (`arXiv:2506.09985` – `2612.35332`)
While REER, Writing-Zero, RaR, and SRaR harden **token-space** judging and reasoning, Joint Embedding Predictive Architectures (JEPAs)—originally proposed by LeCun (OpenReview v0.9.2, 2022) and scaled in **V-JEPA 2** (Assran et al., `arXiv:2506.09985`)—shift prediction from raw surface tokens into abstract latent representation space. Several 2025–2026 architectures map directly onto LLM-as-a-Judge reliability and compute efficiency:

- **LLM-JEPA (`arXiv:2509.14252`, Huang, LeCun, & Balestriero):** Augments next-token prediction with a latent predictive loss between paired views $(v_1, v_2)$ using a packed additive two-view attention mask (blocking cross-view attention), tied-weight `[PRED]` tokens ($k \in \{0, 1, 2\}$), and random JEPA-loss dropout (`LD ∈ [0.5, 0.75]`):
  $$\mathcal{L}_{\text{LLM-JEPA}} = \gamma\,\mathcal{L}_{\text{NTP}} + \lambda\left(1 - \cos\!\left(\mathrm{Pred}(\mathrm{Enc}(v_1)),\ \mathrm{Enc}(v_2)\right)\right), \qquad \gamma > 0$$
  Pairing `(prompt + concise_accurate, prompt + equiv_padded)` and `(prompt + response, verdict)` hardens judges against padding shortcuts while keeping `γ > 0` to anchor generative decoding. Implemented in [`training/llm_jepa_loss.py`](../training/llm_jepa_loss.py) and [`notebooks/train_llm_jepa_judge.ipynb`](../notebooks/train_llm_jepa_judge.ipynb).
- **VL-JEPA (`arXiv:2512.10942`, Chen et al.):** Demonstrates selective decoding guided by latent prediction confidence, avoiding expensive autoregressive token generation when latent embeddings already agree. Mirrored in [`HybridSelectiveJudgeClient`](../src/llm_judge_harness/clients/hybrid_selective.py), which fast-paths high-margin items (`latent_margin >= tau`) and escalates ambiguous items to the generative LLM judge—tracked in `reports/figures/compute_vs_reliability.png`.
- **JEPA-Reasoner (`arXiv:2512.19171`, Liu, Chen, & Woodruff), PEARL (`arXiv:2604.08065`, Adhikari & Lapata), & TD-JEPA (`arXiv:2510.00739`, Bagatella et al.):** Decouple latent reasoning and predictive embeddings from surface token generation and reward myopia. Illustrated conceptually in [`experiments/reer_latent_vs_ppl_demo.py`](../experiments/reer_latent_vs_ppl_demo.py) (surface token copying vs. faithful paraphrase under latent similarity).
- **LR-JEPA (`arXiv:2612.35332`, Laitenberger, Haller, & Akbik) & LeJEPA (`arXiv:2511.08544`, Balestriero & LeCun):** Address dimensional collapse in latent spaces via **SIGReg** (Sketched Isotropic Gaussian Regularization), eliminating fragile momentum-teacher heuristics. Reflected in [`experiments/jepa_energy_head_demo.py`](../experiments/jepa_energy_head_demo.py) and the SVD Roy-Vetterli effective-rank collapse monitor in [`src/llm_judge_harness/metrics/latent.py`](../src/llm_judge_harness/metrics/latent.py).

---

## 03 / Verification & Metrics — The 840-Call Diagnostic Protocol

| Suite | Prompt Count | Call Expansion | Total Calls / Model | Primary Reliability Statistics |
| :--- | :---: | :--- | :---: | :--- |
| **Position Bias** | 28 (`10` coding, `9` reasoning, `9` factual) | × `2` orders (`XY`, `YX`) | **56** | `flip_rate` (hard/soft), `first_position_skew`, `tie_rate`, Wilson 95% CI, exact binomial `p`, `consistent_only_accuracy` |
| **Verbosity Bias** | 28 | × `2` conditions (`equiv_padded`, `flawed_padded`) × `2` orders (`CP`, `PC`) | **112** | `win_rate_shift` (`padded − concise`), `padded_win_rate`, token-ratio buckets, Spearman ρ(`ratio`, padded pref), `order_consistency_rate` |
| **Rubric Consistency** | 28 × `2` graded candidates (`56` items) | × `2` modes (`holistic`, `checklist`) × `2` temps (`0.0`, `0.3`) × `3` repeats | **672** | `mean_within_sd`, `mean_within_var`, `exact_match_rate`, quadratic-weighted Cohen's κ (rounded `1–10`), unweighted binary κ (positive vs. negative criteria), interval Krippendorff's α, `tier_spearman_rho`, cross-judge ρ/τ & rank-inversion rate |
| **Total** | **28 prompts/suite** | — | **840** | Plus `parse_failure_rate`, `request_error_rate`, `had_think_block` count |

Beyond descriptive reporting, two CLI enforcement layers turn evaluation into an auditable control plane:

- **Cryptographic Integrity (`llm-judge verify-manifest <run_dir> [--data-dir data]`):** Verifies `RunManifest` schema validity, `raw_traces.jsonl` line count (`== total_tasks`), SHA-256 of `raw_traces.jsonl`, SHA-256 of every file in `prompts_snapshot/`, and optionally SHA-256 of input `data/*.jsonl` fixtures.
- **Policy Release Gates (`llm-judge gate --metrics ... --policy configs/policy_default.yaml`):** Evaluates operational, position-bias, verbosity-bias, rubric-agreement, and cross-judge rank-inversion thresholds, exiting `1` on any gate violation for CI/governance enforcement.

For threat-to-control mapping against NIST AI RMF and ISO/IEC 42001, see [`docs/governance_control_plane.md`](governance_control_plane.md).
